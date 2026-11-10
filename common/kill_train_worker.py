"""Utilities for killing Ray Train worker actors mid-training.

Used by the notebooks in this section to demo fault tolerance live: schedule a
kill, then call ``trainer.fit()``, and watch Ray Train (and optionally torchft)
recover.

Why SIGKILL via a node-pinned Ray task instead of ``ray.kill``?
---------------------------------------------------------------
``ray.kill(actor_handle, no_restart=True)`` is a forced kill, but it requires
an ``ActorHandle``. Ray Train spawns its workers as *unnamed* actors via
``ray.remote(...)(RayTrainWorker).remote()`` (see
``ray.train.v2._internal.execution.worker_group.worker_group``), so we can't
re-acquire a handle from outside the controller process.

Instead, we use the public state API (``ray.util.state.list_actors``) to find
``RayTrainWorker`` actors and their ``(pid, node_id)``, then schedule a
``num_cpus=0`` task pinned to that node which calls
``os.kill(pid, signal.SIGKILL)``. Effects:

- Process dies abruptly (no atexit handlers run) — this is what triggers Ray
  Train's ``FailureConfig.max_failures`` retry path.
- For torchft runs, the surviving workers detect the missing peer and form a
  new quorum on the next step (no full restart).
- More representative of the real failure modes Wayve sees in production
  (OOM kills, hardware faults, preemption).

Node loss vs worker loss
------------------------
``kill_worker``/``kill_in`` end one training *process*; the node stays alive,
so the replacement worker starts on the same machine. ``kill_node``/
``kill_node_in`` SIGKILL the node's *raylet* instead — the process that
reports the node alive to the GCS — so Ray marks the whole node dead, the
autoscaler brings up a replacement under the cluster's compute config, and
the run only continues once the replacement registers. That is the failure
shape a real node loss (hardware fault, preemption) takes, and it is what
``02b_fsdp_fault_tolerance.ipynb`` demos: kill a worker node mid-FSDP, watch
the autoscaler replace it, and watch Ray Train resume from the last
checkpoint on the survivors plus the new node.

The pinned ``pkill -9 -x raylet`` task is fire-and-forget by design: it runs
on the node it kills, so its own result dies with the raylet and waiting on
it would just hang. The driver's node (the head) is never a target.
"""

from __future__ import annotations

import os
import random
import signal
import subprocess
import threading
import time
from typing import Optional

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from ray.util.state import list_actors
from ray.util.state.common import ActorState

_TRAIN_WORKER_CLASS = "RayTrainWorker"


def list_workers() -> list[ActorState]:
    """Return all live ``RayTrainWorker`` actors in the cluster."""
    return list_actors(
        filters=[
            ("class_name", "=", _TRAIN_WORKER_CLASS),
            ("state", "=", "ALIVE"),
        ],
    )


def print_workers() -> None:
    """Pretty-print the current live Ray Train workers."""
    workers = list_workers()
    if not workers:
        print("[kill_train_worker] No live RayTrainWorker actors found.")
        return

    print(f"[kill_train_worker] {len(workers)} live RayTrainWorker actor(s):")
    for i, w in enumerate(workers):
        print(
            f"  [{i}] actor_id={w.actor_id}  pid={w.pid}  node_id={w.node_id}"
        )


def _wait_for_first_worker(
    wait_for_workers: float, poll_interval: float
) -> Optional[list]:
    """Block until at least one ``RayTrainWorker`` is alive.

    Shared by ``kill_in`` and ``kill_node_in``. The wait matters when the
    cluster has to autoscale a GPU node up before training can start — a
    plain ``time.sleep(seconds)`` would fire the kill before any worker
    exists.

    Returns the live workers, or ``None`` if the deadline passed.
    """
    deadline = time.monotonic() + wait_for_workers
    announced = False
    while True:
        try:
            workers = list_workers()
        except Exception as e:
            # State API can be transiently unavailable mid-startup; keep polling.
            workers = []
            if not announced:
                print(
                    f"[kill_train_worker] state API not ready yet ({e!r}); "
                    f"will keep polling.",
                    flush=True,
                )
        if workers:
            print(
                f"[kill_train_worker] saw {len(workers)} RayTrainWorker "
                f"actor(s).",
                flush=True,
            )
            return workers
        if time.monotonic() >= deadline:
            print(
                f"[kill_train_worker] no RayTrainWorker actors appeared "
                f"within {wait_for_workers:.0f}s — giving up.",
                flush=True,
            )
            return None
        if not announced:
            print(
                f"[kill_train_worker] waiting for RayTrainWorker actors "
                f"(up to {wait_for_workers:.0f}s — covers autoscale-up)...",
                flush=True,
            )
            announced = True
        time.sleep(poll_interval)


@ray.remote(num_cpus=0)
def _sigkill_pid(pid: int) -> int:
    os.kill(pid, signal.SIGKILL)
    return pid


@ray.remote(num_cpus=0)
def _pkill_raylet() -> str:
    """SIGKILL the raylet on THIS node, with no other match possible."""
    res = subprocess.run(
        ["pkill", "-9", "-x", "raylet"], capture_output=True, text=True
    )
    return f"pkill exit={res.returncode}: {res.stderr.strip()}"


def kill_worker(index: Optional[int] = None) -> dict:
    """Kill a single Ray Train worker process with SIGKILL.

    Args:
        index: 0-based index into ``list_workers()``. If ``None``, picks a
            random worker. Index 0 is typically rank 0 in practice but this
            is not guaranteed — Ray Train assigns ranks after actor creation.

    Returns:
        A dict with the killed worker's ``actor_id``, ``pid``, ``node_id``.
    """
    workers = list_workers()
    if not workers:
        raise RuntimeError("No live RayTrainWorker actors found.")

    if index is None:
        target = random.choice(workers)
    else:
        if index < 0 or index >= len(workers):
            raise IndexError(
                f"index={index} out of range; {len(workers)} workers alive"
            )
        target = workers[index]

    if not target.pid or not target.node_id:
        raise RuntimeError(
            f"Target worker is missing pid/node_id (state may be "
            f"transient): {target}"
        )

    # Schedule the SIGKILL on the worker's own node so this works on
    # multi-node clusters without shell/SSH access to remote hosts.
    kill_task = _sigkill_pid.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=target.node_id,
            soft=False,
        ),
    ).remote(target.pid)
    ray.get(kill_task)

    return {
        "actor_id": target.actor_id,
        "pid": target.pid,
        "node_id": target.node_id,
    }


def kill_in(
    seconds: float,
    index: Optional[int] = None,
    *,
    wait_for_workers: float = 300.0,
    poll_interval: float = 2.0,
) -> threading.Thread:
    """Schedule a ``kill_worker`` call and return immediately.

    The kill timer starts only **after** at least one ``RayTrainWorker`` actor
    is observed alive. This matters when the cluster has to autoscale a GPU
    node up before training can start — a plain ``time.sleep(seconds)`` would
    otherwise fire before any worker exists.

    Sequence:
      1. Wait for the first ``RayTrainWorker`` to appear (shared helper).
      2. Sleep ``seconds`` (the post-sighting kill delay).
      3. SIGKILL one worker (random by default; or ``index`` if given).

    Lets you queue up the kill *before* the blocking ``trainer.fit()`` cell:

        kill_in(30)            # 30s after the first worker appears
        trainer.fit()

    Args:
        seconds: Delay between first worker sighting and the SIGKILL.
        index: 0-based index into ``list_workers()`` at kill time; ``None``
            picks at random.
        wait_for_workers: Max seconds to wait for the first worker to appear
            (covers autoscale-up). Defaults to 5 minutes.
        poll_interval: Seconds between polls while waiting for workers.
    """

    def _go() -> None:
        workers = _wait_for_first_worker(wait_for_workers, poll_interval)
        if not workers:
            return
        print(
            f"[kill_train_worker] waiting {seconds:.0f}s before SIGKILL.",
            flush=True,
        )
        time.sleep(seconds)
        try:
            killed = kill_worker(index=index)
            print(
                f"[kill_train_worker] SIGKILLed worker "
                f"actor_id={killed['actor_id']} "
                f"pid={killed['pid']} "
                f"node_id={killed['node_id']}",
                flush=True,
            )
        except Exception as e:
            print(f"[kill_train_worker] kill failed: {e!r}", flush=True)

    t = threading.Thread(target=_go, daemon=True, name="kill_train_worker")
    t.start()
    return t


def kill_node(node_id: Optional[str] = None, *, exclude_head: bool = True) -> dict:
    """Kill a worker NODE by SIGKILLing its raylet, not just a worker process.

    Picks a node that hosts at least one live ``RayTrainWorker`` (random
    among candidates, or the given ``node_id``), pins a ``num_cpus=0`` task to
    that node, and runs ``pkill -9 -x raylet`` on it. The raylet is the
    process that reports the node alive to the GCS, so its death marks the
    whole node dead: every actor and task resident on it is lost, the
    autoscaler replaces the node per the cluster's compute config, and Ray
    Train rebuilds the worker group and resumes from the latest checkpoint
    under ``FailureConfig.max_failures``.

    The kill task's result is never awaited — the task lives on the node it
    kills, so its return value dies with the raylet.

    Args:
        node_id: Hex node id to kill. If ``None``, picks a random non-head
            node hosting a live train worker.
        exclude_head: Never target the driver's (head) node. Keep this True
            in notebooks run on the head — a head raylet kill ends the
            driver and the demo with it.

    Returns:
        A dict with the killed ``node_id`` and how many ``RayTrainWorker``
        actors were resident on it.
    """
    driver_node = str(ray.get_runtime_context().get_node_id())
    workers = list_workers()
    if not workers:
        raise RuntimeError("No live RayTrainWorker actors found.")
    candidates = sorted({str(w.node_id) for w in workers if w.node_id})
    if exclude_head:
        candidates = [n for n in candidates if n != driver_node]
    if not candidates:
        raise RuntimeError(
            "No RayTrainWorker actors on non-head nodes found — refusing to "
            "kill the head node."
        )
    if node_id is None:
        target = random.choice(candidates)
    else:
        target = str(node_id)
        if target not in candidates:
            raise ValueError(
                f"node_id {target} hosts no live RayTrainWorker "
                f"(candidates: {candidates})"
            )
    lost = sum(1 for w in workers if str(w.node_id) == target)
    _pkill_raylet.options(
        scheduling_strategy=NodeAffinitySchedulingStrategy(
            node_id=target,
            soft=False,
        ),
    ).remote()
    print(
        f"[kill_train_worker] SIGKILLed raylet on node {target} — "
        f"{lost} RayTrainWorker actor(s) lost with it. "
        f"Expect: node marked dead -> autoscaler replaces it -> "
        f"Ray Train rebuilds the group and resumes from the last checkpoint.",
        flush=True,
    )
    return {"node_id": target, "train_workers_lost": lost}


def kill_node_in(
    seconds: float,
    node_id: Optional[str] = None,
    *,
    wait_for_workers: float = 300.0,
    poll_interval: float = 2.0,
) -> threading.Thread:
    """Schedule a ``kill_node`` call and return immediately.

    Same wait-then-sleep-then-kill contract as ``kill_in``, but the target
    is a whole worker node's raylet (see ``kill_node`` instead of a single
    worker process):

        kill_node_in(90)       # a worker NODE dies ~90s after the first
                              # worker actor appears
        trainer.fit()
    """
    def _go() -> None:
        workers = _wait_for_first_worker(wait_for_workers, poll_interval)
        if not workers:
            return
        print(
            f"[kill_train_worker] waiting {seconds:.0f}s before the node kill.",
            flush=True,
        )
        time.sleep(seconds)
        try:
            kill_node(node_id=node_id)
        except Exception as e:
            print(f"[kill_train_worker] node kill failed: {e!r}", flush=True)

    t = threading.Thread(target=_go, daemon=True, name="kill_train_worker_node")
    t.start()
    return t
