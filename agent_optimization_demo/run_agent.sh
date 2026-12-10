#!/bin/bash
# Run the agent with no human in the loop, with the same prompt as the live demo.
# The transcript goes to /mnt/cluster_storage/catalog_demo/logs/agent-<time>.jsonl.
#
#   bash run_agent.sh
set -uo pipefail
cd "$(dirname "$0")"
unset HTTPS_PROXY https_proxy ANTHROPIC_BASE_URL ANTHROPIC_CUSTOM_HEADERS API_TIMEOUT_MS ANTHROPIC_MODEL \
  ANTHROPIC_SMALL_FAST_MODEL CLAUDE_CODE_SUBAGENT_MODEL ANTHROPIC_DEFAULT_{FABLE,HAIKU,OPUS,SONNET}_MODEL
log=/mnt/cluster_storage/catalog_demo/logs/agent-$(date +%m%d-%H%M%S).jsonl
mkdir -p "$(dirname "$log")"
prompt="$(sed '1,/^---$/d' AGENT_PROMPT.md)

You run unattended: nobody can answer questions. Run each command in the foreground and wait for it.
Do not stop before REPORT.md is written."
echo "transcript: $log"
~/.local/bin/claude -p "$prompt" --permission-mode bypassPermissions --output-format stream-json --verbose > "$log" 2>&1
echo "agent finished: exit $?"
