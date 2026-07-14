#!/usr/bin/env bash
# Detect three repeated discard reasons and steer the next RHTP iteration.

set -euo pipefail

readonly WINDOW_SIZE=3
readonly WINDOWS_JQ="/mnt/d/anaconda3/Library/mingw-w64/bin/jq.exe"

resolve_jq() {
  command -v jq 2>/dev/null || { [ -x "$WINDOWS_JQ" ] && printf '%s\n' "$WINDOWS_JQ"; }
}

input="$(cat)"
jq_bin="$(resolve_jq)"
[ -n "$jq_bin" ] || { echo "jq is required for autoresearch hooks" >&2; exit 1; }
cwd="$($jq_bin -r '.cwd' <<<"$input" | tr -d '\r')"
log_file="$cwd/.auto/log.jsonl"

[ -f "$log_file" ] || exit 0

reasons="$(
  "$jq_bin" -r 'select(.run != null and .status == "discard") | .asi.learned // .description // ""' "$log_file" \
    | tr -d '\r' \
    | tail -n "$WINDOW_SIZE"
)"
count="$(printf '%s\n' "$reasons" | sed '/^$/d' | wc -l | tr -d ' ')"
[ "$count" -lt "$WINDOW_SIZE" ] && exit 0

unique_count="$(printf '%s\n' "$reasons" | sed '/^$/d' | sort -u | wc -l | tr -d ' ')"
[ "$unique_count" -ne 1 ] && exit 0

printf '%s\n' \
  "The last three runs failed for the same reason: $reasons" \
  "Stop varying strategic goals. Inspect PlanTask specificity and task-code traceability first."
