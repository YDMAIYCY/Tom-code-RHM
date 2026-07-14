#!/usr/bin/env bash
# Append one compact, persistent learning record after every autoresearch iteration.

set -euo pipefail

readonly WINDOWS_JQ="/mnt/d/anaconda3/Library/mingw-w64/bin/jq.exe"

resolve_jq() {
  command -v jq 2>/dev/null || { [ -x "$WINDOWS_JQ" ] && printf '%s\n' "$WINDOWS_JQ"; }
}

input="$(cat)"
jq_bin="$(resolve_jq)"
[ -n "$jq_bin" ] || { echo "jq is required for autoresearch hooks" >&2; exit 1; }
cwd="$($jq_bin -r '.cwd' <<<"$input" | tr -d '\r')"
file="$cwd/.auto/learnings.md"

mkdir -p "$(dirname "$file")"
printf -- '- run=%s status=%s metric=%s hypothesis=%s learned=%s next=%s\n' \
  "$($jq_bin -r '.run_entry.run' <<<"$input" | tr -d '\r')" \
  "$($jq_bin -r '.run_entry.status' <<<"$input" | tr -d '\r')" \
  "$($jq_bin -r '.run_entry.metric' <<<"$input" | tr -d '\r')" \
  "$($jq_bin -r '.run_entry.asi.hypothesis // "-"' <<<"$input" | tr -d '\r')" \
  "$($jq_bin -r '.run_entry.asi.learned // "-"' <<<"$input" | tr -d '\r')" \
  "$($jq_bin -r '.run_entry.asi.next_focus // "-"' <<<"$input" | tr -d '\r')" \
  >> "$file"
