#!/usr/bin/env bash
# Extract each .tar argument into a job-specific directory before running the command.
# Each archive must contain a single top-level folder. DD_STAGE_DIR overrides TMPDIR.
set -euo pipefail
PARENT=${DD_STAGE_DIR:-${TMPDIR:-/tmp}}; mkdir -p "$PARENT"
STAGE=$(mktemp -d "$PARENT/cs_${SLURM_JOB_ID:-$$}_XXXXXX")
trap 'rm -rf "$STAGE"' EXIT
first_member() {   # the first member's top-level directory; `head` closes the pipe early, so tar's SIGPIPE exit must not abort the script
  tar -tf "$1" 2>/dev/null | head -n 1 | cut -d/ -f1 || true
}
args=()
for a in "$@"; do
  if [[ "$a" == *.tar && -f "$a" ]]; then
    top=$(first_member "$a"); [ -n "$top" ] || { echo "$a: cannot read the first member"; exit 1; }
    dst="$STAGE/$top"
    if [ ! -d "$dst" ]; then echo "staging $a -> $dst"; tar -xf "$a" -C "$STAGE"; fi
    [ -d "$dst" ] || { echo "$a: no top-level folder $top after extraction"; exit 1; }
    args+=("$dst")
  else
    args+=("$a")
  fi
done
echo "running: ${args[*]}"
"${args[@]}"
