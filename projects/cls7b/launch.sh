#!/usr/bin/env bash
set -eu
cd "$HOME/ai"
for job in cls7b-weights cls7b-tok; do
    d="logs/$job/$(cat logs/$job/latest)"
    while [ ! -f "$d/exit.code" ]; do sleep 8; done
    if [ "$(cat "$d/exit.code")" != 0 ]; then echo "$job failed"; exit 2; fi
done
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_PROGRESS_BARS=1
exec python -u projects/cls7b/run7b.py "$@"
