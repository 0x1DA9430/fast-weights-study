set -eu
cd "$HOME/ai"
d="logs/cls-verify/$(cat logs/cls-verify/latest)"
while [ ! -f "$d/exit.code" ]; do sleep 2; done
test "$(cat "$d/exit.code")" = 0
export HF_HUB_OFFLINE=1 OMP_NUM_THREADS=4 HF_HUB_DISABLE_PROGRESS_BARS=1
exec python -u projects/cls7b/heldout.py
