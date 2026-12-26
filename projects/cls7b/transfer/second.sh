set -eu
cd "$HOME/ai"
dir="logs/fw-transfer/$(cat logs/fw-transfer/latest)"
while [ ! -e "$dir/exit.code" ]; do sleep 3; done
test "$(cat "$dir/exit.code")" = 0
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
exec python -u projects/cls7b/transfer/more.py
