set -eu
cd ~/ai
d=logs/ablate-main/$(cat logs/ablate-main/latest)
while [ ! -e "$d/exit.code" ]; do sleep 2; done
export OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1
exec python -u projects/cls7b/transfer/factorial/experiment.py independent
