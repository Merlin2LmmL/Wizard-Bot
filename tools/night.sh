#!/bin/sh
# Start or resume the overnight run in tmux: ~/wizard-work/tools/night.sh
cd "$(dirname "$0")/.."
tmux has-session -t night 2>/dev/null && { echo "already running"; exit; }
tmux new-session -d -s night "python3 -u tools/night.py round2.bin night 2>&1 | tee -a night.out"
