#!/bin/bash
# Unattended daily data pull (systemd user timer pumpordump-daily). Downloads only: no scoring, no commits, no uploads.
# Waits for today's Kaggle refresh (train.csv dated today, UTC), then pull_day.sh and fetch_standings.py.
cd /home/vbs2004/Downloads/pumpordump
LOG=runs/auto_$(date -u +%F).log
exec >> "$LOG" 2>&1
echo "== start $(date -u)"
today=$(date -u +%F)
for i in $(seq 1 20); do                                   # up to ~10 h of 30-min checks
  ts=$(.venv/bin/kaggle competitions files memecoins-pump-or-dump --page-size 200 2>/dev/null | awk '$1=="train.csv"{print $3}')
  [ "$ts" = "$today" ] && break
  echo "$(date -u +%T) refresh not out yet (train.csv $ts)"; sleep 1800
done
[ "$(df --output=avail -BG /home | tail -1 | tr -dc 0-9)" -lt 2 ] && { echo "disk below 2 GB: pull skipped"; exit 1; }
./pull_day.sh
.venv/bin/python fetch_standings.py
# predict the current test day right after the pull (tapes as the bot sees them, before later re-issues; 4di)
td=$(.venv/bin/python -c "import pandas as pd; print(pd.to_datetime(pd.read_csv('data/test.csv').mt.min(), unit='s').strftime('%F'))")
systemd-inhibit --what=sleep:idle --why="v10 prediction" .venv/bin/python -c "import solution as m; m.main(out='runs/auto_pred_v10_$td.csv')" && echo "predicted $td: runs/auto_pred_v10_$td.csv"
echo "== end $(date -u)"
