#!/bin/bash
# Unattended daily data pull (systemd user timer pumpordump-daily). Downloads only: no scoring, no commits, no uploads.
# Waits for a Kaggle refresh newer than the last one pulled (train.csv creation time, kept in runs/last_pull_ts), then
# pull_day.sh, fetch_standings.py and predict_all.py. The comparison does not use the local clock: it can be hours off
# right after wake-up (4dn).
cd /home/vbs2004/Downloads/pumpordump
LOG=runs/auto_$(date -u +%F).log
exec >> "$LOG" 2>&1
echo "== start $(date -u)"
last=$(cat runs/last_pull_ts 2>/dev/null)
new=
for i in $(seq 1 23); do                                   # 3 quick checks (network may still be coming up), then every 30 min for ~10 h
  ts=$(.venv/bin/kaggle competitions files memecoins-pump-or-dump --page-size 200 2>/dev/null | awk '$1=="train.csv"{print $3" "$4}')
  if [ -n "$ts" ] && [ "$ts" != "$last" ]; then new=1; break; fi
  echo "$(date -u +%T) no new refresh yet (train.csv '$ts', last pulled '$last')"
  if [ "$i" -le 3 ]; then sleep 120; else sleep 1800; fi
done
[ -z "$new" ] && { echo "no new refresh: nothing pulled"; exit 0; }
[ "$(df --output=avail -BM /home | tail -1 | tr -dc 0-9)" -lt 1000 ] && { echo "disk below 1 GB: pull skipped"; exit 1; }
./pull_day.sh && echo "$ts" > runs/last_pull_ts
.venv/bin/python fetch_standings.py
# predict the current test day with every candidate right after the pull (4dj, 4dk)
systemd-inhibit --what=sleep:idle --why="version predictions" .venv/bin/python predict_all.py
echo "== end $(date -u)"
