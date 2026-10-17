#!/usr/bin/env bash
# Pull the latest competition refresh: CSVs, the day tapes of the current window we don't have yet, and archive train.csv.
# Only days from the first training day to the test day are fetched (the archive goes back further; we skip it).
# Usage: ./pull_day.sh            (run from the project root)
set -euo pipefail
cd "$(dirname "$0")"
K=.venv/bin/kaggle
C=memecoins-pump-or-dump
# Kaggle storage returns 429 in bursts; retry each download with backoff.
dl() { for w in 0 20 60 120; do sleep $w; $K competitions download -c $C -f "$1" -p data -q && return 0; echo "retry $1 after 429"; done; return 1; }

remote_ts=$($K competitions files $C --page-size 200 | awk '$1=="train.csv"{print $3" "$4}')
echo "Kaggle train.csv created: $remote_ts"

for f in train.csv test.csv train_archive.csv sample_submission.csv pumpfun_token_creation.csv pfamm_migrations.csv ranking_history.csv; do
  dl "$f"
done
for z in data/*.zip; do [ -f "$z" ] && unzip -o -q "$z" -d data && rm "$z"; done

read -r lo td < <(.venv/bin/python - <<'E'
import pandas as pd
day = lambda d: pd.to_datetime(d.mt, unit='s').dt.strftime('%Y-%m-%d')
print(day(pd.read_csv('data/train.csv')).min(), day(pd.read_csv('data/test.csv')).iloc[0])
E
)
echo "window: $lo .. $td"
# fetch tapes inside the window that are missing or whose size differs from Kaggle's (tapes get re-issued, 4cc);
# a re-fetched file replaces the old one in place, so disk use stays flat
while read -r d sz; do
  dd=${d:4:10}
  if [[ "$dd" < "$lo" || "$dd" > "$td" ]]; then continue; fi
  if [ ! -f "data/$d" ]; then echo "new tape: $d"; dl "$d"
  elif [ "$(stat -c %s "data/$d")" != "$sz" ]; then echo "re-issued tape: $d"; rm -f "data/$d"; dl "$d"
  fi
  for z in data/*.zip; do [ -f "$z" ] && unzip -o -q "$z" -d data && rm "$z"; done
done < <($K competitions files $C --page-size 200 | awk '$1 ~ /^day_/ {print $1, $2}')
for z in data/*.zip; do [ -f "$z" ] && unzip -o -q "$z" -d data && rm "$z"; done

.venv/bin/python - <<'E'
import pandas as pd, shutil
t = pd.read_csv('data/train.csv'); s = pd.read_csv('data/test.csv'); ss = pd.read_csv('data/sample_submission.csv')
day = lambda d: pd.to_datetime(d.mt, unit='s').dt.strftime('%Y-%m-%d')
lo, hi, td = day(t).min(), day(t).max(), day(s).iloc[0]
assert len(ss) == len(s) and set(ss.mint) == set(s.mint), 'sample_submission does not match test.csv'
dst = f'data_archive/train_window_{lo}_to_{hi[5:]}.csv'
shutil.copy('data/train.csv', dst)
print(f'train {len(t)} tokens {lo}..{hi} | test {len(s)} tokens on {td} | archived -> {dst}')
E
ls data_archive
df -h /home | tail -1
