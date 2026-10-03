#!/usr/bin/env bash
# Pull the latest competition refresh: CSVs, any day tapes we don't have yet, and archive train.csv.
# Usage: ./pull_day.sh            (run from the project root)
set -euo pipefail
cd "$(dirname "$0")"
K=.venv/bin/kaggle
C=memecoins-pump-or-dump

remote_ts=$($K competitions files $C --page-size 200 | awk '$1=="train.csv"{print $3" "$4}')
echo "Kaggle train.csv created: $remote_ts"

for f in train.csv test.csv sample_submission.csv pumpfun_token_creation.csv pfamm_migrations.csv; do
  $K competitions download -c $C -f "$f" -p data -q
done
for d in $($K competitions files $C --page-size 200 | awk '$1 ~ /^day_/ {print $1}'); do
  [ -f "data/$d" ] || { echo "new tape: $d"; $K competitions download -c $C -f "$d" -p data -q; }
done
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
