#!/bin/bash
# rebuild every kept version on each saved standings day with labels; RESULT lines -> runs/allver.log
cd /home/vbs2004/Downloads/pumpordump
[ -n "$1" ] && while kill -0 $1 2>/dev/null; do sleep 20; done     # optional: wait for a running job (pid)
for d in 2026-10-08 2026-10-09 2026-10-12 2026-10-13 2026-10-15; do
  for v in versions/solution_v6.py versions/solution_v7.py versions/solution_v8.py versions/solution_v9.py solution.py solution_v11.py; do
    echo "$v $d"
  done
done | xargs -P 2 -L 1 bash -c 'n=$(basename $0 .py); .venv/bin/python rebuild_day.py $0 $1 runs/av_${n}_$1 > runs/av_${n}_$1.log 2>&1; grep RESULT runs/av_${n}_$1.log || echo "FAIL $0 $1"' >> runs/allver.log
echo DONE >> runs/allver.log
