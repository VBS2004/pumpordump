# Daily routine

**Automated (since 10-26, extended 11-02):** the user timer `pumpordump-daily` (13:00 UTC = 18:30 IST, needs a logged-in, awake laptop) runs `daily_auto.sh`: it waits for the refresh, checks disk ≥ 2 GB, runs `pull_day.sh`, `fetch_standings.py`, then `predict_all.py`. That last step predicts the new test day with 14 candidates **right after the pull**, i.e. on the tapes the bot sees (4dj/4dk); output in `runs/auto_pred/`. Steps 1-2 below are then already done. Check `runs/auto_<UTC date>.log` and go to step 3.

Kaggle refreshes the data once a day, usually 08:15-11:50 UTC (13:45-17:20 IST). The bot's rotation and the standings follow, usually 10:40-15:20 UTC. All commands from the project root.

## 1. Pull the refresh

```bash
.venv/bin/kaggle competitions files memecoins-pump-or-dump --page-size 200 | awk '$1=="train.csv"'   # date = today?
./pull_day.sh            # CSVs + new or re-issued tapes inside the window (size check), sample/test check, archives train.csv; retries 429s
df -h /home | tail -1    # each day adds ~0.4-0.6 GB
```

If a day was missed, just pull today's: the window covers the gap. The archive then lacks that day's window file, which is harmless.

## 2. Save the standings (after the rotation)

```bash
.venv/bin/python fetch_standings.py     # writes standings/<test day>.md, prints our row
```

The page shows only the latest test day. Missed days are in `data/ranking_history.csv` (pulled with the data, one day behind). To see the exact submission the bot scored, the user sends `/takes YYYY-MM-DD`; compare with `bot_vs_local.py` (files in `data/bot_takes/`).

## 3. Score and predict

```bash
.venv/bin/python score_auto_pred.py    # forward test: every candidate's immediate prediction scored on labels, vs /takes where present
```

Immediate predictions are the main evidence (the bot uses tapes as first published; later pulls see re-issued tapes with more rows and overstate takes, 4di/4dl). The older backtest scripts below run on today's tapes; use them only for comparisons inside one run.

```bash
.venv/bin/python daily_compare.py v9 v10 v11   # scores saved runs/sub_<v>_<day>.csv on labels; predicts the current test day
.venv/bin/python confirm_fresh.py           # fresh-day scoreboard (10-12+): v9 vs registered candidates (C1 = v10's rule)
```

- The prediction for the ranked version is the take count to compare with the bot's row for that test day.
- The newest labelled day stops at 22:00 UTC (2-hour embargo); it is complete one refresh later.
- Saved picks go stale when Kaggle re-issues tapes after they were made (4ch): if the pull re-fetched tapes, score fresh days with rebuilds (v10 vs v11 on each fresh day: `rebuild_day.py solution.py <day>` and `solution_v11.py`).
- To score a version on a past day without saved picks: `.venv/bin/python rebuild_day.py <version .py> <YYYY-MM-DD> <scratch dir>`.

## 4. Log

- `research.md`: bot daily log table (section 4al, rows per test day) and a short dated section for anything new.
- `STATE.md`: section 2 (bot record) and anything that changed.
- Commit and push (`Co-Authored-By` line as instructed in the session).

## 5. Uploading a new version (user does the upload)

1. `build_nb.py`, execute the notebook with nbconvert, check it equals the script run, static scan (no network, shell, pickle, installs).
2. Predict the trial take count for the bot's current test day (run on the current data).
3. Send `solution.ipynb` with SendUserFile; the user uploads it and sends `/use vN` or `/use latest`.
4. If the trial take count differs, check near-ties first (`4bk`): list tokens with EV near 0.2 and tp choices with close EVs, and see whether flipping them reproduces the bot's score once labels arrive.
