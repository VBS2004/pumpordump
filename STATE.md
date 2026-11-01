# Current state (handoff)

Last updated: 2026-10-26 (~00:30 UTC). Read this first after a context reset, then `ROUTINE.md` for the daily steps. `research.md` is the full lab notebook (sections 4 to 4cb, in order; the newest work is at 4am onward).

## 1. Competition and scoring

- Kaggle "Memecoins: Pump or Dump?" (`memecoins-pump-or-dump`, competitionId 164112). For each pump.fun token, 60 s after migration, submit `tp` = 0 (skip) or a take-profit level in [3, 100]. Hit (`max_x >= tp`): `tp - 1.3`; miss: `max(final_x - 1.3, -1)`.
- **Official scoring = the Telegram league bot** (@pumpfun_competition_bot): it retrains the notebook daily on the last 30 labelled days (minus the 2 hours before the test day) and scores one new test day. **Final result = sum of the 14 daily scores on 1-14 December 2026, using the version ranked at the freeze, 30 Nov 2026 23:59 UTC.** Everything before is practice and does not count.
- A version counts only for test days that start (00:00 UTC) after its upload. The ranked version is the latest eligible one unless pinned with `/use vN` (`/use latest` follows the newest upload).
- Standings page = one test day's PnL, rewritten once a day after the rotation (usually 10:40-15:20 UTC). The page shows only the latest day: save it daily with `fetch_standings.py` (tables in `standings/`). Standings name **dataarthur** (Kaggle user VBS2004); linked, prize-eligible.
- The user uploads notebooks from their phone; Claude sends `solution.ipynb` with SendUserFile and predicts the bot's trial take count before each upload.

## 2. Bot status (as of 10-23)

- **Ranked: v10** (`/use v10` sent 10-15; first ranked test day 10-15; v9 ranked through 10-14). v10 trial on 10-12: -1.00, 1 take (local now 1 too, 4cd).
- **Local tapes were stale** (4cc); fixed: `pull_day.sh` re-fetches any window tape whose size differs. After the re-fetch, v10 on 10-12 gives 1 take, as the bot (4cd). Re-issues keep happening (10-07, 10-08 again on 10-14), so always pull with `pull_day.sh`.
- Bot daily record (test day: version, takes, score, place):
  10-03 v2 7 -7.00 (30/34) · 10-04 v6 2 -2.00 (33/42) · 10-05 v6 2 +0.65 (14/47) · 10-06 v7 5 +1.40 (21) · 10-07 v7 6 -6.00 (47/55) · 10-08 v7 5 +1.70 (13/56) · 10-09 v9 8 -8.00 (60) · 10-10 v9 4 +6.10 (10/65) · 10-11 v9 2 +2.70 (24/66) · 10-12 v9 2 -2.00 (54) · 10-13 v9 13 -7.49 (50/82) · 10-14 v9 4 -4.00 (69/83) · 10-15 **v10** 0 +0.00 (31/89; local 2 near-ties) · 10-16 v10 0 +0.00 (37/92; local 1, EV 0.228, it hit) · 10-17 v10 1 -1.00 (50/98) · 10-18 v10 0 +0.00 (26/101) · 10-19..10-23 v10 0 takes every day (14th-43rd).
- **v10 confirmed over v9 on 5 fresh days (4cu): +13.93 [+9.79, +18.85], 5/5 days.** Over 10 fresh days (10-12..10-21) v10 vs v9 +7.24 [-9.30, +22.12] (4cv). Candidates (4cv): C4 logit mean rejected (-3.21), C5 margin 0.1 rejected (-0.01), C6 margin 0.15 +1.70 on 1 differing day, still open.
- **`ranking_history.csv`** (in the Kaggle data, one day behind the page) has every day's table: days are no longer lost. **`/takes YYYY-MM-DD`** in the bot returns the exact scored submission; token-level check (4cn): the bot runs the same model incl. CatBoost; differences are edge tokens. Every version placed in the real standings 10-04..10-15 (4cn): v10 +3.60 / v11 +3.20 (12th of 42), v9 -25.25 (35th), actual record -16.94 (30th); leader +101.61.
- Bot vs local: take counts usually match; they can differ when a decision sits within numeric noise of a tie (buy threshold 0.2, or two tp levels with nearly equal EV). Verified twice by reconstructing the bot's score from labels (4bk). Not a logic difference.
- The bot status line "Trial score on that test day: ..." shows the stored upload trial of the ranked version, not a daily score.

## 3. Version history (short; details in research.md)

| version | change | evidence |
|---|---|---|
| v1-v6 | features (pool first 60 s, curve, cross-wallet, launch, holdings, buyer track records), LightGBM+ExtraTrees per level 3/4/5/7, per-token miss model, EV rule margin 0.2 | 4a-4ak |
| v7 | - calendar features (`dow`, `hour`); + curve-buyer track records; records from pool+curve buys combined | 4an-4ar |
| v8 | 10 LightGBM seeds, 1000 ExtraTrees trees (run-to-run noise -56%) | 4av-4aw |
| v9 | + CatBoost as third family, equal thirds | AUC +0.0044 [+0.0032, +0.0055] vs v8 (4bi) |
| **v10** | v9 + shrink P_k for k >= 4 by 30% toward the training base rate before choosing the level | 22 days +85.0 vs +76.7; fresh 10-04..10-11 +2.9 vs -13.4; weight plateau 0.7-0.9 (4bq, 4bu, 4cb) |

Kept runnable: `versions/solution_v6.py` ... `solution_v9.py` (+ `.ipynb`); `solution.py` / `solution.ipynb` = v10 (sha256 `22559d34e86006af...`).

## 4. Current solution (v10) in one paragraph

`solution.py` (source of truth, `# %%` cells) → `build_nb.py` → `solution.ipynb`. 79 features: pool first 60 s (`p_*`), curve (`c_*`), cross-wallet (`x_*`), launch counts, holdings (`h_*`), first-minute pool buyers' track records (`w_*`) and curve buyers' track records (`cw_*`), records from each wallet's pool and curve buys combined (one-hour rule; test day as of start - 3600), wallet tapes only inside the window. Per level k in {3, 4, 5, 7}: P = equal average of LightGBM (10 seeds, 300 trees, 7 leaves, lr 0.03), ExtraTrees (1000 trees, signed-log inputs) and CatBoost (500 it, depth 6, lr 0.05; falls back to two families if missing). **v10:** P_k for k >= 4 → 0.7 P_k + 0.3 base_k, then non-increasing in k. Miss model H_k per token (LightGBM Huber + ExtraTrees). EV_k = P_k (k - 1.3) + (1 - P_k) H_k; tp = argmax level if EV > 0.2. ~160 s, 3.7 GB, CPU, offline, trains inside the run.

## 5. Open evaluation: fresh-day confirmation (4bs)

- Days 10-12 onward were never looked at when choosing anything. `confirm_fresh.py` computes v9's components on each fully labelled fresh day (cached in `cache/fresh_components.parquet`) and scores v9 vs C1 (= v10's rule). This decides which version is ranked at the 30 Nov freeze. Rule: v10 confirmed if it beats v9 over >= 5 fresh days with the 90% day-bootstrap interval of the difference above 0; "promising" if ahead on >= 4 differing days.
- Add a candidate to `CANDIDATES` in `confirm_fresh.py` only after registering it in `research.md` before its days' labels arrive.

## 6. Key findings

- Signal by strength: wallet track records (AUC +0.023) > first-minute pool microstructure > CatBoost as third family (+0.0045) > holdings (+0.005) > curve/launch.
- The model side looks saturated: launch metadata, CatBoost weight/seeds/capacity, LightGBM capacity, seller records, market temperature all failed (4ba-4bz).
- **Winner's curse in the level choice (4bp):** all-token calibration is fine, but v9's chosen trades at tp 4/5/7 hit ~60% of their predicted rate on 10-04..10-11; tp 3 picks are honest. v10's shrink targets this.
- Model noise is large: column order or tie order of same-second tokens can move a day by several points; version gaps under ~10 points over 14 days are noise unless the signal metric agrees.
- Labels exist only inside each `train.csv` window; archive every refresh (`pull_day.sh` does). Tapes were re-issued on Kaggle around 10-10 with two extra columns (`signers`, `num_signatures`); existing columns identical, local copies fine.

## 7. Rejected (do not retry without a new reason)

Joint monotone model + Platt; recency weighting; pessimistic bootstrap / per-level isotonic; creator history; richer wallet stats; direct payoff regression; margins 0/0.1/0.15/0.25/0.3; level 10; archive tapes outside the window; calendar features; market temperature; LightGBM capacity 15/600 (fresh-day re-test 4bp); launch metadata (4bv); CatBoost blends K1-K3 (4bx); seller track records (4bz); adaptive per-level shrink (4ca); tp 3 only and margin 0.4 for k >= 4 (4br); disagreement penalty, P3 gate (4cj); new tape columns (4cm, near miss); H2O AutoML as fourth family (4co); stacking / bagged ridge / mean of 7 members (4cq; logit mean = candidate C4); level 10 under the shrink (4ct); A+B+C routing/urgency/fee spend (4db near miss; fresh-day re-test 4dd rejected, as was N from 4ck); D narrative outcome (4dg, AUC -0.0018 [-0.0028, -0.0008]).

## 8. Data and environment

- Root `/home/vbs2004/Downloads/pumpordump`. Env `.venv` (uv, Python 3.12; pandas 3.0.6, numpy 2.5.3, lightgbm 4.7.0, scikit-learn 1.9.1, catboost 1.2.10). `.venv_pd2` = older stack for compatibility checks.
- `data/`: tapes 08-31..10-15; window train 09-15..10-14 (20,093 tokens), test 10-15 (504); `train_archive.csv` (08-21..09-14). `data_archive/`: one `train_window_*.csv` per refresh pulled (gaps on missed days are harmless; labels overlap). Disk **4.2 GB free** (each day ~0.4-0.6 GB). If space runs low: tapes before the bot's window start are only used by old backtests (user decides before deleting).
- Kaggle CLI token in `~/.kaggle/`; Kaggle storage returns 429 in bursts (`pull_day.sh` retries). Standings via the page API (`fetch_standings.py`).
- Repo: private github.com/VBS2004/pumpordump, branch `main`; never commit data, caches, `runs/`, submissions, public notebooks (`.gitignore`).
- Kaggle skill: `~/.claude/skills/tabular-timeseries-kaggle/` (`references/lessons.md`): append general lessons.

## 9. Next steps

**Latest (10-26):** public notebooks checked: wallet-sniper rejected (4cx, claims do not reproduce), wallet-transformer no better than v10 and takes 0 in this market (4cy). v10 stays ranked; bot 0 takes on 10-18..10-24. Daily pull timer installed 10-26 (`systemctl --user list-timers pumpordump-daily.timer`): 13:00 UTC = 18:30 IST, runs `daily_auto.sh` (pull + standings, log `runs/auto_<date>.log`). Linger is off, so it runs only while the user is logged in; `Persistent=true` catches up a missed run at next login. Models/confirm_fresh are not automated.


1. **v11 = v10 + `train_archive.csv`, 45-day window** (4cf/4cg/4ci) built and checked (`solution_v11.ipynb`, sha `5bc8f4e7...`); predicted trial on 10-15: 1 take (near-tie). Upload is the user's call (practice). Score v11 vs v10 daily on fresh days with `rebuild_day.py` (latest tapes). Other 4ce ideas (disagreement penalty, P3 gate, new tape columns) untested.
2. Daily (`ROUTINE.md`): pull, standings, predictions, `confirm_fresh.py`; log bot rows in `research.md` bot table and here.
3. Around 10-18/19 (5+ fresh days): read the v9 vs v10 confirmation; the version ranked at the freeze follows it.
4. New ideas need a new information source or a decision-layer change; register before running (research.md), evaluate on days not used for the idea.
