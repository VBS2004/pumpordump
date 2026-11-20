# Current state (handoff)

Last updated: 2026-11-20 (22:50 UTC / 11-21 04:20 IST). Read this first after a context reset, then `ROUTINE.md` for the daily steps. `research.md` is the full lab notebook (sections 4 to 4eh, in order; newest at the end).

## 0. Where things stand (short)

- **Ranked on the bot: v12** (user confirmed on 11-17 that `/use v12` was sent; trial 0 takes on 11-14, as predicted; look-ahead check passed). It counts from the first test day that starts after its upload (11-16 or 11-17). The bot's reply of 11-16 named "v11" as the version ranked before it; which file that was is still unanswered (4ea). The freeze is 30 Nov 23:59 UTC.
- **League (4eb, 11-17):** 11-02..11-15 (14 days) us +1.14 on 15 takes, 26th of 148 (1st +15.83, 10th +6.74); 10-16..11-15 (31 days) +2.07, 12th of 92. A daily place on a zero-take day is a tie among about 100 entrants.
- **Where the gap is (4eb):** the 14-day top 10 made +12.8 on 11-02 and 11-03 together and -2.8 on the other twelve days. We took 0 on 11-02. In the backtest v12's features ranked 11-02 well (7 of the top 10 by EV hit 3x) but the best EV was 0.13, under the 0.2 margin. A fixed lower margin gives it back on cold days (+1.93 on 102 takes at 0.1 against +2.77 on 40 at 0.2).
- **R (4ec/4ed) done:** the leaders' 14-day edge came from two warm days (11-02/11-03), not better ranking. Our ranking is as good as or better than their released notebooks. The only lead is a blend with viktorparamonov's probabilities.
- **In progress, 4ee (registered 11-20):** B = mean of the U1 (v12-like) and viktorparamonov calibrated P for k 3/4/5/7, then the v10 rule, against U1, on 11-13 onward. Pass if the gain interval is above 0 and pnl ≥ U1 − 5, with at least 6 days; decide by 11-25. **Interim on 5 days: −0.0051 [−0.0145, +0.0042]** (4eh), so a pass is unlikely. Kernels per new day: `ONLY30=1 build_kexp.py --u f1 <day>` (U30) and `build_krep.py vp <suffix> <day>`. Outputs go to `runs/kexp/b_out/` and are scored with `score_b.py`.
- **v13** (`solution_v13.py/.ipynb`, v12 + blend) is built but not uploadable: 3,114 s on Kaggle against the one-hour limit. Window-limited tapes save no time (4eh). If B passes, restructure first: v12 submission first, then his code under an alarm deadline.
- **Review of 11-15 (research.md 4dn), the main facts:**
  - A 14-day window is won with +20 to +40, usually on 100-250 trades; 10th place needs about +9. We make about 20 trades in 14 days at +0.11 per trade, the same per-trade edge as the high-volume leaders.
  - v10 earns only in a hot market (backtest about +47 per 14 days in the hot period, optimistic) and about zero in the cold market since mid-October, at any margin.
  - **The bot-vs-local mismatch is CatBoost seed noise, not tapes.** Tape row counts are identical across pulls (the 4di/4dl tape hypothesis is withdrawn). v10 has one CatBoost seed and CatBoost drives the takes; another seed changes about 30% of the picks.
  - The organisers released three league notebooks on 11-08 (Petro S, emoslut, viktorparamonov); they and 15 other new public notebooks are in `public_nbs/new_1115/`.
- **Results of the 11-15 tests (4dt, 4dw, 4dx, 4dz), test days 10-30..11-12:**
  - S (10 CatBoost seeds): **pass**, +0.0015 [+0.0002, +0.0026].
  - U1 (12 wallet features adapted from viktorparamonov v11): **pass**, +0.0069 [+0.0012, +0.0129] locally and +0.0068 [+0.0018, +0.0120] on Kaggle's library stack.
  - U2 (U1 + fingerprint and failed-transaction features): AUC +0.0086 but pnl 9.3 below base: fails the guard; may be re-tested on later days only.
  - F (day-start record cut in training): rejected, -0.0060 [-0.0094, -0.0027].
  - Longer windows (45 / 60 / all days on Kaggle, 34-47 days locally): none passes on cold days; old hot-market data stops helping. Window stays 30.
- **v12 = v10 + U1 + 10 CatBoost seeds** (`solution_v12.py` / `.ipynb`, sha256 `d0adfc9130640816...`, 91 features, 229 s locally). Script = notebook on test day 11-14; **sent to the user for upload on 11-15 20:10 UTC; predicted trial 0 takes on 11-14.** Until the user confirms the upload and `/use`, v10 is the ranked version.
- **Plan:** read v12's bot trial; keep v12 in the forward test (`predict_all.py`); settle anything else by 11-25; pin by 11-28. Margin stays 0.2 (on the cold days trades below 0.2 lose 0.11-0.19 each).
- **Forward test (4dj/4dk):** 14 candidates predicted right after each pull (`runs/auto_pred/`). 4 immediate labelled days so far (11-01, 11-05, 11-10, 11-11); too noisy to decide.
- **Working arrangements (11-15):** code writing goes to Sonnet subagents, reviewed here; heavy experiments may run as private Kaggle kernels (`build_kexp.py`); bot uploads remain the user's.
- **Needed from the user:** keep the laptop on and awake around 18:30 IST daily; upload the final notebook when it is sent.

## 1. Competition and scoring

- Kaggle "Memecoins: Pump or Dump?" (`memecoins-pump-or-dump`, competitionId 164112). For each pump.fun token, 60 s after migration, submit `tp` = 0 (skip) or a take-profit level in [3, 100]. Hit (`max_x >= tp`): `tp - 1.3`; miss: `max(final_x - 1.3, -1)`.
- **Official scoring = the Telegram league bot** (@pumpfun_competition_bot). It retrains the notebook daily on the last 30 labelled days (minus the 2 hours before the test day) and scores one new test day.
  - **Final result = sum of the 14 daily scores on 1-14 December 2026**, using the version ranked at the freeze, 30 Nov 2026 23:59 UTC. Everything before is practice and does not count.
- A version counts only for test days that start (00:00 UTC) after its upload. The ranked version is the latest eligible one unless pinned with `/use vN` (`/use latest` follows the newest upload).
- Standings page = one test day's PnL, rewritten once a day after the rotation. `data/ranking_history.csv` (in the Kaggle data, one day behind) has every day's full table. Standings name **dataarthur** (Kaggle user VBS2004); linked, prize-eligible.
- The user uploads notebooks from their phone; Claude sends `solution.ipynb` with SendUserFile and predicts the bot's trial take count before each upload.

## 2. Bot status

- **Ranked: v10** since test day 10-15 (`/use v10`).
- Bot daily record (test day: version, takes, score, place of entrants):
  - 10-03..10-08: 10-03 v2 7 -7.00 (30/34) · 10-04 v6 2 -2.00 (33/42) · 10-05 v6 2 +0.65 (14/47) · 10-06 v7 5 +1.40 (21) · 10-07 v7 6 -6.00 (47/55) · 10-08 v7 5 +1.70 (13/56)
  - 10-09..10-14, v9: 10-09 8 -8.00 (60) · 10-10 4 +6.10 (10/65) · 10-11 2 +2.70 (24/66) · 10-12 2 -2.00 (54) · 10-13 13 -7.49 (50/82) · 10-14 4 -4.00 (69/83)
  - 10-15..10-23, **v10**: 10-15 0 +0.00 (31/89) · 10-16 0 (37/92) · 10-17 1 -1.00 (50/98) · 10-18..10-23 0 takes every day
  - 10-24..10-30: 10-24 0 (23/121) · 10-25 0 (36/128) · 10-26 0 (39/129) · 10-27 0 (36/134) · 10-28 1 +1.70 (13/135) · 10-29 0 (30/138) · 10-30 0 (21/141)
  - 10-31..11-04: 10-31 8 +2.80 (63/143) · 11-01 15 -2.57 (74/147) · 11-02 0 (63/148) · 11-03 5 +5.80 (28/153) · 11-04 1 +1.31 (19/157)
- **v10's take count is driven by CatBoost** (4dk, 10-31: CatBoost alone 27 takes, LightGBM alone 3, ExtraTrees alone 0). A small drop in CatBoost's P (fewer tape rows) cuts takes sharply. v10 sits out cold days (0 takes while the median is negative) and loses ground on hot days.
- `/takes YYYY-MM-DD` in the bot returns the exact scored submission; files land in `~/Downloads/Telegram Desktop/`, copy them to `data/bot_takes/`. Have: 10-09..10-16, 10-31.
- Fresh scoreboard on today's tapes (10-12..10-29, 18 days, 4df): v10 vs v9 +12.54 [-5.64, +29.44]; C6 (margin 0.15) vs v10 +5.10 on 2 differing days. Because of the tape finding, these backtests overstate takes. Treat them as secondary to the forward test.

## 3. Version history (short; details in research.md)

| version | change | evidence |
|---|---|---|
| v1-v6 | features (pool first 60 s, curve, cross-wallet, launch, holdings, buyer track records), LightGBM+ExtraTrees per level 3/4/5/7, per-token miss model, EV rule margin 0.2 | 4a-4ak |
| v7 | - calendar features (`dow`, `hour`); + curve-buyer track records; records from pool+curve buys combined | 4an-4ar |
| v8 | 10 LightGBM seeds, 1000 ExtraTrees trees (run-to-run noise -56%) | 4av-4aw |
| v9 | + CatBoost as third family, equal thirds | AUC +0.0044 [+0.0032, +0.0055] vs v8 (4bi) |
| **v10** | v9 + shrink P_k for k >= 4 by 30% toward the training base rate before choosing the level | 4bq, 4bu, 4cb; fresh 5 days vs v9 +13.93 (4cu) |
| v11 (not uploaded) | v10 + `train_archive.csv`, 45-day window | 4cf/4cg/4ci; not confirmed on cold days (4dw) |
| **v12** (sent 11-15) | v10 + 12 wallet reputation features (U1) + CatBoost 10 seeds, 30-day window | 4dt, 4dz |

Kept runnable: `versions/solution_v6.py` ... `solution_v9.py` (+ `.ipynb`); `solution_v11.py` / `.ipynb`; `solution.py` / `solution.ipynb` = v10 (sha256 `22559d34e86006af...`).

## 4. Current solution (v10) in one paragraph

`solution.py` (the source of truth, in `# %%` cells) → `build_nb.py` → `solution.ipynb`.
- **Features (79):**
  - pool first 60 s (`p_*`), curve (`c_*`), cross-wallet (`x_*`), launch counts, holdings (`h_*`);
  - track records of the first-minute pool buyers (`w_*`) and curve buyers (`cw_*`), combining each wallet's pool and curve buys;
  - the records follow the one-hour rule (test day as of start - 3600), and wallet tapes are used only inside the window.
- **Model, per level k in {3, 4, 5, 7}:** P = equal average of LightGBM (10 seeds, 300 trees, 7 leaves, lr 0.03), ExtraTrees (1000 trees, signed-log inputs) and CatBoost (500 it, depth 6, lr 0.05).
- **v10 shrink:** P_k for k >= 4 → 0.7 P_k + 0.3 base_k, then made non-increasing in k.
- **Decision:** miss model H_k per token (LightGBM Huber + ExtraTrees). EV_k = P_k (k - 1.3) + (1 - P_k) H_k; tp = the argmax level if EV > 0.2.
- **Run:** ~160 s, 3.7 GB, CPU, offline; trains inside the run.

## 5. Open evaluation: forward test on immediate predictions (4dj, 4dk)

- **Candidates (14).**
  - Full runs: v10, v9, v11, v8, v7, v6, v10nw (v10 without `w_*`/`cw_*`).
  - From v10's own run, no refit: margins 0.10/0.15/0.25/0.30 (`v10m010`...) and single families `v10lgb`, `v10et`, `v10cb`.
- **Files:** `runs/auto_pred/<day>_<tag>.csv` (mint, tp, ev).
  - 10-31 was predicted on re-issued tapes, so it doesn't count.
  - 11-01 and 11-05 are immediate; 11-10 is in progress.
- **Rule (4dk):** after ≥5 immediate days with labels (plus `/takes` where available), rank by summed pnl. A candidate replaces v10 only if all three hold:
  1. it beats v10 on more differing days than it loses;
  2. its lead is ≥ about 5 units;
  3. it is not worse than v10 on the fresh scoreboard, where one exists.
- **So far:** 11-01 (one day): v10nw +5.05 (1 take), v10m030 +2.31, v11 +0.77, v10 -2.69, v10cb -2.79, v9 -4.99, v10m010 -8.29. No decision yet.
- `/takes` 11-01: counts match (15/15) but only 12 picks are shared; 11-05 bot 1 vs local 0 (near-tie). Immediate predictions are close to the bot but not identical (4dm).

## 6. Key findings

- Signal by strength: wallet track records (AUC +0.023) > first-minute pool microstructure > CatBoost as third family (+0.0045) > holdings (+0.005) > curve/launch.
- **The model side looks saturated.** All of these failed (4ba-4dg): launch metadata, CatBoost weight/seeds/capacity, LightGBM capacity, seller records, market temperature, routing/fee features, narrative features.
- **Winner's curse in the level choice (4bp):** v9's tp 4/5/7 picks hit about 60% of their predicted rate, while tp 3 picks are honest. v10's shrink targets this.
- **Model noise is large:** column order or the tie order of same-second tokens can move a day by several points. Version gaps under about 10 points over 14 days are noise unless the signal metric agrees.
- **Tape re-issues (4cc, 4di, 4dl):** Kaggle re-fetches tapes up to about a week old with more rows. The absolute pnl of a backtest depends on the pull date (v10 on the same 22 days gave +93.2, +41.5 and +41.72 on different dates). Compare arms only inside one run.
- Labels exist only inside each `train.csv` window; `pull_day.sh` archives every refresh to `data_archive/`.

## 7. Rejected (do not retry without a new reason)

- **Calibration and weighting:** joint monotone model + Platt; recency weighting; pessimistic bootstrap / per-level isotonic; adaptive per-level shrink (4ca).
- **Features:** creator history; richer wallet stats; calendar features; market temperature; launch metadata (4bv); seller track records (4bz); new tape columns (4cm, near miss); archive tapes outside the window.
- **Decision layer:** direct payoff regression; margins 0/0.1/0.15/0.25/0.3 (backtests; now being re-checked forward); level 10, also under the shrink (4ct); tp 3 only and margin 0.4 for k >= 4 (4br); disagreement penalty and P3 gate (4cj).
- **Model capacity and ensembles:** LightGBM capacity 15/600 (fresh-day re-test 4bp); CatBoost blends K1-K3 (4bx); H2O AutoML as a fourth family (4co); stacking / bagged ridge / mean of 7 members (4cq).
- **New information sources:**
  - A+B+C routing/urgency/fee spend: near miss in 4db, rejected in the fresh-day re-test (4dd), as was N from 4ck;
  - D narrative outcome (4dg, AUC -0.0018 [-0.0028, -0.0008]).
- **Public notebooks:** wallet-sniper (4cx) and wallet-transformer (4cy).

## 8. Data and environment

- Root `/home/vbs2004/Downloads/pumpordump`. Env `.venv` (uv, Python 3.12; pandas 3.0.6, numpy 2.5.3, lightgbm 4.7.0, scikit-learn 1.9.1, catboost 1.2.10). `.venv_pd2` deleted (10-26).
- **`data/`:** tapes from 10-05 on (09-26..10-04 deleted 11-21 with the user's leave; free space 6.5 GB after cleanup). 08-31..09-25 were deleted by the user on 11-11; v11's 45-day window needs only 09-27+. Also `train_archive.csv` (08-21..09-14).
- **`data_archive/`:** one `train_window_*.csv` per refresh pulled.
- **Disk:** about 4.7 GB free on 11-11. Each day adds about 0.2 GB. `daily_auto.sh` skips the pull below 2 GB. Ask the user before deleting anything (the auto-mode classifier blocks `rm`; the user runs it with `!`).
- **Daily timer:** `systemctl --user list-timers pumpordump-daily.timer`.
  - Fires 13:00 UTC = 18:30 IST; `Persistent=true` catches up at the next login. Linger is off, so it needs a logged-in, awake laptop.
  - `daily_auto.sh`: wait for train.csv dated today (20 checks, 30 min apart) → disk check → `pull_day.sh` → `fetch_standings.py` → `predict_all.py`.
  - Since 11-15 it pulls when Kaggle's train.csv creation time differs from `runs/last_pull_ts` (no dependence on the local clock, which is hours off right after wake-up); disk floor 1 GB.
  - Log: `runs/auto_<UTC date>.log`.
- Kaggle CLI token in `~/.kaggle/`; Kaggle storage returns 429 in bursts (`pull_day.sh` retries).
- Repo: private github.com/VBS2004/pumpordump, branch `main`; never commit data, caches, `runs/`, submissions or public notebooks (`.gitignore`).
- Kaggle skill: `~/.claude/skills/tabular-timeseries-kaggle/` (`references/lessons.md`): append general lessons.

## 9. Next steps

0. **4ee:** after each refresh run U30 and vp kernels for the newly labelled day (11-18 first), add them to `runs/kexp/b_out/`, run `score_b.py`. Final verdict by 11-25. If B passes, do the v13 deadline restructure, time it on Kaggle, and send it to the user. Otherwise v12 stays.

1. **Daily, from the timer.** Check `runs/auto_<date>.log`, then run `score_auto_pred.py`. Log the bot rows from `ranking_history.csv` in `research.md`.
2. **Copy `/takes` files** from `~/Downloads/Telegram Desktop/` to `data/bot_takes/`. Compare them with `runs/auto_pred/<day>_v10.csv` (`score_auto_pred.py` shows shared / same_tp).
3. **Around 11-20** (≥5 immediate labelled days), apply the 4dk rule.
   - If a candidate wins, build its notebook (ROUTINE §5), predict its trial take count, and send it with SendUserFile. The user uploads it and pins it with `/use`.
   - Otherwise v10 stays. Either way it must be settled before 30 Nov 23:59 UTC.
4. **New feature ideas** need a new information source and must be pre-registered. Evaluate them with immediate predictions or on days not used for the idea. Their backtests must not be compared across pull dates.
