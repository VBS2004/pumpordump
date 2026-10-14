# Current state (handoff)

Last updated: 2026-10-05 UTC (v7 uploaded; waiting for `/use latest`). Read this first after a context reset, then `research.md` for details (sections 4 to 4ak are the full experiment history, in order).

## 1. Where we are

- Competition: Kaggle "Memecoins: Pump or Dump?" (`memecoins-pump-or-dump`). For each pump.fun token, 60 s after migration, submit `tp` = 0 (skip) or a take-profit level in [3, 100]. Score = simulated PnL. Cost 0.3 per trade. Hit: `tp - 1.3`; miss: `max(final_x - 1.3, -1)`.
- **Official scoring = the Telegram league bot** (@pumpfun_competition_bot). It retrains the notebook daily on 30 labelled days and scores one new day. Final result = sum of the 14 daily scores on 1 to 14 December 2026 using the last version uploaded before **30 Nov 2026 23:59 UTC**. Everything before is practice.
- Account linked: standings name **dataarthur** (Kaggle user VBS2004). Prize eligibility done (linked + notebook sent).
- **Plan (user, 10-06): v8 uploaded 10-06; compare v7 vs v8 for 2 more days (local scoring of both on 10-05 and 10-06 labels, plus the bot), then switch the ranking to v8.** v6 and v7 kept in `versions/`.
- **Bot now (10-14): v9 ranked; v10 built for upload (practice; final choice before the 30 Nov freeze from `confirm_fresh.py`).** v9 first ranked day 10-09; v7 ranked 10-06..10-08.
- Earlier: **Ranked version on the bot: v6, PINNED with `/use v6`** (10-04). After uploading any v7, send `/use latest` or `/use v7`, or v6 stays ranked. v6 uploaded 2026-10-03 13:15:13 UTC, ranked from test day **10-04** (first posted around 10-05 10:40 UTC). A version counts only for test days that start after its upload, so test day 10-02 has no dataarthur row and test day 10-03 was scored with **v2**: -7.00, 7 takes (= predicted). **10-04 (v6's first ranked day): -2.00, 2 takes (= predicted). 10-05 (v6): +0.65, 2 takes (= predicted). 10-06 (v7): +1.40, 5 takes (= predicted). 10-08 (v7): +1.70, 5 takes.** Bot and local can differ on near-tie decisions (buy threshold or tp choice) for any version: numeric noise, not logic (4bk). The bot's status line "Trial score on that test day: +1.5374" is always v6's stored upload trial, not a daily score. Bot docs: `research.md` 4al.
- Standings: Kaggle competition page, Standings section (one test day's PnL, rewritten once a day after the rotation, ~10:40 UTC). Readable without a browser via Kaggle's page API (`competitions.PageService/ListPages`, competitionId 164112).
- The user uploads notebooks from their phone; I send `solution.ipynb` with SendUserFile. Before each upload I predict the bot's exact take count for the current test day; so far v5 (10) and v6 (8) matched exactly.

## 2. Version history

| version | change | 14-day backtest | bot trial (test day) |
|---|---|---|---|
| v1 | 64 features (first-minute pool, curve, cross-wallet, launch), one LightGBM per level 3/4/5/7/10, best-EV level if EV > 0.2 | +47.7 (old window, folds 09-17..09-30) | 10-01: -7.48, 8 takes (Kaggle LB same) |
| v2 | levels 3/4/5/7 (level 10 dropped: winner's curse) | +55.2 (old window) | 10-01: -4.00, 4 takes |
| v3 | + 9 holdings features (who holds supply at the snapshot) | +70.9 (old window) | 10-01: -9.00, 9 takes |
| v4 | + 5 wallet features (buyer track records, one-hour rule; sniper counts) | +62.0 (folds 09-18..10-01) | 10-02: -0.06, 16 takes (local 15: mismatch) |
| v4.1 | wallet features read only tapes inside the training window (fixes the mismatch) | +53.6 | not uploaded |
| v5 | per level P = 0.5 LightGBM (3 seeds) + 0.5 ExtraTrees (signed-log inputs) | +63.2, 374 trades, gap 0.186 | 10-02: -4.10, 10 takes (= predicted) |
| v6 | + per-token miss model (`fit_miss`: Huber LightGBM + ExtraTrees regressor) replaces constant H | +73.8, 309 trades, 7/14 days, gap 0.137 | 10-02: +1.54, 8 takes (= predicted) |
| v7 | v6 - calendar features (`dow`, `hour`) + curve-buyer wallet features (`cw_rep_mean`, `cw_smart_share`, `cw_cold_share`), wallet records from pool + curve buys combined | **+91.1, 387 trades, 7/14, gap 0.138** (folds 09-20..10-03; v6 on same folds +67.9, gap 0.202) | **10-04 trial: +2.70, 2 takes (= predicted)**. Extended 24-day walk-forward (09-10..10-03): v7 +76.7 vs v6 +66.5; difference within noise (4au) |
| v8 | v7 with LightGBM 10 seeds (was 3) and ExtraTrees 1000 trees (was 300) | same pnl as v7 (+52.5 vs +52.9, bot-like folds 09-20..10-03), run-to-run day noise -56%, pick agreement 0.957 vs 0.893 (4aw) | **uploaded 10-06; trial 10-04: +2.70, 2 takes (= predicted)** |
| v9 | v8 + CatBoost as a third family in `fit_level` (equal thirds) | v7-size test: AUC +0.0045 [+0.0033, +0.0055], pnl +73.4 vs +54.6 (4be) | built 10-07; **confirmed vs v8 as a whole (4bi): AUC +0.0044 [+0.0032, +0.0055], pnl +71.1 vs +50.4**; bot trial 10-06: +7.20 with 16 takes vs 14 local; **explained by labels (4bk): same model, 2 near-threshold tokens. Ready for `/use v9`** |
| **v10** | v9 + shrink P_k (k >= 4) 30% toward the training base rate before choosing the level | 22 days: +85.0 vs +76.7; fresh 10-04..10-11: +2.9 vs -13.4; weight plateau 0.7-0.9 (4bq, 4bu) | built 10-14 for practice (4cb); trial prediction 2 takes on 10-12; fresh confirmation continues |

v6 per day (09-18..10-01): -0.07, +4.70, +10.40, -2.80, +5.30, +26.22, +25.32, +8.91, -0.36, +24.67, -15.41, -4.60, -5.50, -3.00. Profit is lumpy (3 days = +76); the last 4 window days were negative (-28.5). These 14 days were used to choose versions, so they are optimistic; the bot's daily standings are the honest test.

## 3. Current solution (v7 uploaded 10-05; ranked from test day 10-06 once `/use latest` is sent) in one paragraph

`solution.py` (source of truth, `# %%` cells) → `build_nb.py` → `solution.ipynb`. 79 features: pool first 60 s (`p_*`), curve (`c_*`), cross-wallet (`x_*`), launch counts, holdings (`h_*`), wallet records of first-minute pool buyers (`w_*`: `w_snipe_share`, `w_repeat_share`, `w_rep_mean`, `w_smart_share`, `w_cold_share`) and of bonding-curve buyers (`cw_rep_mean`, `cw_smart_share`, `cw_cold_share`); track records come from each wallet's pool and curve buys combined (integer wallet ids). No calendar features (dropped in v7). Per level k in {3, 4, 5, 7}: P(max_x >= k) = average of LightGBM (300 trees, lr 0.03, 7 leaves, min_child 150 (80 for k = 7), colsample 0.6, subsample 0.8, lambda 5, **10 seeds** since v8) and ExtraTrees (**1000 trees** since v8, min_samples_leaf 80, max_features 0.5, signed-log inputs, NaN = -50); probabilities forced non-increasing in k. H_k per token from `fit_miss`. EV_k = P_k (k - 1.3) + (1 - P_k) H_k; tp = best level if max EV > 0.2, else 0. Wallet tapes (pool and curve): only days from the first training day to the test day. Runs in ~160 s, 3.7 GB peak (v9, with CatBoost), CPU only, no internet, trains inside the run.

## 4. What was tested and rejected (do not retry without a new reason)

- Joint monotone model over levels + one global Platt calibration (made high levels worse).
- Recency weighting (half-life 7 d) and recency ensembles (more noise, worse overconfidence).
- Pessimistic day-bootstrap estimate (honest probabilities, profit gone) and per-level isotonic calibration (no gain).
- Creator history features (no AUC gain).
- Richer wallet stats (max/top-3 records, elite count, 5x record): AUC interval included 0.
- Direct payoff regression per level (worse decisions).
- Margins 0, 0.1, 0.15, 0.25, 0.3 (none beat 0.2 reliably).
- LightGBM capacity 15 leaves/600 trees: rejected on fresh days 10-04..10-11 (4bp: AUC +0.0001, pnl -24.7 vs -13.4).
- Seller track records (4bz), launch metadata (4bv), CatBoost blends (4bx).
- Label-free market temperature (`m_n1h`, `m_n6h`, medians of recent tokens' first-minute return/volume/peak): AUC -0.0007, pnl -11 (4ba).
- Calendar features `dow`/`hour` (dropped in v7: no ranking value, more overconfidence).
- Level 10 (winner's curse). Older archive tapes for wallet history (causes local/bot mismatch).
- Parked, not tested: market temperature (lost its motivation: overconfidence is selection, not drift), wallet records on curve buys, lighter/faster model.

## 5. Key findings to remember

- Signal sources by strength: wallet track records (AUC +0.023, placebo +0.0005) > first-minute pool microstructure > holdings (+0.005) > curve/launch.
- Overconfidence on chosen trades is a **selection effect** (honest for the top 20%, 20-25% optimistic for the top 1-2%), not drift. Ensembling two model types halved it; calibration fixes did not.
- The curve always sells exactly 793.1M of 1B tokens; creators often buy the whole curve in the launch bundle.
- Labels exist only for the 30-day `train.csv` window; older tapes have no labels and labels cannot be rebuilt (pool tape stops at 60 s). The only way to grow evidence: archive each refresh's `train.csv`.

## 6. Data and environment

- Project root: `/home/vbs2004/Downloads/pumpordump`. Env: `.venv` (uv, Python 3.12; pandas 3.0.6, numpy 2.5.3, lightgbm 4.7.0, scikit-learn 1.9.1). `.venv_pd2` = alternative stack (pandas 2.2.3, numpy 1.26.4, lightgbm 4.5.0) for compatibility checks.
- `data/`: tapes 2026-08-31..10-03 (unlabelled 08-21..08-30 tapes deleted 10-04 by user decision to free disk; re-downloadable from Kaggle; 08-31 onwards kept because those days have archived labels and the backtest uses them), current train window 09-04..10-03 (17,019 tokens; newest day labelled only to 22:00 UTC: documented 2-hour embargo before the test day), test 10-04 (798 tokens). `data_archive/`: 5 archived train windows (labels 08-31..10-03). `data_old/`: first window's CSVs. Disk: **1.1 GB free on 10-13 (one more pull fits; then delete tapes before the window start, user decision pending)**; was 3.0 GB on 10-05 (5.9 GB on 10-04; the drop came from other projects in ~/Downloads and ~/.cache/huggingface, not this one; `~/.cache/uv` is 24 GB). Each day adds ~370 MB.
- **Daily refresh** around 08:35 UTC (14:00 local, IST). Run `./pull_day.sh` (retries Kaggle 429s with backoff), then `.venv/bin/python confirm_fresh.py` (fresh-day scoreboard v9 vs registered candidates), then `.venv/bin/python daily_compare.py` (scores saved picks of all versions, predicts the test day with v6/v7/v8/v9), and after the rotation `.venv/bin/python fetch_standings.py` (saves the day's full table to `standings/`): downloads CSVs + new tapes inside the window, checks sample vs test, archives `train.csv`.
- Caches in `cache/` rebuild themselves when stale (coverage guards in `feats.py`, `feats_hold.py`, `feats_wallet.py`, `scratch2.py`). Out-of-fold files store `mint`.
- Experiment scripts: `scratch1.py` (buy-everything table) … `scratch16.py` (ideas C/D); `scratch11_postmortem.py`. Old solution versions: git history, plus local copies in `runs/solution_vN.py` (runs/ is not committed).
- Kaggle CLI auth: `~/.kaggle/access_token`. Kaggle allows 5 submissions/day; only used for checks and `/link`.
- Repo: private **github.com/VBS2004/pumpordump**, branch `main`. Never commit data, caches, runs/, subs, public notebooks.
- Public notebooks for reference: `public_nbs/` (not committed). Top: Avik Das (wallet reputation, two-stage cascade, top-1%/day rule which we do not copy).
- Skill: `~/.claude/skills/tabular-timeseries-kaggle/` (`SKILL.md` + `references/lessons.md`). Keep appending lessons.

## 7. Working agreements with the user

- Pair programming: I do plumbing; the user makes core decisions (strategy, which idea next, adopt or not). Recommend, then ask.
- One submission at a time; read and log the result before the next.
- Every experiment is pre-registered in `research.md` (test + adoption rule) before running; results logged including rejections; signal metric + PnL guard, paired day-bootstrap 90% intervals. Choose signal metrics that measure what the decision uses.
- Commit and push after each experiment and each version.
- Be honest about mistakes; mark corrected claims instead of deleting them.

## 7a. Night of 10-13 (autonomous, user asleep)

Tested and not adopted: launch metadata from the creation file (4bv), CatBoost weight/seeds/capacity (4bx), first-minute seller track records (4bz). Exploration: shrink weight plateau 0.7-0.9 (4bu). Registered: fresh-day confirmation of C1 = shrink k >= 4 on test days 10-12+ (4bs); `confirm_fresh.py` computes and scores it daily. Disk 6.3 GB.

## 7b. Key open problem (4bp)

On fresh days v9's chosen trades at tp 4/5/7 hit far less than predicted (19%/19%/10% vs 32%/27%/18%); tp 3 picks are honest (44% vs 44%). Winner's curse in the level choice. Next experiment should target the decision layer.

## 8. Next steps (agreed direction, awaiting the user's choice)

1. Let v6 run; the user pastes the bot's daily standings; log them in the bot daily log table in `research.md` 4al (bot days are the honest out-of-sample evidence). 10-02 trial reproduced locally (+1.5374). Test day 10-03 is scored with v2 (prediction 7 takes); v6's first ranked day is 10-04.
2. Run `./pull_day.sh` + `daily_compare.py` daily. After about a week of new labels (test days 10-04 onward), re-test near-misses on those unused days: **LightGBM capacity 15 leaves / 600 trees / min_child 80-40 (4bc: AUC +0.0017 [-0.0008, +0.0044], pnl +80.1 vs +54.6)**, margin 0.25.
3. Optional experiments if the user wants: market temperature (parked), wallet record on curve buys, lighter model for runtime headroom.
