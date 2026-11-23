# Research notes: Pump or Dump (pump.fun migrations)

Competition: https://www.kaggle.com/competitions/memecoins-pump-or-dump
Score: total simulated PnL. Skip everything = exactly 0, and that is the bar to beat.

## 1. Setup and data

- Env: `.venv/` (Python 3.12, kaggle, pandas, pyarrow, lightgbm, scikit-learn, nbconvert).
- Data in `data/`, extracted from the Kaggle zip. Only the 31 days that `train.csv` and `test.csv` use are kept.
  - Kept: 2026-08-31 to 2026-09-30, plus the CSVs.
  - Not extracted: 2026-08-21 to 2026-08-30. We would have to re-download them if we ever want longer wallet history.
- `train.csv`: 16,291 tokens, 2026-08-31 to 2026-09-29, 30 days. Columns: `mint, mt, max_x, final_x`.
- `test.csv`: 767 tokens, 2026-09-30. Columns: `mint, mt`.
- Starter notebooks are in `starters/`. Starter 1 buys at `tp = 5` when a LightGBM score clears a threshold set from training.
- Disk is tight. `/home` is about 95% full. Keep intermediate files small.

## 2. Glossary

- **PnL** is profit and loss for one trade, in units of the stake. A trade that returns 3x the stake is +2 before costs.
- **tp** (take-profit) is the multiple at which we sell. It is the number we submit per token.
  - `0` means skip.
  - Otherwise it is a level in [3, 100].
- **max_x** is the sustained maximum price multiple within the hour after the snapshot. The top ~1% of trades are trimmed out.
- **final_x** is the price at the end of the hour divided by entry.
- **EV** (expected value) is the average PnL if we made the same decision many times:
  `EV(tp) = P(hit) * (tp - 1.3) + (1 - P(hit)) * E[held outcome]`
  We only want to buy when EV > 0.
- **Lift** is how many times more likely than random a selected group must be to hit. For example, at `tp = 5` the base hit rate is 5.9% and break-even needs 17.7%, so the lift needed is 17.7 / 5.9 = 3.0x.
- **Migration** is the moment a pump.fun token graduates from the bonding curve to a real trading pool.
  - Stage 1, the bonding curve: the token can only be bought through a fixed price formula. The more people buy, the higher the price climbs. There are no other sellers, and most tokens die here.
  - Stage 2, migration: once about 85 SOL has been bought, the curve is exhausted. The SOL collected is used to open a pool on PumpSwap, where price is set by supply and demand.
  - In `pfamm_migrations.csv` this shows as `sol_amount` of about 84.99 SOL (raw value 84,990,359,056 lamports; 1 SOL = 10^9 lamports).
  - `mt` is the Unix timestamp of that event. The first minutes after it are where nearly everything happens.
- **Snapshot** is `mt + 60 s`. We see everything up to that second and nothing after. Our entry price is the last trade at or before it, and the 60-minute scoring window starts there.
- **mint** is the token's ID: its Solana address, a long string usually ending in `pump`. It is the join key across every file. Each mint appears once in train, test and creation. We never feed it to a model, because it would be memorised.
- **Threshold** (`thr`) turns the model's score `p` into a buy decision. In the starter it is the score at the top 1% of the last 5 training days, scored by a model that had not seen those days. A token with `p >= thr` gets `tp = 5`, otherwise 0. It is fixed before the test day is looked at, so each token is judged on its own. A lower threshold buys more tokens at a lower hit rate, and a higher one buys fewer at a higher hit rate.

## 3. Payoff rule

```
tp = 0                         -> pnl = 0
hit (max_x >= tp)              -> pnl = tp - 1 - 0.3
miss                           -> pnl = max(final_x - 1 - 0.3, -1)
```

- The cost is 0.3 per position taken.
- The floor is -1.

## 4. First findings (`scratch1.py`)

- Mean held outcome, if `tp` never fires, is **-0.553** per token.
- Buying everything loses at every level, about -0.48 to -0.57 per token.

| tp | P(hit) | win per hit | mean pnl per token | total pnl (30d) | break-even P | lift needed |
|---|---|---|---|---|---|---|
| 3 | 14.36% | 1.70 | -0.477 | -7,769 | 33.1% | 2.3x |
| 4 | 8.71% | 2.70 | -0.508 | -8,279 | 23.2% | 2.7x |
| 5 | 5.93% | 3.70 | -0.527 | -8,589 | 17.7% | 3.0x |
| 7 | 3.38% | 5.70 | -0.541 | -8,810 | 11.7% | 3.5x |
| 10 | 1.85% | 8.70 | -0.551 | -8,982 | 7.7% | 4.2x |
| 20 | 0.60% | 18.70 | -0.566 | -9,215 | 3.5% | 5.9x |
| 50 | 0.10% | 48.70 | -0.569 | -9,276 | 1.25% | 13x |

Other label facts:
- The median `final_x` is 0.01, so the typical token ends the hour about 99% down.
- 99th percentile of `max_x` is 14.8.

## 4b. Baseline: starter 1 run locally

Run as a script from `runs/` (`runs/starter1.py`, about 10 s). It uses six count features, a LightGBM for `max_x >= 5`, buys the top ~1% by score at `tp = 5`, and takes the threshold from the last 5 training days.

| day | tokens | taken | hits | pnl |
|---|---|---|---|---|
| 09-23 | 669 | 6 | 2 | +3.40 |
| 09-24 | 633 | 5 | 2 | +4.44 |
| 09-25 | 621 | 9 | 0 | -8.11 |
| 09-26 | 730 | 2 | 0 | +0.66 |
| 09-27 | 604 | 1 | 0 | -1.00 |
| 09-28 | 680 | 2 | 1 | +2.70 |
| 09-29 | 541 | 3 | 0 | -3.00 |

- Total **-0.91** over 7 days, 28 trades, 5 hits (17.9%), 4 positive days.
- On the test day (09-30) it bought 0 tokens, so its submission scores exactly 0.
- Takeaway: the sign of the week flips on one or two tokens. 28 trades is too few to tell skill from luck. Compare changes by day and across seeds, not by the total alone.

## 4c. Tape schemas (for feature work)

- Pool tape `day_*_pumpswap_all_swaps.parquet`: `ts_rel` (seconds relative to migration), `new_price` (from reserves), `sol` and `tok` (normalised amounts), `signing_wallet`, `fee_payer`, `slot`, `direction` (B/S relative to `base_token`), `pool_*_reserves_before/after`, `mint`.
- Curve tape `day_*_pumpfun_all_swaps.parquet`: `wallet`, `signing_wallet`, `fee_payer`, `direction` (buy/sell), `failed`, `sol`, `tok`, `new_price`, `ts`, `ts_rel`, `slot`, `min_amount_out`, `max_amount_in`, `mint`.
- Creation `pumpfun_token_creation.csv`: `creator`, `created_ts`, `bundle_size`, `bundled_buys`, `bundled_buys_count`, `dev_balance`.
- Migrations `pfamm_migrations.csv`: `mt`, `user`, `mint`, `sol_amount`, `pool`.

## 4d. What is in each file (real rows)

| file | rows | one row is | columns that matter |
|---|---|---|---|
| `train.csv` | 16,291 | a token that migrated (08-31 to 09-29), with its answer | `mint`, `mt`, `max_x`, `final_x` |
| `test.csv` | 767 | a token that migrated on 09-30, no answer | `mint`, `mt` |
| `pumpfun_token_creation.csv` | 23,717 | how the coin was born | `created_ts`, `creator`, `bundle_size`, `bundled_buys`, `bundled_buys_count`, `dev_balance` |
| `pfamm_migrations.csv` | 47,771 (47,769 unique mints) | the migration event | `mt`, `mint`, `user`, `sol_amount` (the starter does not use it) |
| `day_*_pumpfun_all_swaps.parquet` | one file per day | a curve trade or a reverted attempt | see 4c |
| `day_*_pumpswap_all_swaps.parquet` | one file per day | a pool trade in the first 60 s | see 4c |

- `creator` is the deployer's wallet. `dev_balance` is how much of the supply the creator held. `bundled_buys` is what the creator bought inside the launch bundle, before anyone else could react.
- Examples from train: the first row has `max_x = 1.19` and `final_x = 1.20`, so it barely moved. The second has `max_x = 1.20` and `final_x = 0.000003`, a total collapse.
- Every train mint is in the creation table. Creation has exactly one row per mint.
- Migrations has about 48k mints, but train has only 16k. Per the competition page, hollow pools, non-SOL pairs and flagged launches were removed.
- Mint suffixes in train: `pump` 13,536, `paid` 31, `fomo` 10.

## 4e. Patterns found in the tapes

Checked on the 2026-09-10 file (333 tokens migrated that day) and on the first train token.

- **The day file is keyed by migration day, not trade day.** Curve timestamps in the 09-10 file go back to 2026-08-25. None of the 333 tokens appear in the 09-09 file. So a token's whole curve history sits in its migration-day file, and the starter's per-day read does not cut anything off.
- **Most curves fill fast.** Age from creation to migration (`mt - created_ts`) on 09-10:

| quantile | age |
|---|---|
| 10% | 0.0 h |
| 25% | 0.0 h |
| 50% | 0.0 h (rounds to zero, so under 3 min) |
| 75% | 0.18 h (about 11 min) |
| 90% | 1.09 h |
| max | 375.9 h |

  Only 2.7% were created more than 24 hours before migrating.
- **Curve trade counts are very skewed.** Executed curve trades per token on 09-10: 25th percentile 6, median 40, 75th percentile 1,225, max 4,683, mean 659.
- **Instant fills exist.** The first train token (08-31) has a single curve row: one buy of 85 SOL at `ts_rel = 0`. The competition notes list an instant curve fill as a strong negative signal, so `age_s`, `n_curve` and similar features should capture it.
- **Implication for features.** With a median age near zero and a very wide trade-count range, raw counts will be dominated by the few long, busy curves. Ratios and shares (buy share, top-wallet share, fraction bought in the last 10 minutes) and log-scaled counts are likely better inputs than raw counts.

Not yet checked: whether curve activity before migration has any link to `max_x`. That is a first question for the model.

## 4f. Test: "buy when expected profit is positive" at tp = 3 (`scratch2.py`)

Setup: starter's six features, LightGBM for `max_x >= 3` (3 seeds averaged), expanding walk-forward over the last 14 days, each fold trained on tokens with `mt <= day start - 7200`. `H` (average held outcome of misses) is estimated on the training part only. Buy when `EV = P*1.7 + (1-P)*H > 0`. Cached features are in `cache/feat_v0.parquet`, out-of-fold predictions in `cache/oof_v0.parquet`.

- `H` is about -0.79 to -0.84 per fold, so the break-even `P` is 0.317 to 0.331.
- Base hit rate (reach 3x) in these 14 days is 16.9%, higher than the 14.4% over all of train.

Reliability of predicted P, all folds pooled:

| predicted P | tokens | mean P | realized hit | pnl per token |
|---|---|---|---|---|
| 0 to 0.05 | 2,203 | 0.018 | 8.6% | -0.618 |
| 0.05 to 0.10 | 1,618 | 0.078 | 17.7% | -0.428 |
| 0.10 to 0.15 | 1,984 | 0.124 | 17.4% | -0.429 |
| 0.15 to 0.20 | 1,304 | 0.173 | 18.9% | -0.431 |
| 0.20 to 0.25 | 800 | 0.223 | 22.0% | -0.357 |
| 0.25 to 0.30 | 542 | 0.272 | 23.6% | -0.312 |
| 0.30 to 0.40 | 478 | 0.341 | 25.1% | -0.272 |
| 0.40 to 0.50 | 127 | 0.439 | 28.3% | -0.186 |
| 0.50 to 1.00 | 29 | 0.572 | 31.0% | -0.162 |

- **Overconfident at the top, underconfident at the bottom.** Predicted P runs from 0.02 to 0.57 but realized hit rates only run from 8.6% to 31%.
- **No bin clears break-even.** The best bin hits 31%, under the 32% to 33% needed.

EV > 0 rule result:
- 457 trades (about 33 per day), 27.1% hit rate, total PnL **-99.84**, 4 positive days out of 14.
- Mean predicted P on the bought tokens was 0.394, realized 0.271.
- The loss is not luck: -0.22 per trade, about 3.5 standard errors below zero.

Sweep of cut-offs: every cut-off loses. The least bad were 0.45 (64 trades, -7.7) and 0.50 (29 trades, -4.7), both with too few trades to mean anything.

Reading:
1. The rule is sound in theory but needs honest probabilities. Here the probabilities are inflated, so it buys far too much.
2. Even with perfect calibration, the best realized hit rate is about 31% against 33% needed, a lift of only about 1.8x against 2.0x needed. With six count features there is no edge to find at `tp = 3`.
3. Calibration fixes the amount we buy (it would buy close to nothing, and PnL near 0). Only better features can create a profit.

## 4g. Tests at tp = 5 and first feature set (`feats.py`, `scratch3.py`)

**tp = 5 with the six counts (`scratch2.py 5`):** 432 trades, 15.3% hit rate vs 17.6% break-even, PnL **-71.13**, 4 of 14 days positive. Same overconfidence as tp = 3 (predicted 0.35, realized 0.14 in the top bin). Neither level has an edge from the six counts.

**Pool tape facts used by the features**
- `ts_rel` runs 0 to 60 s. The median token has about 250 pool trades in its first minute.
- `B`/`S` is relative to `base_token`. On 09-10, `base_token` was never WSOL, so `B` was a token buy. The code still normalises it.
- Price rises after `B` and falls after `S`.

**Feature set v1 (`feats.py`, cached in `cache/feat_v1.parquet`, 55 columns, 20 s to build all days)**
- `p_*` (pool, first minute): buy share (whole minute and per 0-15, 15-30, 30-60 s window), momentum (late volume rate vs early), net flow, largest buy and sell, wallet count, top-wallet share, HHI, round-trip share, creator selling, price path (return vs pool open, peak, drawdown, low, per-window returns), pool SOL depth and its growth, same-slot volume share, fee payer differs from signer.
- `c_*` (curve): sell share, largest buy share, duration, last-10-min and last-60-s volume share, wallets, top-wallet and HHI, round-trip share, slot clustering, failed-attempt share.
- `x_*` (cross): share of pool buying and selling done by wallets that were curve buyers or curve sellers.
- Launch: `bundle_size`, `bundled_buys_count`, hour of day, day of week.

**Single-feature AUC (all 30 days, descriptive).** Values below 0.5 mean a higher value gives fewer hits. At both levels the strongest are exclusions:
- Price already up from the pool open (`p_ret_open`, `p_r1`, `p_peak`): AUC 0.41 at 3x, 0.38 at 5x.
- Pool already deep (`p_depth`, `p_depth_growth`): same ordering as the price rise, since in a constant-product pool they move together.
- Concentrated trading (`p_hhi`, `p_top_share`), one big early buy (`p_max_buy`), heavy first-5-seconds volume, large `bundled_buys`.
- At 5x, buy share and net flow also rank among the top (0.39).

**Walk-forward, 14 folds, LightGBM (250 trees, lr 0.03, 3 seeds), EV rule = buy when p > break-even**

| tp | feature set | n | AUC | top 2% hit (lift) | EV-rule trades | EV hit (needs) | EV PnL |
|---|---|---|---|---|---|---|---|
| 3 | six counts | 6 | 0.609 | 30.8% (1.8x) | 227 | 30.4% (32.6%) | -25.9 |
| 3 | + pool | 44 | 0.672 | 41.2% (2.4x) | 617 | 34.2% | -5.0 |
| 3 | + curve | 19 | 0.622 | 30.2% (1.8x) | 254 | 33.1% | -14.3 |
| 3 | + cross | 9 | 0.609 | 29.7% (1.8x) | 218 | 29.8% | -27.5 |
| 3 | + launch/time | 10 | 0.608 | 26.9% (1.6x) | 179 | 26.8% | -38.9 |
| 3 | all | 64 | 0.677 | 36.8% (2.2x) | 590 | 34.7% | **+6.9** |
| 5 | six counts | 6 | 0.626 | 18.7% (2.6x) | 294 | 15.6% (17.6%) | -46.6 |
| 5 | + pool | 44 | 0.676 | 22.0% (3.0x) | 395 | 18.7% | **+6.3** |
| 5 | + curve | 19 | 0.638 | 19.2% (2.7x) | 314 | 17.8% | -15.5 |
| 5 | + cross | 9 | 0.636 | 17.6% (2.4x) | 266 | 18.0% | -9.5 |
| 5 | + launch/time | 10 | 0.624 | 18.1% (2.5x) | 222 | 18.5% | -8.0 |
| 5 | all | 64 | 0.682 | 21.4% (3.0x) | 327 | 19.3% | **+6.1** |

Reading:
- **The first-minute pool features carry almost all the signal.** AUC goes from about 0.61 to 0.68 and the top 2% reaches 2.4x to 3.0x lift, above the 2.0x (tp 3) and 3.0x (tp 5) needed.
- Curve, cross-wallet and launch features add little on their own, and some hurt when added alone (more noise than signal at this sample size).
- Profit is still thin: +6 to +7 over 14 days on 330 to 590 trades. That is about +0.01 to +0.02 per trade, well inside the noise.

## 4h. Model settings, importance, creator history, strategy B (`scratch4.py` to `scratch6.py`)

**Model settings (tp = 3, all features).** AUC stays between 0.659 and 0.683 across 5 LightGBM settings (4 to 31 leaves, extra-trees). That spread is within noise (SE of AUC about 0.008 on 9,085 tokens, about 1,500 positives). Smaller models buy less often and look slightly better under the EV rule, consistent with the earlier overconfidence. Working setting going forward: 300 trees, lr 0.03, 7 leaves, min_child_samples 150 (80 for tp >= 7), colsample 0.6, subsample 0.8, lambda 5, 3 seeds averaged.

**Feature importance (share of gain, tp = 3).** Top: `c_slot_share` 9.7% (share of curve volume in slots with several trades, a bundle/bot marker), `n_curve` 4.2%, `p_mom` 4.0%, `p_ret` 3.6%, `dev_balance` 3.4%, `x_sell_from_curve_buyers` 3.3%, `c_max_buy_frac` 3.0%. Weakest: `p_creator_sell_frac`, `p_last_t`, `p_first_t`, `c_last10_frac`, `c_dur`.

**Creator history (`scratch5.py`).** 17% of tokens have an earlier token by the same creator, and one creator launched 146. Built under the one-hour rule (training rows: earlier resolved training tokens only; validation rows: training tokens only):

| tp | set | AUC | top 2% lift | EV pnl |
|---|---|---|---|---|
| 3 | all | 0.669 | 2.24 | +8.2 |
| 3 | + creator history | 0.667 | 2.08 | +5.9 |
| 3 | + launch counts only | 0.668 | 2.34 | +9.6 |
| 5 | all | 0.677 | 3.11 | +24.0 |
| 5 | + creator history | 0.676 | 2.96 | +42.4 |
| 5 | + launch counts only | 0.678 | 2.43 | +26.0 |

No AUC gain, so creator history is **not** added for now. The tp = 5 PnL change is inside the noise.

**Strategy B (`scratch6.py`).** One model per level (3, 4, 5, 7, 10), probabilities forced non-increasing in the level, `EV_k = P_k*(k-1.3) + (1-P_k)*H_k`, pick the best level if EV is above a margin.

Fixed level, same models (14 days, 9,085 tokens):

| tp | margin | trades | hit | pnl |
|---|---|---|---|---|
| 3 | 0 | 453 | 34.7% | +8.2 |
| 3 | 0.15 | 201 | 37.8% | +29.5 |
| 4 | 0 | 370 | 26.5% | +31.2 |
| 5 | 0 | 253 | 20.9% | +29.1 |
| 7 | 0 | 269 | 13.0% | +41.3 |
| 7 | 0.15 | 154 | 16.2% | +40.0 |
| 10 | 0 | 219 | 7.3% | -13.5 |
| 10 | 0.15 | 119 | 8.4% | +7.8 |

Strategy B, choose the best level:

| margin | trades | mean tp | pnl | per trade | days > 0 |
|---|---|---|---|---|---|
| 0 | 778 | 5.4 | +22.8 | 0.029 | 6/14 |
| 0.1 | 530 | 5.6 | +58.5 | 0.110 | 9/14 |
| 0.2 | 365 | 5.8 | +46.3 | 0.127 | 9/14 |
| 0.3 | 228 | 6.2 | +54.6 | 0.240 | 9/14 |

At margin 0, the level mix was: tp 3: 279 trades (+4.7), tp 4: 153 (+4.8), tp 5: 59 (-10.0), tp 7: 130 (+32.5), tp 10: 157 (-9.1).

**How much to believe it (day-level bootstrap, 14 days).**

| rule | total | days > 0 | t | first 7 d | last 7 d | bootstrap 5% to 95% |
|---|---|---|---|---|---|---|
| B margin 0.1 | +58.5 | 9/14 | 1.5 | +12.4 | +46.2 | +2.6 to +120.6 |
| B margin 0.2 | +46.3 | 9/14 | 1.1 | +13.8 | +32.4 | -14.4 to +117.1 |
| B margin 0.3 | +54.6 | 9/14 | 1.3 | +21.1 | +33.5 | -6.2 to +123.4 |
| A tp=3 margin 0.15 | +29.5 | 9/14 | 1.4 | +5.7 | +23.8 | -1.7 to +61.8 |
| A tp=7 margin 0.15 | +40.0 | 9/14 | 1.0 | +22.0 | +18.0 | -15.5 to +107.1 |

- All of these are positive and consistent across levels, margins and both halves of the window, which points to real structure. None is statistically solid (t about 1 to 1.5 on 14 days).
- Selection risk: feature groups, model settings and margins were all chosen while looking at the same 14 days. Treat the totals as optimistic.
- The margin matters. A margin of 0 buys too much (778 trades, +22.8). A margin of 0.1 to 0.3 is better in all three rows. That fits the probabilities still being a bit overconfident.
- Levels 5 and 10 lose at margin 0 and level 7 earns the most. That is probably noise in how each level's hit rate was estimated, so we should not hand-pick levels.

## 4i. Single-file solution, Kaggle submissions, data refresh (2026-10-02)

**Solution.** `solution.py` is self-contained (features, one model per level, expected-profit rule, writes `submission.csv`); no cache files, trains inside the run. Backtested on the 14 folds it reproduced the scratch results exactly (+58.5 at margin 0.1, +46.3 at 0.2). `main(levels, margin, fixed)` takes the variants. A notebook version still has to be made for the bot.

**The data was refreshed while we worked.** The first three Kaggle submissions came back `ERROR`: the scorer expected 778 rows and our files had 767. The competition files had been replaced on 2026-10-02 08:33: the window slid one day (train is now 09-01 to 09-30, 16,392 tokens; test is 10-01, 778 tokens). Labels on overlapping tokens are identical. The untouched `sample_submission.csv` errored the same way, which confirmed the cause was the stale test set and not our file.
- Old CSVs are in `data_old/`, old caches in `cache_old_window/`, the three stale submissions in `subs_stale/`.
- Lesson: after any data refresh, re-download `train.csv`, `test.csv` and `sample_submission.csv` and rebuild every cache. Cached out-of-fold predictions are indexed by row position, so reusing them against a new `train.csv` silently pairs the wrong rows. I did exactly that once and got a meaningless -173; those numbers were discarded.
- Check before any submission: row count and mint order must match the current `sample_submission.csv`.

**Kaggle results on the refreshed test day (10-01, 778 tokens), submitted three at once (user asked for one at a time from now on):**

| submission | trades | tp mix | score |
|---|---|---|---|
| B, margin 0.2 | 8 | 3:1, 7:1, 10:6 | -7.48 |
| B, margin 0.1 | 23 | 3:2, 4:6, 5:4, 7:2, 10:9 | -18.78 |
| A fixed tp 7, margin 0.15 | 5 | 7:5 | -5.00 |

The tp 7 submission lost exactly -1.00 on all 5 trades (no hits). One day with 5 to 23 trades cannot separate these. Decision rule fixed before seeing the scores: choose by walk-forward evidence, use Kaggle as a pipeline check.

**Strategy B re-run on the refreshed window (folds 09-17 to 09-30, 9,213 tokens, caches rebuilt):**

| levels | margin | trades | hit | 14-day pnl | days > 0 | worst day | + Kaggle 10-01 | 15-day |
|---|---|---|---|---|---|---|---|---|
| 3,4,5,7,10 | 0.1 | 519 | 22.9% | +58.9 | 7/14 | -16.2 | -18.78 | +40.1 |
| 3,4,5,7,10 | 0.2 | 347 | 22.8% | +47.7 | 8/14 | -15.2 | -7.48 | +40.2 |
| 3,4,5,7,10 | 0.3 | 232 | 21.1% | +39.9 | 6/14 | -8.9 | not submitted | |
| 3,4,5,7 | 0.1 | 462 | 26.2% | +72.6 | 8/14 | -15.2 | | |
| 3,4,5,7 | 0.2 | 300 | 26.3% | +55.2 | 9/14 | -14.2 | | |
| 3,4,5,7 | 0.3 | 190 | 24.2% | +30.4 | 6/14 | -11.4 | | |

- ~~A completely different 14-day window gives nearly the same result.~~ **Correction (later review):** the two fold windows (09-16..09-29 and 09-17..09-30) share 13 of 14 days, so this is the same evidence counted twice, not a replication.
- Adding the Kaggle day, the 15-day totals are about +40 for margins 0.1 and 0.2. The edge is real-looking but small: roughly +0.1 per trade, with individual days between about -19 and +27.
- Level 10 is the weakest level in both windows (fixed tp 10 at margin 0: -13.5 and -6.5; chosen within B at margin 0: -9.1 and -10.7). Dropping it raised the 14-day total by 7 to 14 points. That is inside the noise, so this is a candidate change, not a result.
- In the Kaggle submission, 6 of the 8 trades at margin 0.2 were at tp 10, so the day's loss is partly the weakest level being chosen often.

## 4j. Notebook for the league bot (`solution.ipynb`, built by `build_nb.py` from `solution.py`)

Defaults: levels 3, 4, 5, 7, 10; margin 0.2; 3 seeds. These are the rule fixed before seeing any Kaggle score. Dropping level 10 is a one-line change to `LEVELS` in `solution.py`, then rerun `build_nb.py`.

Tests, all passed:
- **Static scan** of the code for network access, shell calls, pickle or model loading, installs: nothing found.
- **End-to-end run** through Jupyter in the main env (pandas 3.0.6, numpy 2.5.3, lightgbm 4.7.0): 25 s, 778 rows, mint order identical to `sample_submission.csv`, tp valid, 8 tokens bought. The output is identical to the file already submitted to Kaggle as S1.
- **Second library stack** (pandas 2.2.3, numpy 1.26.4, lightgbm 4.5.0, pyarrow 17; env in `.venv_pd2/`): identical output, every tp equal.
- **Simulated bot rotation** on 09-29 (`runs/rot/`): `train.csv` limited to tokens at least 2 h before the day, `test.csv` without answers, notebook run as a black box. Valid file for 614 tokens in 24 s. It bought 12 tokens with 0 hits, true PnL -10.15 (09-29 was also among the worst days in the walk-forward).
- **Resources:** peak memory 1.6 GB, 24 s wall. The bot allows 31 GB and 1 hour.

Not tested: the exact Kaggle image (`gcr.io/kaggle-images/python:v170`). It is 9.1 GB compressed, there is not enough free disk, and this user has no Docker permission. The `/kaggle/input/...` path branch also could not be exercised locally; the flat file-name layout is the one used locally.

## 4k. League bot: v1 registered (2026-10-02)

- Account linked via `/link` (the code was submitted as the Kaggle description with `data/sample_submission.csv`, which is byte-identical to the file the bot attached). Standings name: **dataarthur**.
- `solution.ipynb` registered as **v1**. Run: ok, 778 rows, 8 takes. Look-ahead check passed (answers unchanged when later tokens of the day are removed, 3 cuts).
- Trial score on test day 10-01: **-7.4817**, identical to our Kaggle S1 submission (-7.48172). The bot's sandbox reproduces the local output exactly, so no environment differences.
- Chart: 8 buys, 0 hits (hit rate 0.0%), seven lost the full 1.0 and one about 0.5. Buy-all at 5x on the same day: -389.4.
- v1 first appears in the daily table in about two days (versions count only for test days starting after upload, day boundary 00:00 UTC). Ranked version is the latest eligible; `/use vN` pins one.
- Final scoring: last version at the freeze (30 Nov 23:59 UTC), scored on 1 to 14 Dec. Everything before is practice, so there is time to improve.

## 4l. Review of the plan, and decision (2026-10-02)

Three checks on earlier reasoning:
1. **Older days add no evidence.** Tapes go back to 08-21, but labels exist only in `train.csv` (30 days). Our two copies together cover 08-31 to 09-30, 31 labelled days. The earlier "download Aug 21 to 30" plan is dropped.
2. **The "replication" was not one.** The two 14-day fold windows share 13 days. Corrected in 4i.
3. **Strategy B has a structural bias toward high levels** (`cache/oofB.parquet`, refreshed window, margin 0.2):

| chosen tp | n | predicted hit | realized hit | ratio | predicted EV | realized pnl/trade |
|---|---|---|---|---|---|---|
| 3 | 94 | 0.447 | 0.362 | 0.81 | 0.298 | 0.118 |
| 4 | 89 | 0.360 | 0.258 | 0.72 | 0.451 | 0.165 |
| 5 | 18 | 0.278 | 0.222 | 0.80 | 0.458 | 0.044 |
| 7 | 62 | 0.196 | 0.177 | 0.91 | 0.500 | 0.284 |
| 10 | 84 | 0.134 | 0.083 | 0.62 | 0.526 | 0.041 |

- Each level on its own (top 3% of its own P): ratio 0.82, 0.80, 0.81, 0.92, 0.80. Every level is about 20% overconfident.
- B picks the argmax of EV across levels, and EV error is P error times (k - 1.3 - H). So B is drawn to the levels where P is most overestimated, mostly level 10 (ratio falls from 0.80 to 0.62). This is a winner's curse, not noise. It explains why 6 of v1's 8 buys were tp 10.
- `H` is fine: actual mean held outcome on missed buys -0.786 vs -0.78 to -0.84 assumed.

**Decision**
- Stop adding variants evaluated by PnL on the same 14 days. Every extra comparison overfits those days, and PnL differences of +/-40 are noise.
- Fix the decision layer next. It has a known, measured flaw. More features wait until it is fixed.
- Grow the evidence by archiving each refresh's `train.csv` into `data_archive/` (one new labelled day per day; about 75 labelled days by mid-November). Track v1's daily bot scores as forward evidence.
- Upload v2 to the bot only after the test below, once.

**Pre-registered test (written before running).** Same 14 folds, same features, margin fixed at 0.2 for all, no tuning:
- (i) v1: independent models for 3, 4, 5, 7, 10, argmax EV.
- (ii) v1 restricted to levels 3, 4, 5, 7.
- (iii) Joint model: one LightGBM on rows stacked over levels {2, 3, 4, 5, 7, 10, 15} with `log k` as a feature under a monotone-decreasing constraint, so levels share strength and P falls smoothly with k. A single Platt calibration (logistic on logit P), fitted on the last 5 training days with a model trained on the earlier days. Decide on levels 3, 4, 5, 6, 7, 8, 10.

Primary metric: honesty of the chosen trades, i.e. realized / predicted hit per chosen level close to 1, and mean predicted EV minus realized pnl per trade close to 0. This is less noisy than PnL. Secondary: PnL and positive days.

Rule: pick (iii) if its chosen trades are honestly calibrated (ratios roughly 0.85 to 1.15 at the levels it uses) and its PnL is not clearly worse than (ii). Otherwise pick (ii), the simpler fix. Keep (i) only if both fail.

## 4m. Result of the pre-registered test (`scratch7.py`) and v2

| config | trades | pnl | days > 0 | predicted EV/trade | realized/trade | gap |
|---|---|---|---|---|---|---|
| (i) v1, levels 3,4,5,7,10 | 347 | +47.7 | 8/14 | +0.437 | +0.137 | +0.30 |
| (ii) v1, levels 3,4,5,7 | 300 | +55.2 | 9/14 | +0.408 | +0.184 | +0.22 |
| (iii) joint monotone + Platt | 401 | -17.1 | 7/14 | +0.328 | -0.043 | +0.37 |
| diagnostic: joint, no calibration | 250 | +29.9 | 8/14 | +0.380 | +0.119 | +0.26 |

Realized/predicted on chosen trades: (ii) 0.81, 0.74, 0.70, 0.94 at tp 3, 4, 5, 7. (iii) 0.74, 0.31, 0.00, 0.57, 0.69 at tp 3, 4, 5, 8, 10.

- **(iii) failed, and the design was wrong.** The Platt slope came out between 0.47 and 0.99, i.e. it compresses probabilities. One compression shared by all levels pushes the small probabilities of high levels up, which inflated tp 8 (278 trades, ratio 0.57). The fix made the targeted problem worse.
- ~~**Useful finding: the overconfidence is drift.**~~ **Correction (4p):** this slope pattern belongs to the joint model's inner fits. For v2 itself the overconfidence turned out to be a selection effect, not drift; see 4p. Platt slope per fold: about 0.99 for the first folds, falling to about 0.47 to 0.50 for 09-23 to 09-26, then back to 0.84. A model trained on earlier weeks is much more overconfident in some weeks than others. A fixed correction cannot follow this; the 0.2 margin acts as a rough buffer.
- **Decision by the pre-registered rule: (ii).** The reason is structural (level 10's winner's curse, ratio 0.62), not the +7.5 pnl difference, which is noise. Level 5 in (ii) looks weak (21 trades, ratio 0.70) but it is not hand-tuned further.
- (ii) is still about 20% overconfident (gap +0.22 per trade). That is the next real problem.

**v2:** `solution.py` with `LEVELS = [3, 4, 5, 7]`, margin 0.2, rebuilt into `solution.ipynb`. Verified by running the notebook end to end: 778 rows, mint order matches the sample, tp valid, max tp 7. On test day 10-01 it buys 4 (tp 3: 1, tp 7: 3). v1 files kept as `runs/solution_v1.py` and `runs/solution_v1.ipynb`.

**Next problem to work on: overconfidence on chosen trades** (first thought to be drift; 4p shows it is mostly selection). Ideas to test later, pre-registered one at a time: weight recent days more in training; per-level calibration fitted on the most recent days only; features that describe the current market regime (daily migration count, the day's share of tokens reaching 2x, both computed only from resolved tokens).

## 4n. League bot: v2 registered (2026-10-02)

- `solution.ipynb` v2 (levels 3, 4, 5, 7, margin 0.2; sha256 `ad103338...721e`) uploaded from the user's phone. Run: ok, 778 rows, 4 takes, which matches the local run exactly (tp 3: 1, tp 7: 3). Look-ahead check passed.
- Trial score on 10-01: **-4.0000**. All 4 buys missed and each lost the full 1.0. v1 on the same day: -7.48 with 8 buys.
- With a hit rate of about 25%, 0 hits from 4 trades happens about 30% of the time by chance, so this day says nothing either way.
- v2 is now the ranked version (latest eligible). It first appears in the daily table in about two days.

## 4o. Drift work, step 1: recency (pre-registered 2026-10-03, before running)

Agreed order with the user: idea 5 (recency), then idea 3 (market temperature), then idea 1 (pessimistic estimate) as a safety layer; then holdings and wallet features.

Test (`scratch8.py`): same 14 folds (09-17 to 09-30), same 64 features, same per-level LightGBM settings, levels 3, 4, 5, 7, margin 0.2, 3 seeds. `H_k` stays the unweighted training average for all configs. No parameter is tuned.
- (a) **v2 baseline**: reused from `cache/oofB.parquet` (P for levels 3 to 7 is unaffected by the level-10 model).
- (b) **Time-decay weights**: each training token weighted `0.5 ** (age_days / 7)`, age measured from the end of that fold's training data. Half-life fixed at 7 days in advance.
- (c) **Recency ensemble**: average of the P from models trained on the last 7 days, the last 14 days, and all training days.

Metrics:
- Primary: on chosen trades, the gap (mean predicted EV minus realized pnl per trade) and realized/predicted hit ratio. Reported overall and for the drift folds 09-22 to 09-26.
- Decision-independent check: per fold, the top 10% of tokens by P(3x), mean predicted vs realized hit rate.
- Secondary: pnl, days > 0.

Rule: adopt a candidate if it shrinks the overall gap by at least 0.05 per trade vs (a), improves the realized/predicted ratio in the drift folds, and its pnl is not worse than (a) by more than 20. If both pass, take the larger gap reduction; if that is within 0.02, take (b) as the simpler one. Otherwise keep v2.

## 4p. Result of drift step 1, and what the overconfidence really is

| config | trades | pnl | days > 0 | gap | ratio | drift folds: trades | gap | ratio | pnl |
|---|---|---|---|---|---|---|---|---|---|
| (a) v2 baseline | 300 | +55.2 | 9/14 | 0.224 | 0.80 | 135 | 0.211 | 0.87 | +24.4 |
| (b) time-decay, half-life 7 d | 397 | +58.3 | 8/14 | 0.331 | 0.73 | 199 | 0.366 | 0.77 | +29.9 |
| (c) recency ensemble 7/14/all | 351 | +61.3 | 7/14 | 0.286 | 0.75 | 157 | 0.404 | 0.74 | +17.4 |

- **Both candidates fail the pre-registered rule** (gap and drift-fold ratio both worse). **v2 stays.** PnL differences are noise.
- Decision-independent check, top 10% by P(3x): v2 ratio 0.93 in other folds and **1.06 in the drift folds**. So v2 is not more overconfident in the "drift" weeks.

**Calibration vs selectivity (v2, per fold, realized/predicted for tokens above each cut of that level's own P):**

| level | top 20% | top 10% | top 5% | top 2% | top 1% | drift folds top 10% / top 2% |
|---|---|---|---|---|---|---|
| 3 | 1.01 | 0.98 | 0.90 | 0.83 | 0.72 | 1.06 / 0.87 |
| 4 | 1.00 | 0.90 | 0.92 | 0.75 | 0.77 | 0.96 / 0.73 |
| 5 | 1.08 | 0.94 | 0.91 | 0.80 | 0.78 | 0.94 / 0.83 |
| 7 | 0.92 | 0.82 | 0.74 | 0.78 | 0.88 | 0.96 / 0.73 |

- **The overconfidence is a selection effect.** The model is honest for the top 20% and 20 to 25% overconfident in the top 1 to 2%, which is where the buys are. The most extreme estimates are partly noise (regression to the mean), and drift weeks look the same as the rest.
- This explains why recency hurt: training on less data gives noisier estimates, and buying the top end catches more of that noise.
- Consequence for the plan: idea 3 (market temperature) loses its motivation as a calibration fix (it may still add signal later). The right tools are ones that account for estimation noise at the top end:
  - idea 1, a pessimistic (lower-bound) estimate from models trained on resampled days;
  - per-level isotonic calibration fitted on out-of-fold predictions inside the training window, which would learn "the top end is overstated" directly.

## 4q. Selection-noise fixes (pre-registered 2026-10-03, before running)

**Queue (agreed with user):** (1) this test: pessimistic estimate vs per-level calibration; (2) holdings features (unsold bags at the snapshot); (3) wallet features (smart money and snipers). Market temperature is parked (4p).

Test (`scratch9.py`): same 14 folds, 64 features, levels 3, 4, 5, 7, `H_k` unweighted as before.
- (a) **v2 baseline**, margin 0.2 (reused predictions).
- (d) **Pessimistic estimate**: per level, 10 models, each trained on a bootstrap resample of training *days* (a day drawn twice counts twice), one seed each, same LightGBM settings. Use the 25th percentile of the 10 predictions as P.
- (e) **Per-level isotonic calibration**: inside each fold's training window, the last 8 days are split into two 4-day blocks; each block is scored by a v2 model trained only on tokens at least 2 h before the block. An isotonic curve per level is fitted on those out-of-fold scores and applied to the v2 predictions for the test day.

Both candidates are meant to produce honest probabilities, so they run at **margin 0** (the 0.2 margin was a buffer for the overconfidence). For reference only, both are also reported at margin 0.2; that is not a candidate.

Rule: adopt a candidate if, against (a), it shrinks the overall gap by at least 0.05 per trade, brings the chosen-trade realized/predicted ratio closer to 1, and its pnl is not worse by more than 20. If both pass, take the larger gap reduction; if within 0.02, take (e), which is cheaper to run. Otherwise keep v2.

## 4r. Result of the selection-noise test (`scratch9.py`)

| config | trades | pnl | days > 0 | predicted EV/trade | realized/trade | gap | ratio | per-level ratio (n) |
|---|---|---|---|---|---|---|---|---|
| (a) v2, margin 0.2 | 300 | +55.2 | 9/14 | 0.408 | 0.184 | 0.224 | 0.80 | 3: 0.81 (94), 4: 0.74 (90), 5: 0.70 (21), 7: 0.94 (95) |
| (d) pessimistic, margin 0 | 274 | +2.3 | 6/14 | 0.159 | 0.008 | 0.150 | 0.91 | 3: 0.93 (129), 4: 1.00 (95), 5: 0.68 (28), 7: 0.33 (22) |
| (e) isotonic, margin 0 | 705 | -6.7 | 5/14 | 0.210 | -0.010 | 0.219 | 0.82 | 3: 0.87 (373), 4: 0.66 (173), 5: 0.78 (76), 7: 0.94 (83) |
| ref: (d) at margin 0.2 | 91 | +10.5 | 7/14 | 0.327 | 0.115 | 0.212 | 0.87 | |
| ref: (e) at margin 0.2 | 238 | +21.2 | 8/14 | 0.445 | 0.089 | 0.356 | 0.73 | |

- **(d)** passes on gap (0.150, a 0.074 reduction) and ratio (0.91), but fails on pnl (+2.3, 53 below v2; limit 20). **(e)** fails on gap (0.219). **v2 stays.**
- With honest probabilities, the trades that clear zero earn about zero (+0.008 per trade). v2's profit comes from its most confident trades, especially tp 7 (ratio 0.94, +0.29 per trade), which (d) almost removed (22 trades, ratio 0.33).
- Conclusion: the crude 0.2 margin on raw probabilities works better than the principled corrections we tried. Three decision-layer tests in a row (joint model, recency, noise fixes) did not beat v2, and 14 days cannot separate them further. **Stop polishing the decision layer; move to new information** (holdings, then wallets).

## 4s. Holdings features (pre-registered 2026-10-03, before running)

Facts from the 09-20 tapes:
- The curve always sells exactly **793.1M tokens** (net curve buys = 793.1M for every token; supply 1B). About 205M go into the pool at migration.
- Curve `tok` equals `base_coin_amount / 1e6`. Curve `wallet` equals `signing_wallet`.
- The creator appears as a curve buyer in 96% of tokens. In many launches `bundled_buys` = 793.1M tokens: **the creator bought the whole curve in the launch bundle** and holds 79% of supply at migration unless they sell.

Features (`feats_hold.py`): net position per wallet at the snapshot = curve buys - curve sells (executed only) + pool buys - pool sells (first 60 s, direction normalised). The pool account itself is not a wallet. Shares are of total supply (1B).
- `h_top1`, `h_top5`, `h_top10`: holdings of the largest 1, 5, 10 wallets.
- `h_creator`: creator's holdings; `h_creator_sold`: fraction of the creator's bought tokens already sold.
- `h_top10buyers_sold`: fraction of the tokens bought by the 10 largest curve buyers that they have already sold.
- `h_early`: holdings of wallets whose first curve buy came within 5 s of the curve's first trade (snipers).
- `h_holders`: number of wallets holding more than 0.1% of supply.
- `h_float`: holdings of everyone outside the top 10.

Test (`scratch10.py`): same 14 folds, v2 decision (levels 3, 4, 5, 7, margin 0.2). Compare the 64 v1 features vs 64 + holdings.

Rule: adopt if the paired day-bootstrap 90% interval of the mean AUC gain (averaged over levels 3, 4, 5, 7; 2,000 resamples of the 14 days) is above 0, and pnl is not worse than v2 by more than 20. Otherwise do not adopt.

## 4t. Result of the holdings test (`scratch10.py`) and v3

| level | AUC v1 features | AUC + holdings |
|---|---|---|
| 3 | 0.6610 | 0.6664 |
| 4 | 0.6567 | 0.6636 |
| 5 | 0.6648 | 0.6687 |
| 7 | 0.6766 | 0.6794 |

- Mean per-day AUC gain over levels: **+0.0053**, 90% day-bootstrap interval **[+0.0026, +0.0078]**, gain on 13 of 14 days.
- Decision layer: v2 300 trades, +55.2, gap 0.224, ratio 0.80. v2 + holdings 371 trades, **+70.9**, 8/14 days positive, gap 0.245, ratio 0.79.
- **Rule passed (interval above 0, pnl not worse): adopted.** A small but consistent gain.
- Holdings columns by gain share at tp 3: `h_creator` 0.029 (rank 7 of 73), `h_holders` 0.019 (16), `h_early` 0.014 (23), `h_top10` 0.013 (26), `h_top1` 0.012 (31); the rest below 0.01.

**v3** = v2 + holdings (73 features; levels 3, 4, 5, 7; margin 0.2). `hold_features` is built into `solution.py`, and `build_features` now takes the creator per mint.
- The single file reproduces the test exactly on the 14 folds (+70.9, 371 trades).
- Notebook run end to end: 52 s, 778 rows, mint order matches the sample, tp valid, static scan clean. On 10-01 it buys 9 (tp 3: 1, 4: 1, 5: 2, 7: 5).
- sha256 `6abeb115...b643`. v2 kept as `runs/solution_v2.py` and `runs/solution_v2.ipynb`.

## 4u. League bot: v3 registered (2026-10-03)

- v3 (sha256 `6abeb115...b643`) uploaded. Run: ok, 778 rows, 9 takes, matching the local run. Look-ahead check passed. Ranked version is now v3.
- Trial score on 10-01: **-9.0000**. All 9 buys missed, each losing the full 1.0.
- On 10-01, all three versions bought 21 tokens between them (v1 8, v2 4, v3 9, overlapping) and **none hit**. At a realistic 20 to 25% hit rate, 9 misses in a row happens about 7 to 13% of the time. That is unusual but possible for one day.
- To check once 10-01 has labels (after the next refresh it becomes a training day): the base hit rate on 10-01 vs other days, the outcomes of our picks (how close they got to their tp), and whether the picks share something (level, feature pattern) that the walk-forward days did not show.

## 4v. Post-mortem of 10-01 (`scratch11_postmortem.py`, after the 10-03 refresh)

Data: refresh at 2026-10-03 08:36 UTC. Train is now 09-02 to 10-01 (16,539 tokens), test is 10-02 (724 tokens). The 10-01 picks and probabilities of v1, v2 and v3 were saved to `runs/pm1001/` before the refresh. 693 of the 778 tokens on 10-01 are labelled; tokens from 22:00 UTC are still excluded from train (one v3 buy, at 22:59, is unknown).

1. **10-01 was a hot day, not a cold one.** Share reaching 2x/3x/5x/7x: 36.4/17.6/8.5/4.6% vs 30.2/14.7/6.0/3.4% over the previous 30 days. The 3x share ranks 24 of 31 days from the bottom (range 7.2% to 22.0%). It was also busy: 778 tokens vs a median of 604.
2. **Our buys found strong openers that peaked too early.** 6 of v3's 8 labelled buys reached at least 1.95x (base rate for 2x is 36%), then collapsed to about 0.005x. Peaks reached 0.24 to 0.72 of their tp. Summed predicted P of v3's 8 labelled buys is about 1.9, or about 1.5 after the usual 20% overconfidence. Zero hits has roughly a 20% chance.
3. **Model ranking was normal.** v3 AUC on 10-01: 0.616 / 0.610 / 0.680 / 0.714 at tp 3 / 4 / 5 / 7, vs 0.666 / 0.664 / 0.669 / 0.679 in the walk-forward. At tp 7 its top 10% was underconfident (predicted 0.098, realized 0.157).
4. **Inputs looked slightly calmer than usual.** Median `p_ret_open` and `p_depth` were in the bottom 7% of daily medians; other key features were in their normal range.
5. Footnote: v1 bought a tp 10 token that reached 6.38x. v2 and v3 skipped it because no level 3 to 7 cleared the margin for it.

**Verdict:** no regime break and no bug. 10-01 was bad luck on a handful of trades. No change to the model.

**Tooling fix:** `pull_day.sh` downloaded every day tape missing locally, including the 08-21 to 08-30 archive (3.0 GB, unplanned). It now fetches only days from the first training day to the test day. The 3 GB of archive tapes are still on disk (free space 6.3 GB); they could serve the wallet features (sniper frequency needs no labels) or be deleted.

## 4w. Wallet features (pre-registered 2026-10-03, before running)

User decision: keep the 08-21 to 08-30 archive tapes for this test.

Participation table: from every pool tape available (08-21 onward), per (token, wallet) the SOL bought in the first 60 s and the time of the wallet's first buy. Only buys, direction normalised.

**Label-free (only trades from days before the token's day; lookback 14 days):**
- `w_snipe_share`: share of the token's first-minute buy volume from wallets that bought within the first 5 s of at least 5 distinct tokens in the previous 14 days (serial snipers).
- `w_repeat_share`: share of first-minute buy volume from wallets that bought any token's first minute in the previous 14 days.

**Outcome-based (one-hour rule):** a wallet's record = tokens whose first-minute pool it bought, with label `max_x >= 3`, shrunk toward the base rate with 5 pseudo-tokens. Only labels from the current `train.csv` are used (as in the real run).
- `w_rep_mean`: buy-volume-weighted mean record of the token's first-minute buyers.
- `w_smart_share`: share of buy volume from wallets with at least 5 resolved tokens and a shrunk record of at least 0.25.
- `w_cold_share`: same, with a shrunk record of at most 0.08.
- Timing: for a training token at time `mt_i`, only tokens with `mt_j + 3600 <= mt_i` count. For a test-day token, only tokens in the training window count (`mt_j <= day start - 7200`), which is exactly what the real run can see.

Test (`scratch12.py`): walk-forward on the refreshed window (last 14 days are now 09-18 to 10-01), v3 decision layer (levels 3, 4, 5, 7, margin 0.2). Compare v3 features (73) vs v3 + 5 wallet features. The baseline is recomputed on this window; old out-of-fold caches are not reused. Out-of-fold files now store the mint, and alignment is checked by mint.

Rule (same as holdings): adopt if the paired day-bootstrap 90% interval of the mean AUC gain over levels 3, 4, 5, 7 is above 0, and pnl is not worse than v3 by more than 20.

Risk noted in advance: it is not known whether the bot mounts the archive tapes. If it does not, the label-free features would see less history during the first 14 days of the training window. That is acceptable for this test, and it gets checked before any v4.

## 4x. Result of the wallet test (`scratch12.py`, `feats_wallet.py`)

Participation table: 5.24M (token, wallet) rows, 25,219 tokens, 818,252 wallets, 43 days of tapes (08-21 to 10-02).
Leak self-check before the test: a token's rolling wallet features are identical after deleting every later token from the history.
One-day look (09-25), reach-3x by `w_rep_mean` tercile: 6.8% / 15.0% / 25.6%. By `w_snipe_share`: 15.0% / 15.5% / 16.9%.

Walk-forward on the refreshed window (folds 09-18 to 10-01), v3 decision layer:

| level | AUC v3 | AUC + wallet | AUC + wallet, placebo |
|---|---|---|---|
| 3 | 0.6594 | 0.6704 | 0.6595 |
| 4 | 0.6486 | 0.6736 | 0.6476 |
| 5 | 0.6593 | 0.6908 | 0.6593 |
| 7 | 0.6699 | 0.7010 | 0.6743 |

- **Mean per-day AUC gain: +0.0231, 90% interval [+0.0151, +0.0319], gain on 13 of 14 days.** About 4x the holdings gain.
- Decision layer: v3 367 trades, +47.5, 7/14 days positive, gap 0.287, ratio 0.74. v3 + wallet 531 trades, **+60.7**, 8/14, gap 0.353, ratio 0.77.
- **Rule passed: adopted.** `w_rep_mean` is the strongest new column (gain share 0.035, rank 4 of 78), then `w_cold_share` (rank 17). The label-free sniper features are weak (ranks 45 and 56).
- **Placebo test** (outcomes shuffled across tokens before building wallet records, same pipeline): gain **+0.0005, interval [-0.0007, +0.0017]**, 8/14 days. The gain disappears, so the signal comes from real wallet track records and not from a structural leak.
- Watch: the model buys more (531 vs 367 trades) and the gap grows (0.353 vs 0.287). It is more confident, still about 23% overconfident on chosen trades.

## 4y. Stale caches found, clean rerun, worst case without archive, and v4

**Stale caches (second time).** The v4 single file backtested to +62.0 / 526 trades vs +60.7 / 531 in `scratch12.py`. A column-by-column comparison found the experiment caches were stale after the 10-03 refresh:
- `feat_v0` (trade counts) had been built when 10-01 was the test day and covered training days only, so all 693 labelled 10-01 tokens had missing counts.
- The 81 tokens from the last 2 hours of 09-30 sat in the gap before the old test day and were never cached, so all their features were missing.

Fix in code (not only in notes): `feats.build`, `feats_hold.build` and the count cache in `scratch2.py` now rebuild automatically when they do not cover every current train and test mint; the wallet participation cache rebuilds when new tape days appear. The count cache also covers the test day now.

**Clean rerun** (all caches rebuilt):

| level | AUC v3 | AUC + wallet |
|---|---|---|
| 3 | 0.6608 | 0.6719 |
| 4 | 0.6482 | 0.6731 |
| 5 | 0.6582 | 0.6898 |
| 7 | 0.6697 | 0.7010 |

- Mean per-day AUC gain **+0.0229, 90% interval [+0.0148, +0.0319]**, gain on 12 of 14 days. Decision unchanged.
- v3: 366 trades, +48.5, 7/14 days, gap 0.284, ratio 0.74. v3 + wallet: 526 trades, **+62.0**, 8/14 days, gap 0.351, ratio 0.77. This now matches the v4 single-file backtest exactly (+62.0, 526 trades).
- Both arms of the stale run had the same missing features, so the earlier comparison was fair, and its numbers were close (+0.0231).

**Worst case without archive tapes** (wallet history only from tapes inside the training window): gain **+0.0226, interval [+0.0144, +0.0313]**, 13/14 days; v3 + wallet 561 trades, +52.6. v4 does not depend on whether the bot mounts the 08-21 to 08-30 tapes.

**v4** = v3 + wallet features (78 features; levels 3, 4, 5, 7; margin 0.2). The wallet code is built into `solution.py` (`wallet_participation`, `wallet_label_free`, `wallet_history`, `wallet_outcome`, `add_wallet_features`). It uses whatever pool tapes are mounted; training tokens get records under the one-hour rule, and test-day tokens get records from the training window only (as of test-day start minus 3600 s).
- Notebook run end to end on the 10-03 data (test day 10-02, 724 tokens): 83 s, peak memory 3.2 GB, valid file, static scan clean. It buys 15 (tp 3: 3, 4: 1, 5: 2, 7: 9).
- sha256 `3af89ac4...9a93`. v3 kept as `runs/solution_v3.py` and `runs/solution_v3.ipynb`.

## 4z. League bot v4, the 16-vs-15 takes mismatch, and the public notebooks (2026-10-03)

**v4 on the bot:** registered, run ok, 724 rows, **16 takes** (local run: 15). Look-ahead check passed. Trial score on 10-02: **-0.06**, 2 hits of 16 (12.5%). v4 is the ranked version.

**Mismatch diagnosis.** v1 to v3 matched the bot exactly; v4 does not.

| run | takes | tokens changed vs local default |
|---|---|---|
| local default | 15 | — |
| LightGBM forced col-wise + deterministic | 15 | 0 |
| LightGBM forced row-wise + deterministic | 15 | 0 |
| only tapes inside the training window | 13 | 4 |
| bot | 16 | unknown |

- LightGBM numerics are ruled out: both forced modes are identical to the default, and no token's best EV is within 0.01 of the 0.2 margin.
- The tape set matters: v4's label-free sniper features look back 14 days of tapes, so their values depend on which tape days are mounted. v1 to v3 only read tapes for the window's own days, which is why they matched.
- Conclusion: the bot almost certainly mounts a different tape set than ours (exact difference unknown; the bot returns only a score). Fix and confirmation in one step: **v4.1 restricts the sniper-count history to tape days inside the training window.** If the bot then matches the local run, the cause is confirmed. Expected cost is small: without archive tapes the wallet gain was +0.0226 vs +0.0229.

**Public notebooks reviewed** (11, in `public_nbs/`, not committed). Ideas:
- **A. Richer wallet stats** (Avik Das, most votes): max and top-3 buyer records, elite-wallet count and share, empirical-Bayes record measured at 5x. Reputation is his strongest signal too.
- **B. Model ensemble:** ExtraTrees fitted per tp (Artem Goncharov) averaged with LightGBM. This targets the measured selection noise at the top end.
- C. Per-token miss model (Huber regression of the held outcome; kozykappa / Artem). Our constant H matched reality on average (-0.786), so the gain is probably small.
- D. Direct payoff regression per tp (Anh Nam / Artem).
- E. Two-stage survive-then-pump cascade (Avik / Jayden); close to our per-level models.
- Not copied: Avik's buy-the-top-1%-of-the-test-day rule. It ranks tokens within the test day, which conflicts with the bot's look-ahead check. His walk-forward: +24.4 over 16 days (09-09 to 09-24) at top 0.5%, tp 5 (different window; not comparable to ours).

Proposed order: v4.1 (window-only sniper history), then A, then B, each pre-registered.

## 4aa. v4.1: wallet tapes restricted to the window

- Change: `wallet_participation(lo, hi)` reads only tape days from the first training day to the test day; `add_wallet_features` passes the window. Both the sniper counts and the track records now depend only on tapes the bot is guaranteed to mount.
- Clean 14-fold backtest (folds 09-18 to 10-01): **+53.6**, 560 trades, 7/14 days positive; mean per-day AUC at tp 3/4/5/7: 0.672 / 0.679 / 0.694 / 0.713. v4 on the same folds: +62.0, 526 trades, 8/14. The difference is within noise; this is the correctness fix, not a tuning step.
- Notebook run end to end: 74 s, valid file. On test day 10-02 it buys **13** (tp 3: 5, tp 7: 8), the same as the earlier window-only diagnostic.
- **Prediction for the bot: 13 takes.** A match confirms the tape set caused the v4 mismatch. sha256 `6bc0b372...f4fb`. v4 kept as `runs/solution_v4.py` and `runs/solution_v4.ipynb`.

## 4ab. Idea A: richer wallet stats (pre-registered 2026-10-03, before running)

From the Avik Das notebook. Same participation table, same window-only tapes, same one-hour rule and test-day timing as v4.1. New per-token features over the first-minute buyers:
- `w_rep_max`: highest shrunk 3x record among the buyers.
- `w_rep_top3`: mean of the three highest shrunk 3x records.
- `w_elite_n`: number of buyers with at least 5 resolved tokens and a shrunk 3x record of at least 0.25.
- `w_known_share`: share of buyers (by count) with at least one resolved token.
- `w_rep5_mean`: buy-volume-weighted shrunk **5x** record (prior 0.06 from the competition page, 5 pseudo-tokens).

Test (`scratch13.py`): same 14 folds (09-18 to 10-01), v4.1 decision layer. Compare v4.1 (78 features) vs v4.1 + these 5. Both arms are recomputed in the same script from clean features.

Rule (as before): adopt if the paired day-bootstrap 90% interval of the mean AUC gain over levels 3, 4, 5, 7 is above 0, and pnl is not worse than v4.1 by more than 20.

## 4ac. Result of idea A (`scratch13.py`)

| level | AUC v4.1 | AUC + rich wallet |
|---|---|---|
| 3 | 0.6720 | 0.6703 |
| 4 | 0.6737 | 0.6800 |
| 5 | 0.6884 | 0.6909 |
| 7 | 0.7001 | 0.7045 |

- Mean per-day AUC gain **+0.0023, 90% interval [-0.0021, +0.0060]**, 11/14 days. The interval includes 0.
- Decision layer: v4.1 560 trades, +53.6; + rich wallet 615 trades, +79.7, 6/14 days, gap 0.337, ratio 0.76.
- **Rule failed (interval not above 0): not adopted.** The +26 pnl without a reliable AUC gain is the kind of 14-day noise we agreed not to chase. The existing wallet features already capture most of the track-record signal.

## 4ad. Idea B: LightGBM + ExtraTrees ensemble (pre-registered 2026-10-03, before running)

Motivation: the measured main weakness is estimation noise at the top end (4p). Averaging two different model types should reduce it.
- Per level, P = 0.5 x (current LightGBM, 3 seeds) + 0.5 x (ExtraTreesClassifier: 300 trees, min_samples_leaf 80, max_features 0.5, random_state 0).
- ExtraTrees inputs: signed log `sign(x) * log1p(|x|)` (its random split points are drawn between min and max, so heavy tails matter), missing values set to -50.
- Same 78 v4.1 features, same 14 folds, same decision layer (levels 3, 4, 5, 7, margin 0.2).
- Rule (as before): adopt if the paired day-bootstrap 90% interval of the mean AUC gain is above 0 and pnl is not worse than v4.1 by more than 20. Also reported: gap and ratio on chosen trades (the noise this targets).

## 4ae. Result of idea B (`scratch14.py`) and v5

| level | AUC LightGBM (v4.1) | AUC ExtraTrees | AUC ensemble |
|---|---|---|---|
| 3 | 0.6720 | 0.6684 | 0.6736 |
| 4 | 0.6737 | 0.6719 | 0.6768 |
| 5 | 0.6884 | 0.6858 | 0.6916 |
| 7 | 0.7001 | 0.7051 | 0.7062 |

- Ensemble vs v4.1, mean per-day AUC gain **+0.0040, 90% interval [+0.0007, +0.0075]**, gain on 7/14 days.
- Decision layer:

| config | trades | pnl | days > 0 | gap | ratio |
|---|---|---|---|---|---|
| v4.1 (LightGBM) | 560 | +53.6 | 7/14 | 0.369 | 0.75 |
| ExtraTrees only (reference) | 255 | -8.8 | 4/14 | 0.321 | 0.78 |
| **ensemble 50/50** | **374** | **+63.2** | **8/14** | **0.186** | **0.85** |

- **Rule passed: adopted.** The AUC gain is small, but the target of the idea was hit clearly: the overconfidence on chosen trades is halved (gap 0.369 to 0.186, ratio 0.75 to 0.85). This is the first fix for the selection noise found in 4p; calibration-style fixes (4m, 4r) had failed.
- ExtraTrees alone is worse than LightGBM (fewer trades, -8.8), so the benefit comes from combining two different model types.

**v5** = v4.1 with `fit_level` averaging LightGBM (3 seeds) and ExtraTrees (300 trees, min_samples_leaf 80, max_features 0.5, signed-log inputs, missing as -50).
- Single file reproduces the test exactly (+63.2, 374 trades, 8/14).
- Notebook run end to end: 78 s, peak memory 3.2 GB, valid file, static scan clean. On test day 10-02 it buys 10 (tp 3: 5, tp 4: 1, tp 7: 4).
- sha256 `108000a2...2358`. v4.1 kept as `runs/solution_v41.py` and `runs/solution_v41.ipynb`.

## 4af. League bot: v5 registered (2026-10-03)

- v5 (sha256 `108000a2...2358`) uploaded directly (v4.1 was skipped). Run: ok, 724 rows, **10 takes**, exactly the local prediction. Look-ahead check passed. v5 is the ranked version.
- **Tape diagnosis confirmed:** with wallet tapes restricted to the window, local and bot runs match again (v4: 15 local vs 16 bot; v5: 10 vs 10).
- Trial score on 10-02: **-4.0963** (v4 on the same day: -0.06 with 16 takes). One day with about 10 trades says nothing; the comparison between versions rests on the 14-day walk-forward (v5 +63.2, gap 0.186, vs v4.1 +53.6, gap 0.369).

## 4ag. Margin re-test, idea C, idea D (pre-registered 2026-10-03, before running)

All three use v5's out-of-fold predictions on the same 14 folds (09-18 to 10-01): `cache/oof_ensemble.parquet`, columns `e3..e7` (P) and `H3..H7` (constant H), which reproduce the v5 backtest exactly.

**1. Margin** (`scratch15.py`, no refit). Candidates 0, 0.1, 0.15, 0.25, 0.3 vs the current 0.2.
- Rule: switch only if the best candidate's paired day-bootstrap 90% interval of (pnl at that margin minus pnl at 0.2) is above 0 (2,000 resamples of the 14 days). Five candidates are compared on the same days, so a pass is a weak signal; no pass means keep 0.2.

**2. Idea C: per-token miss model** (`scratch16.py`). For each level k, a regressor predicts the held outcome `max(final_x - 1.3, -1)` of tokens that miss k, trained only on the training window's misses: 0.5 x LightGBM (Huber loss, 3 seeds) + 0.5 x ExtraTrees regressor (signed-log inputs). It replaces the constant `H_k` in `EV = P*(k - 1.3) + (1 - P)*H_k(x)`; P stays v5's.
- Rule: adopt if (a) on validation tokens that missed k, the model's mean absolute error beats the constant `H_k`, with the paired day-bootstrap 90% interval of the per-day improvement (averaged over levels) above 0, and (b) pnl is not worse than v5 by more than 20.

**3. Idea D: direct payoff regression** (`scratch16.py`). For each level k, a regressor predicts the realized pnl of buying at k (`k - 1.3` if hit, else the held outcome) for every training token: 0.5 x LightGBM (L2, 3 seeds) + 0.5 x ExtraTrees regressor. Its prediction is EV_k directly; tp = the level with the best EV if above 0.2.
- Signal metric: per day and level, the Spearman correlation between predicted EV_k and realized pnl at k. Rule: adopt if the paired day-bootstrap 90% interval of (D minus v5), averaged over levels, is above 0, and pnl is not worse than v5 by more than 20.

## 4ah. Result of the margin re-test (`scratch15.py`)

| margin | trades | pnl | days > 0 | pnl - pnl at 0.2 | 90% interval | realized per trade |
|---|---|---|---|---|---|---|
| 0 | 866 | +32.8 | 7/14 | -30.5 | [-97.8, +37.8] | 0.038 |
| 0.10 | 554 | +42.9 | 7/14 | -20.3 | [-62.1, +24.0] | 0.077 |
| 0.15 | 465 | +68.7 | 6/14 | +5.5 | [-25.7, +41.3] | 0.148 |
| **0.20** | **374** | **+63.2** | **8/14** | 0 | — | **0.169** |
| 0.25 | 279 | +81.3 | 7/14 | +18.0 | [-0.2, +35.6] | 0.291 |
| 0.30 | 208 | +65.1 | 6/14 | +1.8 | [-22.4, +26.2] | 0.313 |

- **No candidate passes; keep 0.2.** The best, 0.25, misses narrowly (interval reaches -0.2) and was the best of five, which weakens it further.
- Realized pnl per trade rises steadily with the margin while the total is flat between 0.15 and 0.3: the edge sits in the most confident trades, and 0.2 is a reasonable middle. Margins below 0.15 clearly dilute it.

## 4ai. Results of ideas C and D (`scratch16.py`), and a flaw in both signal metrics

| config | trades | pnl | days > 0 | predicted EV/trade | realized/trade | gap |
|---|---|---|---|---|---|---|
| v5 | 374 | +63.2 | 8/14 | +0.355 | +0.169 | 0.186 |
| C: v5 P + per-token miss model | 309 | **+73.8** | 7/14 | +0.376 | **+0.239** | **0.137** |
| D: direct payoff regression | 317 | +43.9 | 4/14 | +0.363 | +0.138 | 0.225 |

Signal metrics as pre-registered:
- C: MAE on validation misses better by **+0.0915**, 90% interval [+0.0841, +0.0996], 14/14 days (MAE 0.232 to 0.137 at tp 3; correlation of the model with the held outcome 0.43 / 0.35 / 0.31 / 0.28 at tp 3 / 4 / 5 / 7).
- D: Spearman(EV, realized pnl) better than v5 by **+0.19**, interval [+0.166, +0.218], 14/14 days (v5 0.10 to 0.13, D 0.28 to 0.31).
- Both pass as written (D's pnl is 19.3 below v5, just inside the 20 guard).

**Both signal metrics were badly chosen, found after seeing the results:**
- 83 to 86% of misses end with a held outcome of exactly -1 (final_x near 0). MAE is minimised by the median, so a model that mostly predicts -1 beats the constant mean on MAE without knowing more. Expected profit needs the mean, so the right metric is MSE.
- Spearman over all tokens is dominated by the 85% that miss; how dead a dead token ends up does not change which tokens get bought.

Handling: no adoption on the flawed metrics alone.
- **D rejected.** Every decision-relevant number is worse (pnl -19.3, 4/14 positive days vs 8, gap 0.225 vs 0.186).
- **C re-checked with the correct metric (MSE)**: improvement **+0.0332, 90% interval [+0.0288, +0.0378]**, 14/14 days. Bias on misses (realized / constant / model): tp 3 -0.889 / -0.837 / -0.898; tp 7 -0.770 / -0.765 / -0.824. On the tokens v5 bought that then missed (n = 269): realized -0.841, constant -0.810, model -0.851. The constant is optimistic; the Huber model is slightly pessimistic but closer. **C adopted.**
- Lesson for future pre-registrations: choose signal metrics that measure what the decision uses (the mean of the payoff on the tokens that would be bought), not convenient generic ones.

## 4aj. v6: per-token miss model

**v6** = v5 with `expected_profit` using a per-token held outcome: `fit_miss` (LightGBM Huber, 3 seeds, averaged with an ExtraTrees regressor on signed-log inputs, trained on the window's misses of each level) replaces the constant `H_k`.
- Single file reproduces the test exactly: **+73.8**, 309 trades, 7/14 days (v5: +63.2, 374, 8/14).
- Notebook run end to end: 77 s, peak memory 3.2 GB, valid file, static scan clean. On test day 10-02 it buys **8** (all tp 7). Prediction for the bot: 8 takes.
- sha256 `582866f6...645b`. v5 kept as `runs/solution_v5.py` and `runs/solution_v5.ipynb`.

## 4ak. League bot: v6 registered (2026-10-03)

- v6 (sha256 `582866f6...645b`) uploaded. Run: ok, 724 rows, **8 takes**, exactly the local prediction (all tp 7). Look-ahead check passed. v6 is the ranked version.
- Trial score on 10-02: **+1.5374**, the first positive trial score. One day and 8 trades; it is consistent with the walk-forward but proves nothing on its own.
- Trial scores on 10-02 so far: v4 -0.06 (16 takes), v5 -4.10 (10), v6 +1.54 (8).

## 4al. Refresh 2026-10-04: v6 trial reproduced, prediction for 10-03

- `./pull_day.sh`: window 09-03..10-02 (16,741 tokens), test 10-03 (784 tokens), archived `train_window_2026-09-03_to_10-02.csv`. Kaggle storage returned 429 twice; `pull_day.sh` now retries each download with backoff (0/20/60/120 s).
- **v6 on 10-02, scored with the new labels: +1.5374, identical to the bot.** 8 takes, all tp 7: 0 hits, 2 positive holds (final 6.63x after a 6.51x max, a near miss; and 2.28x), 1 small hold (+0.23), 5 rugs at -1.
- **Prediction for the bot on 10-03: 8 takes** (tp 4: 1, tp 5: 5, tp 7: 2). Run 112 s locally. Copies: `runs/sub_v6_2026-10-02.csv`, `runs/sub_v6_2026-10-03.csv`.
- Found while checking: the newest labelled day in every refresh stops at 22:00 UTC (all 4 archived windows); the next refresh completes it (10-01: 693 → 778). See trap in section 8.
  - **Correction (same day, after reading the Overview/Evaluation pages):** this is a documented embargo, not late labels: "the last two hours before [the test day] are excluded from training", because their 1-hour outcome would overlap the test day. Bot and local runs see the same cut.

### Bot docs read (Kaggle Overview, Evaluation and Standings pages, 2026-10-04)

Pages fetched through Kaggle's page API (the site itself needs JavaScript); copies in the session scratchpad, not committed.
- **A version counts only for test days that started (00:00 UTC) after its upload.** The ranked version for a day is the latest version eligible for that day (unless pinned with `/use vN`).
- Standings page = **PnL of one test day**, rewritten once a day after the rotation (10-03 update at 10:39 UTC showed test day 10-02). Test day D is posted during the rotation on D+1.
- Our uploads: v1, v2 on 10-02 (v2 built 09:58 UTC); v3 to v6 on 10-03 (v3 at 04:13 UTC, v6 at about 13:00 UTC).
- So: test day **10-02**: no eligible version, dataarthur is absent (correct, as the table shows). Test day **10-03**: ranked version is **v2**, not v6. Test day **10-04** onwards: **v6**, first posted around 10-05 10:40 UTC.
- My earlier claim "the bot's 10-03 standings should show v6 with 8 takes" was wrong; the 10-03 row will be v2.

- **10-05 refresh:** window 09-04..10-03 (17,019 tokens), test 10-04 (798 tokens), archived. v6 on 10-04: **2 takes** (both tp 7), `runs/sub_v6_2026-10-04.csv`.
- **10-04 standings (v6's first ranked day, read 10-05 12:53 UTC):** -2.00 with 2 takes, as predicted; both lost the full stake. Day range +55.61 (quantative, 55 takes) to -26.60; 11 entries at 0. The bot status message again showed +1.5374 under test day 10-04: it is always v6's stored upload trial.

### Bot daily log (the honest out-of-sample record)

| test day | ranked version | predicted takes | bot takes | bot score | local score |
|---|---|---|---|---|---|
| 10-02 | none eligible (v6 trial only) | 8 (v6) | 8 (trial) | +1.54 (trial) | +1.54 |
| 10-03 | v2 | 7 (tp 4: 2, tp 5: 1, tp 7: 4) | **7** | **-7.00** (30th of 34) | -6.00 on 6 labelled (1 after 22:00) |
| 10-04 | v6 | 2 (tp 7: 2) | **2** | **-2.00** (33rd of 42) | after 10-06 refresh |
| 10-04 (v7 trial) | trial only | 2 (tp 5: 1, tp 7: 1) | 2 | +2.70 (trial) | after 10-06 refresh |
| 10-05 | v6 | 2 (tp 7: 2) | **2** | **+0.65** (14th) | after 10-07 refresh |
| 10-06 | v7 (pinned) | 5 (tp 3: 1, tp 4: 1, tp 7: 3) | **5** | **+1.40** (21st) | +4.40 (tp near-tie flip, 4bk) |
| 10-07 | v7 | not predicted (session down) | **6** | **-6.00** (47th of 55; from `ranking_history.csv`) | rebuild v7 -3.30 (8 takes) |
| 10-08 | v7 | 5 (tp 5: 1, tp 7: 4) | **5** | **+1.70** (13th of 56) | |
| 10-09 | **v9** (`/use v9`) | not predicted (session down); rebuild to 22:00: 5 | **8** | **-8.00** (60th) | -5.00 to 22:00 |
| 10-10 | v9 | 4 (tp 3: 2, tp 4: 1, tp 5: 1) | **4** | **+6.10** (10th of 65; history) | +5.10 (3 hits); rebuild +2.40 (3 takes, 1 shared with the bot) |
| 10-11 | v9 | not predicted | **2** | **+2.70** (24th of 66; history) | rebuild +1.70 (3 takes; both bot picks shared, same tp) |
| 10-12 | v9 | 3 (tp 3: 1, tp 4: 1, tp 7: 1) | **2** | **-2.00** (54th) | after 10-14 refresh (local tapes were stale, 4cc) |
| 10-13 | v9 | 13 (tp 4: 1, tp 5: 2, tp 7: 10) | **13** | **-7.49** (50th of 82) | saved picks -1.38 on 12 labelled; rebuild with re-issued tapes -8.08 (4ch); v10 -2.00 (2 takes) |
| 10-14 | v9 | 4 (tp 4: 1, tp 5: 2, tp 7: 1); v10 would take 1 (tp 5) | **4** | **-4.00** (69th of 83; history) | v9 -4.00 (4 takes, 0 hits; all 4 bot picks shared); v10 -1.00 |
| 10-15 | **v10** (first ranked day) | 2 (tp 3: 2; EVs 0.217 / 0.216, near-ties) | **0** | **+0.00** (31st of 89) | saved picks +0.70 (2 takes, 1 hit, to 22:00); v11 +1.70 |
| 10-16 | v10 | 1 (tp 3; EV 0.228) | **0** | **+0.00** (37th of 92) | saved pick hit: +1.70 (the bot's run had it just under 0.2) |
| 10-17 | v10 | not predicted (session down) | **1** | **-1.00** (50th of 98; history) | |
| 10-18 | v10 | 0 | **0** | **+0.00** (26th of 101; 18 > 0, 31 = 0, 52 < 0) | 0.00 |
| 10-19 | v10 | not predicted (session down) | **0** | **+0.00** (14th of 104; history) | fresh-day rebuild (re-issued tapes) takes 1: tp 7, EV 0.246, hit +2.04 |
| 10-20 | v10 | not predicted | **0** | **+0.00** (41st of 108) | rebuild takes 1: tp 7, EV 0.221, hit +3.17 |
| 10-21 | v10 | not predicted | **0** | **+0.00** (25th of 113) | rebuild 0 |
| 10-22 | v10 | not predicted | **0** | **+0.00** (43rd of 116) | after 10-26 refresh |
| 10-23 | v10 | 0 | **0** | **+0.00** (34th) | |
| 10-24 | v10 | 0 | **0** | **+0.00** (23rd) | |
| 10-25 | v10 | 0 | **0** | **+0.00** (36th of 128) | 0.00 |
| 10-26 | v10 | 2 (tp 3: 2) | **0** | **+0.00** (39th of 129; the first `ranking_history` copy showed 1 take, -1.00, 88th, with about half of all rows different; later replaced by the page's run) | saved picks +0.70 (2 takes, 1 hit) |
| 10-27 | v10 | not predicted (session down) | **0** | **+0.00** (36th of 134) | |
| 10-28 | v10 | not predicted | **1** | **+1.70** (13th of 135) | |
| 10-29 | v10 | not predicted | **0** | **+0.00** (30th of 138) | |
| 10-30 | v10 | not predicted | **0** | **+0.00** (21st of 141) | |
| 10-31 | v10 | 16 after the fact (tp 3: 12, tp 4: 3, tp 5: 1) | **8** | **+2.80** (63rd of 143; hot day: 71 > 0, top +30.5) | local takes twice the bot's: needs `/takes 2026-10-31` |

v6 on 10-03 for reference only (not ranked that day): 8 takes; scored on the 10-05 refresh: **-5.85 on 6 labelled buys, 0 hits, 2 buys after 22:00 unlabelled** (so -5.85 to -7.85). Near misses that then crashed: 3.90x vs tp 4, 5.93x vs tp 7, 4.28x vs tp 5. 10-03 reach rates 3/5/7x: 17.6/8.4/4.3%, a normal day. v6 would not have rescued it.

- **10-03 standings (posted 10-04 10:44 UTC):** dataarthur -7.00 with 7 takes (all 7 lost the full stake), v2 as predicted: the take count matches exactly, confirming the version-eligibility reading. Day range: +13.02 to -30.05 across 34 entries; 7 entries at 0 (skip all, errors).
- **v6 pinned** by the user with `/use v6` (10-04 10:51 UTC). v6 upload time per the bot: 2026-10-03 13:15:13 UTC. **A future v7 needs `/use latest` or `/use v7` after upload**, otherwise v6 stays ranked.
- The bot's status message pairs the current window header (test day 10-03) with v6's stored trial score (+1.5374, which is the 10-02 trial). It is not a 10-03 score. Local copies `runs/sub_v2_2026-10-03.csv`, `runs/sub_v6_2026-10-03.csv`.

## 4am. Curve-buyer wallet records (pre-registered 2026-10-05, before running)

User decisions: **all** successful curve buys define a token's curve buyers; a wallet's track record comes from its **curve and pool buys combined**.

Candidate = v6 with:
- **Curve participation:** per (token, wallet), SOL bought in successful curve buys (`failed == 0`, `direction == 'buy'`, `ts_rel <= 0`) from the token's own day tape. Only tape days in the window (first training day to the test day), like the pool table.
- **Combined record:** participation = unique (token, wallet) pairs over pool first-minute buys and curve buys. Record = tokens the wallet took part in, label `max_x >= 3`, shrunk to 0.14 with 5 pseudo-tokens; one-hour rule for training rows (only tokens with `mt_j + 3600 <= mt_i`); test-day rows use records as of test-day start - 3600 (labels end at start - 7200), as in v6.
- The three pool outcome features (`w_rep_mean`, `w_smart_share`, `w_cold_share`) are recomputed with the combined record (same pool buyers and weights). Label-free `w_snipe_share`, `w_repeat_share` unchanged.
- **New features** over the token's curve buyers, SOL-weighted, combined record: `cw_rep_mean`, `cw_smart_share` (>= 5 resolved tokens and record >= 0.25), `cw_cold_share` (>= 5 resolved, record <= 0.08). 78 + 3 = 81 features.

Test (`scratch17.py`): walk-forward on the current window, folds = last 14 days **09-20 to 10-03** (10-02 and 10-03 never used for any decision before; 10-03 labelled to 22:00 only). Both arms recomputed in the same script. Signal: per-day AUC of `fit_level` (v6 ensemble) at levels 3, 4, 5, 7. Guard: full v6 decision layer (`expected_profit` with `fit_miss`, margin 0.2).

Rule: adopt if the paired day-bootstrap 90% interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0, **and** pnl is not worse than v6 by more than 20. If it passes, two more checks before a v7: (1) placebo (labels shuffled across tokens before building records) must lose the gain (interval includes 0); (2) the full notebook run must stay far inside the bot limits (1 h, 31 GB).

## 4an. Result of the curve-buyer wallet test (`scratch17.py`)

Tables: pool pairs 3.58M, curve pairs 3.51M, combined 6.83M (token, wallet) pairs, 1.02M wallets (window 09-04..10-03). Leak self-check passed (curve features of early tokens identical after removing later labels). The combined record barely moves the pool features (`w_smart_share` mean 0.088 → 0.090); most curve buyers have under 5 resolved tokens, so `cw_smart_share` and `cw_cold_share` are 0 for the median token.

| level | AUC v6 | AUC + curve wallet |
|---|---|---|
| 3 | 0.6710 | 0.6770 |
| 4 | 0.6688 | 0.6736 |
| 5 | 0.6749 | 0.6841 |
| 7 | 0.6905 | 0.6969 |

- **Mean per-day AUC gain +0.0057, 90% interval [+0.0033, +0.0081], 13/14 days.** Signal criterion passes (about a quarter of the pool-wallet gain).
- Decision layer: v6 377 trades, **+67.9**, 8/14 days, gap 0.202, ratio 0.80. Candidate 367 trades, **+49.3**, 6/14, gap 0.242, ratio 0.77. PnL is 18.6 lower: inside the 20 guard, so **the rule passes as written**. Most of the difference is one day (09-24: +30.8 vs +15.6).
- v6 per day (09-20..10-03): +10.40 +5.66 +1.77 +41.73 +30.82 +6.89 +1.90 +25.93 -18.41 -9.00 -8.20 -5.00 -6.80 -9.85. **The last 6 days are all negative (-57.3)** for both arms; with the bot's 10-03/10-04 losses that is 8 losing days in a row.
- **Placebo (`scratch17.py placebo`): gain +0.0001, 90% interval [-0.0009, +0.0011], 9/14 days** (AUC 0.6706 / 0.6667 / 0.6768 / 0.6916). The gain vanishes with shuffled labels: it comes from real track records. (The placebo log's leak self-check prints False by construction: it compares real-label records with shuffled-label features. The main run's check passed.)
- Next per pre-registration: runtime check of the full notebook, then the v7 decision (user). Placebo defined now, before running: v6 features unchanged + the 3 `cw_` features built from combined records with labels shuffled across tokens; the gain over v6 must vanish (interval includes 0).

## 4ao. Drop the calendar features `dow` and `hour` (pre-registered 2026-10-05, before running)

Motivation (streak study, 4an follow-up): since 09-28 v6's chosen trades hit 7.2% vs 29.2% predicted (09-20..09-27: 31.8% vs 32.7%), while per-day AUC stayed normal (0.63-0.70) and the market's 3x share only dipped (19.1% → 16.7%). The largest shift in the chosen trades' features was `dow` (-1.0 sd) and `hour` (+0.55 sd). With 30 training days each weekday appears ~4 times, so `dow` (and partly `hour`) can only learn noise. Second-largest: `x_sell_from_curve_buyers` (+0.56 sd for picks, +0.06 for all tokens); noted, not tested here.

Candidate = v6 without `dow` and `hour` (76 features). Same folds as 4an (09-20 to 10-03), same model and decision layer (`fit_level` + `fit_miss`, margin 0.2). Baseline arm re-used from `cache/oof_curvewallet.parquet` (v6, identical seeds), after checking on one fold that a fresh v6 run reproduces it.

Rule (removal of features suspected to be noise, so the simpler model wins ties): drop them if **all** hold: (a) the 90% day-bootstrap interval of the mean per-day AUC change over levels 3, 4, 5, 7 has a lower bound >= -0.002 (no real ranking loss); (b) pnl not worse than v6 by more than 20; (c) the chosen-trade gap (predicted EV minus realised pnl per trade) is not larger than v6's. Reported, not part of the rule: pnl on 09-28 to 10-03.

## 4ap. Result of 4ao (`scratch18.py`): calendar features dropped

Cached v6 arm reproduced exactly on the first fold.

| level | AUC v6 | AUC no calendar |
|---|---|---|
| 3 | 0.6710 | 0.6716 |
| 4 | 0.6688 | 0.6692 |
| 5 | 0.6749 | 0.6748 |
| 7 | 0.6905 | 0.6915 |

- Mean per-day AUC change **-0.0004, 90% interval [-0.0018, +0.0009]**, 6/14 days better: (a) passes (lower bound >= -0.002).
- v6: 377 trades, +67.9, 8/14, gap 0.202, ratio 0.80; 09-28..10-03: -57.3 (97 trades, hit 7.2%).
- No calendar: 366 trades, **+84.0**, 7/14, **gap 0.160**, ratio 0.83; 09-28..10-03: **-33.2** (90 trades, hit 11.1%). (b) and (c) pass.
- **Rule passed: `dow` and `hour` are dropped.** Ranking unchanged; overconfidence on chosen trades smaller. The losing stretch is softened, not removed.

## 4aq. Combination check: no-calendar + curve wallet (pre-registered 2026-10-05, before running)

Both 4an (curve wallet) and 4ao (no calendar) passed. Before building v7, check that curve wallet still adds on top of the no-calendar model.
Test (`scratch19.py`): folds 09-20 to 10-03. Baseline = v6 without `dow`/`hour` (76 features; arm re-used from `cache/oof_nocalendar.parquet` after a first-fold reproducibility check). Candidate = baseline with the combined-record pool outcome features + the 3 `cw_` features (79 features).
Rule (same as 4an): v7 = candidate if the 90% interval of the mean per-day AUC gain is above 0 **and** pnl is not worse than the baseline by more than 20. Otherwise v7 = no-calendar only.

## 4ar. Result of 4aq (`scratch19.py`) and v7

Leak self-check passed; cached no-calendar arm reproduced on the first fold.

| level | AUC no calendar | AUC + curve wallet |
|---|---|---|
| 3 | 0.6716 | 0.6771 |
| 4 | 0.6692 | 0.6757 |
| 5 | 0.6748 | 0.6839 |
| 7 | 0.6915 | 0.6952 |

- Mean per-day AUC gain **+0.0057, 90% interval [+0.0028, +0.0085]**, 10/14 days.
- No calendar: 366 trades, +84.0, 7/14, gap 0.160. **+ curve wallet: 387 trades, +91.1, 7/14, gap 0.138, ratio 0.82.** 09-28..10-03: -32.3 (105 trades, hit 13.3%) vs -33.2.
- **Rule passed: v7 = v6 - {dow, hour} + curve-buyer wallet features with combined pool + curve records (79 features).** Over v6 on the same 14 folds: +91.1 vs +67.9, gap 0.138 vs 0.202.

**v7 build checks:**
- `solution.py` run on the 10-05 data (test day 10-04): 108 s, peak RSS 3.56 GB, valid file. Buys **2** (tp 5: 1, tp 7: 1), none of v6's 2 picks.
- Reproduction of the backtest through `solution.py` (fold 10-03): features equal to the backtest's except for float rounding (max 4e-16) in the six wallet outcome columns, from summing in a different row order; that moves P by at most 0.0012 (tree splits at thresholds). No logic difference. Bot and local runs use the same code and inputs, so they still match each other.
- Notebook executed end to end through nbconvert: identical output to the script run; static scan clean. sha256 `3dbe5cd4fe7a99ba...`. v6 kept as `runs/solution_v6.py` / `.ipynb`.
- **Prediction for the bot's trial (test day 10-04): 2 takes.** Uploaded on 10-05, v7 counts from test day **10-06**. v6 is pinned: after the upload, `/use latest` is needed.

## 4as. League bot: v7 registered (2026-10-05)

- v7 (sha256 `3dbe5cd4...`) uploaded. Run: ok, 798 rows, **2 takes**, exactly the local prediction. Look-ahead check passed (3 cuts).
- Trial score on test day 10-04: **+2.70** (one hit at tp 5, +3.70; one loss, -1.00). v6, ranked that day: -2.00 with 2 different tokens. One day, two trades: no evidence either way.
- Bot reply: "Ranked version: v6 (your choice via /use)". **`/use latest` needed** for v7 to be ranked; v7 is eligible from test day 10-06.

## 4at. Extended walk-forward, v6 vs v7 (registered 2026-10-05, before running)

User question: "did you run it on all days?" The 14-day backtest only covers 09-20..10-03. Check on more days with all archived labels (08-31..10-03, 34 days), `scratch20.py`:
- Test days 09-10 to 10-03 (24). Each fold mimics the bot: training = labelled tokens of at most the 30 days before the test day minus the last 2 hours (early folds have 10 to 29 days); wallet tapes, records and label-free stats only from the fold's first training day to the test day.
- v6 = 78 features with pool-only records and `dow`/`hour`; v7 = 79 features as built. Full decision layer for both.
- Not a decision test (v7 is already chosen). What is reported: total and per-day pnl, and v7 - v6 with a 90% day-bootstrap interval, separately for **09-10..09-19 (never used for any decision)** and 09-20..10-03. Reading agreed in advance: if v7 - v6 on 09-10..09-19 is clearly negative (interval below 0), v7 is reconsidered before its first ranked day (10-06).

## 4au. Result of the extended walk-forward (`scratch20.py`)

24 test days (09-10..10-03), bot-like folds (30-day cap, early folds 10-29 training days). Cumulative: v6 **+66.5** (11/24 days > 0), v7 **+76.7** (14/24).

| days | v6 | v7 | v7 - v6, 90% day-bootstrap |
|---|---|---|---|
| 09-10..09-19 (never used for any decision) | +10.2 (5/10 > 0) | +22.1 (7/10) | +11.9 [-3.5, +29.1] |
| 09-20..10-03 | +56.3 (6/14) | +54.6 (7/14) | -1.7 [-30.1, +26.2] |
| all 24 | +66.5 | +76.7 | +10.2 [-24.0, +42.6] |

- Pre-agreed reading: v7 would be reconsidered only if v7 - v6 on 09-10..09-19 were clearly negative. It is +11.9 (interval includes 0): **v7 stays.**
- Honest caveat: on 09-20..10-03 with these bot-like windows (which include the 08-31..09-03 labels) v7 is level with v6 (-1.7), while the 14-day backtest on the current window showed +23.2. **The v7 - v6 difference is not robust to the training window; all intervals include 0.** What holds in every view: v7 is never clearly worse, has more positive days, and loses less on most days of the 09-28.. stretch.
- Model noise: the v6 arm here has the v6 features in a different column order (calendar columns last) and on 10-02 gives 6 trades / -2.80, while the deployed v6 gave 8 / +1.54 on the bot with the same window. Column order changes the ExtraTrees and LightGBM column sampling; the day-level swing from that alone is ~4 points. Version differences of this size are within model noise. Idea for later: more seeds / bagged ensembles to cut this variance.
- Early folds (10-19 training days) trade 0-7 times a day; the strategy only becomes active with ~20+ training days.

## 4av. Bigger ensembles to cut model noise (pre-registered 2026-10-06, before running)

Motivation (4au): column order alone moved one day from +1.54 to -2.80; version gaps are inside model noise.
Candidate "v7-big" = v7 with LightGBM **10 seeds** (was 3) and ExtraTrees **1000 trees** (was 300), in both `fit_level` and `fit_miss`. Nothing else changes.

Test (`scratch21.py`): test days 09-20..10-03 (14), bot-like folds as in 4au (30-day cap, window-only wallet tapes and records). Each arm is run as two **replicates**: A = seeds 0.., ExtraTrees random_state 0, columns as built; B = seeds 100.., random_state 1, columns in reverse order. First-fold check: replicate A of v7 must equal `solution.fit_level`.
Measures: stability = mean over days of |pnl_A - pnl_B| and pick agreement (Jaccard of bought tokens, all days pooled); signal = per-day AUC (replicate A) over levels 3, 4, 5, 7; pnl = mean of A and B.
Rule: adopt v7-big if (a) the mean |pnl_A - pnl_B| per day is at least 30% lower than v7's **and** its pick agreement is higher; (b) the 90% day-bootstrap interval of the AUC change has lower bound >= -0.002; (c) pnl is not worse than v7 by more than 20; (d) the full notebook stays under 15 min locally (bot: 1 h).

## 4aw. Result of 4av (`scratch21.py`) and v8

First-fold check: replicate A of v7 equals `solution.fit_level`.

| | v7 (3 seeds, 300 trees) | v7-big (10 seeds, 1000 trees) |
|---|---|---|
| pnl replicate A / B / mean | +54.6 / +51.3 / **+52.9** | +50.4 / +54.7 / **+52.5** |
| mean per-day pnl difference between replicates, mean abs | 2.97 | **1.30** (-56%) |
| pick agreement (Jaccard of bought tokens) | 0.893 | **0.957** |
| same tp on union of picks | 0.780 | 0.917 |

- AUC change big - v7 (replicate A): **+0.0004, 90% [+0.0002, +0.0007]**, 10/14 days.
- (a) instability -56% (needed -30%), Jaccard higher; (b) AUC lower bound +0.0002 >= -0.002; (c) pnl -0.4; (d) full run 141 s, 3.51 GB. **Rule passed: v8 = v7 with SEEDS = 10 and ET_TREES = 1000.**
- Remaining replicate noise is concentrated on busy days where one marginal trade flips (09-26, 10-03).

**v8 build checks:** on the 10-05 data (test day 10-04) v8 makes exactly v7's 2 picks with the same tp. Notebook run through nbconvert: identical to the script run, valid file, static scan clean. sha256 `d6e5f99d0e778cb3...`. v7 kept as `runs/solution_v7.py` / `.ipynb`.
**Prediction for the bot's trial:** on test day 10-04 (upload before the 10-06 rotation, ~10:45 UTC): 2 takes, the same tokens as v7, so **+2.70**. After the rotation the trial day is 10-05 (prediction after today's refresh). Uploaded on 10-06, v8 counts from test day 10-07.

## 4ax. League bot: v8 registered, v7 pinned (2026-10-06)

- v8 (sha256 `d6e5f99d...`) uploaded. Run: ok, 798 rows, **2 takes**; look-ahead check passed. Trial on test day 10-04: **+2.70**, exactly as predicted (same 2 tokens as v7: one hit at tp 5 around 18:00 UTC, one miss around 19:00; buy-all at 5x: -464.3).
- User pinned **v7** (`/use v7`): "Ranked version: v7 (your choice via /use)". v7 is ranked from test day 10-06; test day 10-05 is scored with v6 (or whatever was ranked when it started).
- Plan (user): compare v7 and v8 for two days (test days 10-05 and 10-06: local scoring of both, plus the bot's v7 result for 10-06), then `/use v8`.

## 4ay. Refresh 2026-10-06 (late: 11:48 UTC) and first comparison day

- Refresh 3.5 h later than usual (organisers' side); standings also not rotated by 10:00 UTC. Window 09-05..10-04, test 10-05 (712 tokens), archived. Disk 2.8 GB free.
- New `daily_compare.py`: scores every saved `runs/sub_<version>_<day>.csv` on all labels and runs v6 / v7 (`versions/`) / v8 (`solution.py`) on the test day.
- Scored: 10-03 v6 **-3.15** (8 takes, 1 hit; -5.85 with the earlier partial labels). 10-04: v6 **-2.00** (= bot), v7 **+2.70**, v8 **+2.70** (= both trials).
- **10-05 standings posted 10-06 15:17 UTC (4.5 h late): dataarthur +0.65, 2 takes (= predicted), 14th.** First positive ranked day.
- Predictions for test day 10-05 (ranked: v6): **v6 2 takes (tp 7: 2)**; v7 1 (tp 5); v8 2 (tp 5, tp 7). Shared picks v7/v8: 1 of 2; none with v6.

## 4az. Market temperature, label-free (pre-registered 2026-10-07, before running)

Motivation: in the 09-28.. stretch the model stayed confident while its picks died (4an follow-up); nothing in the features describes the current market. Label-based temperature is impossible on the test day (labels end 2 h before it), so use only first-minute tape data of tokens that migrated just before.
Features for token i, over tokens j in the run's universe (train + test tokens, exactly what the bot has) with `mt_i - W <= mt_j <= mt_i - 60` (their first minute finished):
- `m_n1h` (W = 1 h) and `m_n6h` (W = 6 h): number of such tokens;
- `m_ret1h`, `m_vol1h`, `m_peak1h`: median `p_ret`, `p_vol`, `p_peak` over the 1 h set (NaN if fewer than 3 tokens).
Self-check: features of test-day tokens unchanged when later test-day tokens are removed.

Test (`scratch22.py`): bot-like folds 09-20..10-03 as in 4av. Baseline = v7 model size (3 seeds, 300 trees), replicate A, re-used from `cache/oof_bigensemble.parquet` after a first-fold reproduction check. Candidate = same + 5 `m_` features (84).
Rule: adopt if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0 and pnl is not worse by more than 20. Reported: pnl on 09-28..10-03.

## 4ba. Result of 4az (`scratch22.py`): market temperature rejected

- First attempt stopped: the cached baseline did not reproduce. Cause: the newest archive file lists **same-second tokens in a different order**; rows are sorted by `mt` only, so tied rows changed order, which changes LightGBM/ExtraTrees subsampling (P moved by up to 0.011). Feature values were identical; no leak. Fixed by reading exactly the archive files the cache used. Note for later: sort by (`mt`, `mint`) in new experiment code for order-stable folds.
- Rerun: baseline reproduced; look-ahead self-check passed.

| level | AUC v7 | AUC + temperature |
|---|---|---|
| 3 | 0.6734 | 0.6728 |
| 4 | 0.6729 | 0.6726 |
| 5 | 0.6828 | 0.6821 |
| 7 | 0.7030 | 0.7025 |

- Mean per-day AUC gain **-0.0007, 90% [-0.0022, +0.0009]**, 4/14 days. pnl v7 +54.6 (344 trades) vs **+43.6** (323); 09-28..10-03: -34.7 vs **-44.4**.
- **Rule failed: rejected.** The label-free market medians add noise; in the losing stretch the model traded more, not less.

## 4bb. LightGBM capacity (pre-registered 2026-10-07, before running)

The LightGBM settings were never tuned (7 leaves, 300 trees, lr 0.03, min_child 150 / 80 for k = 7). Candidate: **15 leaves, 600 trees, min_child 80 (40 for k = 7)** in `fit_level`; `fit_miss` 15 leaves, 600 trees, min_child 80. Everything else unchanged (ExtraTrees, features, decision).
Test (`scratch23.py`): bot-like folds 09-20..10-03, 3 seeds, same archive files as 4av; baseline = cached v7 replicate A (first-fold reproduction check).
Rule: adopt if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0 and pnl is not worse by more than 20.

## 4bc. Result of 4bb (`scratch23.py`): LightGBM capacity, near miss, not adopted

Baseline reproduced on the first fold.

| level | AUC v7 | AUC capacity |
|---|---|---|
| 3 | 0.6734 | 0.6780 |
| 4 | 0.6729 | 0.6742 |
| 5 | 0.6828 | 0.6848 |
| 7 | 0.7030 | 0.7069 |

- Mean per-day AUC gain **+0.0017, 90% [-0.0008, +0.0044]**, 9/14 days. **Rule failed (interval includes 0): not adopted.**
- pnl v7 +54.6 (344 trades) vs capacity **+80.1 (475 trades)**, 8/14 days; 09-28..10-03: -34.7 vs -33.2. It trades ~40% more.
- Same pattern as earlier rejections (more pnl, no reliable signal gain). Kept as a **near-miss to re-test on days never used for decisions** (test days from 10-04 on), pre-registered with this exact configuration, once about a week of new labels exists.

## 4bd. CatBoost as a third model family (pre-registered 2026-10-07, before running)

Candidate: in `fit_level`, P = equal average of LightGBM (3 seeds), ExtraTrees and **CatBoost** (`CatBoostClassifier`, 500 iterations, depth 6, lr 0.05, l2 5, random_seed 0, 4 threads, raw inputs, NaN as missing). `fit_miss`, features and decision unchanged. CatBoost 1.2.10 locally; the bot's Kaggle image ships CatBoost.
Test (`scratch24.py`): bot-like folds 09-20..10-03, same archive files as 4av; baseline = cached v7 replicate A (first-fold reproduction check).
Rule: adopt if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0 and pnl is not worse by more than 20. If adopted, check the CatBoost version in the Kaggle image and the runtime before any upload.

## 4be. Result of 4bd (`scratch24.py`): CatBoost adopted

Baseline reproduced on the first fold.

| level | AUC v7 | AUC + CatBoost |
|---|---|---|
| 3 | 0.6734 | 0.6776 |
| 4 | 0.6729 | 0.6774 |
| 5 | 0.6828 | 0.6864 |
| 7 | 0.7030 | 0.7086 |

- Mean per-day AUC gain **+0.0045, 90% [+0.0033, +0.0055], 13/14 days**. The largest reliable gain since the wallet features (4x).
- pnl v7 +54.6 (344 trades, 7/14 days > 0) vs **+73.4 (445 trades, 9/14)**; 09-28..10-03: -34.7 vs -37.5.
- **Rule passed: adopted.** Next: v9 = v8 (10 LightGBM seeds, 1000 ExtraTrees trees) + CatBoost in `fit_level`; check the Kaggle image's CatBoost, runtime and the notebook before any upload.

## 4bf. v9 = v8 + CatBoost

- `fit_level`: equal average of LightGBM (10 seeds), ExtraTrees (1000 trees) and CatBoost (500 iterations, depth 6, lr 0.05, l2 5, seed 0, 4 threads). Falls back to the two-family average if `catboost` cannot be imported (it is in Kaggle's `kaggle_requirements.txt`, unpinned); a take-count mismatch on the trial would reveal a fallback.
- Full run on the 10-06 data (test day 10-05): **160 s, 3.67 GB**, 7 takes (tp 3: 1, tp 4: 3, tp 5: 2, tp 7: 1); includes v8's 2 picks. Notebook through nbconvert identical to the script run; static scan clean. sha256 `d93545740b1797c9...`. v8 kept in `versions/` (sha256 matches the uploaded v8).
- Not yet backtested in its exact v9 form (10 seeds + 1000 trees + CatBoost); the adoption test used v7-size LightGBM/ExtraTrees. The two changes passed separately and act on different things (noise vs signal).
- **Prediction for the bot's trial (current bot test day 10-05): 7 takes.** Uploaded on 10-07, v9 would count from test day 10-08.

## 4bg. Refresh 2026-10-07 (10:49 UTC): second comparison day

- Window 09-06..10-05, test 10-06 (766 tokens), archived. Disk 2.2 GB free.
- Scored 10-05 (labels to 22:00): v6 **+0.65** (= bot), v7 0.00 (its 1 buy is after 22:00, unscored), v8 **+3.81** (1 of 2 scored), v9 **+1.51** (6 of 7 scored, 1 hit).
- Predictions for test day 10-06: **v7 (ranked) 5 takes** (tp 3: 1, tp 4: 1, tp 7: 3); v8 4 (4 shared with v7); v9 14 (tp 4: 9, tp 5: 2, tp 7: 3). A v9 upload now would have its trial on the bot's current test day (10-06 after today's rotation): 14 takes.

## 4bh. Confirmation: v9 vs v8 as complete versions (pre-registered 2026-10-07, before running)

v9 was assembled from two separately tested changes. Test (`scratch25.py`): bot-like folds 09-20..10-03 (archive files as in 4av), each arm uses its own file's `fit_level` (`versions/solution_v8.py` vs `solution.py`); `fit_miss` is identical in both, computed once.
Rule (as 4bd): `/use v9` if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0 and pnl is not worse than v8 by more than 20. Otherwise v8 stays the candidate for `/use`.

## 4bi. Result of 4bh (`scratch25.py`): v9 confirmed

| level | AUC v8 | AUC v9 |
|---|---|---|
| 3 | 0.6739 | 0.6779 |
| 4 | 0.6734 | 0.6777 |
| 5 | 0.6835 | 0.6869 |
| 7 | 0.7030 | 0.7086 |

- Mean per-day AUC gain **+0.0044, 90% [+0.0032, +0.0055], 13/14 days**.
- v8: 340 trades, +50.4, 6/14 days > 0, hit 27.4%; 09-28..10-03 -39.4. **v9: 441 trades, +71.1, 9/14, hit 27.2%**; 09-28..10-03 -45.4.
- **Rule passed: `/use v9`** once its trial take count matches. v9 adds ~100 trades at the same hit rate; in the bad stretch it also trades (and loses) a little more.

## 4bj. League bot: v9 registered, take-count mismatch (2026-10-07)

- v9 (sha256 `d93545740b1797c9...`) uploaded. Run ok, 766 rows, **16 takes** (local: **14**), look-ahead check passed. Train 09-06..10-05, test day 10-06 (same window as the local run). **Trial +7.20**, hit rate 37.5% (6 of 16), buy-all at 5x -483.2. v7 stays ranked (pinned); no `/use v9` yet.
- First mismatch since v4. v1-v8 (no CatBoost) all matched exactly, and a CatBoost import failure would fall back to v8 (4 takes), so CatBoost runs on the bot and is the source.
- Ruled out locally: CatBoost version (1.2.3, 1.2.5, 1.2.7, 1.2.8, 1.2.10 all give 14) and thread count (1/2/4/8/12 threads give bit-identical P). Older stack (`.venv_pd2`: CatBoost 1.2.7, numpy 1.26.4, pandas 2.2.3, LightGBM 4.5.0): **same 14 picks but different tp levels** (tp 3: 1, 4: 7, 5: 3, 7: 3 vs 4: 9, 5: 2, 7: 3), so the model is numerically sensitive at the margin across environments.
- Local EV ranking on 10-06: 8 tokens just above the 0.2 margin (0.222..0.243) and 3 just below (0.189, 0.174, 0.171). For tp 4, dEV ~ 3.7 dP, so dP ~ 0.005 moves a token across.
- **10-06 standings (posted 10-07 15:11 UTC): v7 +1.40, 5 takes (= predicted), 21st.** v7's first ranked day.
- Working hypothesis: CPU-level float differences in CatBoost on the bot's hardware. **Decisive check tomorrow (10-06 labels):** local 14-pick pnl plus the outcomes of 2 of the 3 just-below tokens must equal +7.20. If it does, `/use v9`; if not, investigate before ranking it.

## 4bk. 10-09: v9 check passed; bot/local differences explained (near-ties)

- 10-08 refresh missed (session down); 10-09 refresh pulled (window 09-08..10-07, test 10-08, 719 tokens). Archive has no 09-07..10-06 window file. 10-07 standings row not captured (the page shows only the latest day).
- **v9 trial check on 10-06: passed.** Local 14 picks: **+5.50**, 5 hits. Local picks + `DuTkejFg` (EV 0.171, max_x 5.02, hit at tp 4: +2.70) + one dead just-below token (-1.00) = **+7.20 exactly**, 6 hits of 16 = 37.5%, both as on the bot. Same model; 2 near-threshold tokens crossed 0.2 on the bot.
- **v7 on 10-06: bot +1.40 vs local +4.40.** Rebuilt the 10-06 run from `train_window_2026-09-06_to_10-05.csv` (identical picks to the saved file): `CAXGs7` EV tp 7 = 0.2854, tp 4 = 0.2694 (gap 0.016); max_x 9.75, so tp 7 pays +5.70 and tp 4 +2.70. The bot chose tp 4: exactly the 3.00 gap. Other pick margins: one pick's best EV is 0.2001 (0.0001 over the margin).
- **Conclusion:** bot and local differ whenever a decision sits within numeric noise of a tie (buy threshold or tp choice), for every version; earlier exact matches had no decision that close. Not a logic difference. Local predictions remain valid up to near-tie flips.
- 10-08 standings (posted 10-09 13:02 UTC): **v7 +1.70, 5 takes (= predicted), 13th of 56.**
- Scored (labels to 22:00 of 10-07 for the newest day): 10-05 v7 -1.00 (1 take), v8 +2.81, v9 +0.51; 10-06 v6 +2.70, v7 +4.40 (bot +1.40), v8 +2.40, v9 +5.50 (bot trial +7.20).
- Predictions for test day 10-08: v7 5 takes (= bot), v8 4, v9 8.

## 4bl. What v9 would have scored on past bot days (rebuilt rotations)

Each past rotation rebuilt in a scratch dir (archived train window, or the documented 30-day/2-hour rule where no archive exists; test = all labelled tokens of the day) and run through `solution.py` (v9). Caveat: the bot can flip near-tie decisions (4bk), so each day is an estimate.

| test day | ranked on the bot (actual) | v9 estimate | v9 place in that day's table |
|---|---|---|---|
| 10-03 | v2 -7.00 (30th of 34) | -0.90 (15 takes, 3 hits) | ~20th of 34 |
| 10-04 | v6 -2.00 (33rd of 42) | -1.30 (5 takes, 1 hit) | ~27th of 42 |
| 10-05 | v6 +0.65 (14th of 47) | +0.51 (7 takes) | ~15th |
| 10-06 | v7 +1.40 (21st) | +7.20 (actual bot trial, 16 takes) | table not saved |
| 10-07 | v7 ~-7.00 (local rebuild, 7 takes 0 hits; row not captured) | -7.60 (14 takes, 2 hits) | n/a |
| total | ~-13.95 | ~-2.09 | |

- v9 avoids most of the early losses and gains on 10-06; 10-07 is bad for both. Over 5 days it is roughly flat, mid-table; day leaders score +12 to +55.
- New: `fetch_standings.py` saves each day's full table to `standings/<test day>.md` (the page shows only the latest day). Run daily after the rotation.

## 4bm. 10-11: tape archive re-issued (harmless), v9's first ranked day

- **All 102 day tapes on Kaggle differ in size from our copies** (most by a few KB; 09-20..09-27 by ~7%). Checked 09-20 pool tape: same 298,982 rows, same tokens, same signatures, **every existing column bit-identical**; only two new columns, `signers` (list) and `num_signatures` (1: 94%, 2: 6%). Our features don't use them, so no re-download is needed and backtests stay valid. Not in the data page's changelog. Possible future feature: multi-signer share.
- 10-10 refresh missed (session down); 10-11 refresh pulled: window 09-10..10-09, test 10-10 (546 tokens). Disk **1.4 GB**.
- User: `/use v9` is active. **10-09 standings: dataarthur -8.00, 8 takes, 60th** (saved `standings/2026-10-09.md`). Rebuilt 10-09 rotation (`rebuild_day.py`, labels to 22:00, 620 of the day's tokens): **v9 5 takes, 0 hits, -5.00**; v7 2 takes, -2.00. The bot's 8 / -8.00 fits v9 (3 more buys after 22:00 or near-tie flips, all losses). **10-09 = v9's first ranked day.** Confirm with full labels tomorrow.
- Predictions for test day 10-10: **v9 (ranked) 4 takes** (tp 3: 2, tp 4: 1, tp 5: 1); v7 0.
- New tool `rebuild_day.py <version> <day> <scratch dir>`: rebuilds a past rotation and scores a version on it.

## 4bn. 10-13: v9 ranked days so far

- 10-12 refresh missed (session down); 10-13 refresh pulled (window 09-12..10-11, test 10-12, 658 tokens). Chromium profile deleted (user). Disk 1.1 GB: one more pull fits.
- **10-12 standings: dataarthur -2.00, 2 takes, 54th** (saved). 10-10 and 10-11 rows not captured.
- v9 local: 10-08 -1.30 (8 takes; v7 was ranked, +1.70); **10-09 -7.00** with full labels (7 takes, 0 hits; bot 8 / -8.00: one extra near-tie buy, also a loss); **10-10 +5.10** (4 takes, 3 hits; local prediction file); **10-11 -3.00** (rebuild, labels to 22:00, 3 takes, 0 hits); 10-12 predicted 3 takes (bot 2).
- v9's ranked days so far (bot where known, else local): -8.00, +5.10, -3.00, -2.00 = about -7.9 over 4 days. Inside its backtest range (most days small losses, a few large wins).

## 4bo. Fresh-day re-test: LightGBM capacity on top of v9 (pre-registered 2026-10-13, before running)

As agreed in 4bc. Candidate "v9-cap" = v9 with LightGBM 15 leaves, 600 trees, min_child 80 (40 for k = 7) in `fit_level`, and 15 leaves, 600 trees, min_child 80 in `fit_miss`. ExtraTrees, CatBoost, features, decision unchanged.
Test (`scratch26.py`): **test days 10-04..10-11 only (8 days never used for any decision)**, bot-like folds (30-day cap minus 2 h, window-only wallet tapes and records), labels from all archived windows (10-11 labelled to 22:00). Baseline = `solution.fit_level` / `fit_miss` (v9) recomputed in the same script; first-fold check that the parameterised copy with v9 settings equals `solution.fit_level`.
Rule (as 4bb): adopt (v10) if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0 and pnl is not worse than v9 by more than 20. With 8 days the interval is wide; a pass needs a consistent gain.

## 4bp. Result of 4bo (`scratch26.py`): capacity rejected on fresh days; v9 overconfident at tp 4-7

First-fold check passed (parameterised copy = `solution.fit_level`). Folds sorted by (`mt`, `mint`), so v9's day numbers differ slightly from the rebuilds (near-tie flips).

| level | AUC v9 | AUC v9-cap |
|---|---|---|
| 3 | 0.6522 | 0.6531 |
| 4 | 0.6906 | 0.6918 |
| 5 | 0.7150 | 0.7154 |
| 7 | 0.7338 | 0.7333 |

- Mean per-day AUC gain **+0.0001, 90% [-0.0016, +0.0016]**, 6/8. pnl v9 **-13.4** (67 trades, 3/8 days > 0, hit 19.4%) vs v9-cap **-24.7** (96 trades, hit 17.7%). **Rule failed: rejected for good.** The +80 vs +55 of 4bc was noise, as the rule assumed.
- **v9 on the 8 fresh days: ranking fine (AUC 0.65-0.73) but pnl -13.4.** Calibration of all tokens is good (also the top 5% per level, e.g. level 4: 0.269 predicted vs 0.255 real). The **chosen trades** are overconfident: predicted 0.279 vs realised 0.194 (ratio 0.69). By chosen level: **tp 3: 0.440 vs 0.444 (honest)**; tp 4: 0.317 vs 0.190; tp 5: 0.270 vs 0.188; tp 7: 0.181 vs 0.095. Choosing the level with the best EV favours levels whose P is overestimated (winner's curse across levels), stronger now than in 09-20..10-03 (ratio 0.80 there).
- Candidate directions (not tested; need pre-registration and days not used here): restrict or penalise levels >= 4 (e.g. shrink P_k for k >= 4 toward the base rate, or require a larger margin there), or a level-choice rule that does not take the max over noisy EVs.

## 4bq. Exit-level fixes for the winner's curse (pre-registered 2026-10-13, before running)

Motivation (4bp): chosen trades at tp 4/5/7 hit ~60% of their predicted rate on 10-04..10-11; tp 3 picks are honest. Three decision-layer candidates on top of v9's P and H (models unchanged). Parameters fixed now, no tuning:
- **(a) tp 3 only:** levels = [3], margin 0.2.
- **(b) shrink high levels:** for k >= 4, P'_k = 0.7 * P_k + 0.3 * base_k (base_k = share of the fold's training tokens with max_x >= k); P monotone, EV, margin 0.2 as in v9. (0.7 = the chosen-trade realised/predicted ratio seen so far, 0.69-0.80.)
- **(c) higher margin for high levels:** a level k counts only if EV_k > 0.2 for k = 3 and EV_k > 0.4 for k >= 4; buy the counting level with the largest EV, else skip.

Test (`scratch27.py`): one pass of v9 (`solution.fit_level`, `fit_miss`) over bot-like folds 09-20..10-11 (22 days; 10-11 labelled to 22:00), saving P and H per level; every rule scored on the same predictions. Sets: **old** 09-20..10-03 (14 days, did not motivate the fixes) and **fresh** 10-04..10-11 (8 days, motivated them).
Rule: a candidate qualifies if its pnl beats v9 on **both** sets **and** the 90% day-bootstrap interval of its 22-day pnl difference vs v9 is above 0. Among qualifiers, take the largest 22-day gain. Then confirm on 10-12 onward as those days get labels, before any upload.

## 4br. Result of 4bq (`scratch27.py`): no exit-level fix qualifies

v9 P and H saved for 09-20..10-11 (`cache/oof_v9_PH_0920_1011.parquet`); rules scored on the same predictions.

| rule | trades | hit | pnl old (09-20..10-03) | pnl fresh (10-04..10-11) | pnl all 22 | vs v9, 90% day-bootstrap | days > 0 |
|---|---|---|---|---|---|---|---|
| v9 | 513 | 0.277 | +90.1 | -13.4 | +76.7 | | 10/22 |
| (a) tp 3 only | 323 | 0.372 | +29.3 | -0.5 | +28.8 | -48.0 [-126.7, +19.9] | 8/22 |
| (b) shrink k >= 4 | 350 | 0.357 | +82.1 | +2.9 | +85.0 | +8.3 [-37.2, +49.0] | 12/22 |
| (c) margin 0.4 k >= 4 | 374 | 0.321 | +79.1 | -1.1 | +78.0 | +1.3 [-38.9, +38.8] | 11/22 |

- **Rule: none qualifies** ((b) and (c) lose to v9 on the old set; all intervals include 0). v9 stays.
- (a) gives up the big days (09-23: -1.7 vs +34.7). (b) cuts the fresh-day losses (-13.4 → +2.9) and costs 8 on the old big days; it is ahead over all 22 days, but the fresh days motivated it, so that is not evidence.
- Next (proposed): pre-register (b) vs v9 on **10-12 onward** (never looked at), 5-7 days; adopt as v10 if it beats v9 there with the same interval rule.

## 4bs. Fresh-day confirmation plan (pre-registered 2026-10-13 19:00 UTC, before any 10-12+ label is seen)

Confirmation set = test days **10-12 onward** (no label of these days has been looked at). Each candidate is scored on the same v9 predictions as v9 (bot-like folds). Candidates enter this plan only if registered here before the set's labels arrive; tonight's exploration may add more, each with a written rule.
- **C1 = (b) shrink k >= 4** (4bq, unchanged parameters). Adopt as v10 if, over the confirmation days (at least 5), its pnl beats v9 and the 90% day-bootstrap interval of the difference is above 0; if the interval includes 0 but pnl is ahead on at least 4 of the days where they differ, report as "promising" and extend the set.

## 4bt. Launch-metadata features (pre-registered 2026-10-13 19:20 UTC, before running)

New information source: unused columns of `pumpfun_token_creation.csv` (all labelled tokens have a row), fixed now without looking at labels:
- `l_url_ipfs` (metadata on ipfs.io = standard pump.fun UI), `l_url_code` (0-7 = ipfs.io, metadata.j7tracker.io, meta.uxento.io, m.rapidlaunch.io, usepaid.app, pump.mypinata.cloud, md.sdfgsdfsdf.uk, www.agencypad.fun; 8 other; 9 none): which launch tool.
- `l_gas_used`, `l_n_instr` (amount_of_instructions), `l_lookup_r`, `l_lookup_w`, `l_creation_ix`, `l_cashback`, `l_token2022`.
- From `bundle_structure`: `l_gp_max` (largest gas price GP), `l_tip_sum` (sum of T: transfer amounts, lamports), `l_n_tx` (transactions in the launch bundle).
- Narrative: `l_sym_mig24h`, `l_name_mig24h` = number of other tokens with the same symbol / name (upper-case, stripped) that **migrated** in [mt_i - 24 h, mt_i - 60 s] (migration times from `pfamm_migrations.csv`; counting by creation time would leak future migrations); `l_sym_len`, `l_name_len`.
Test (`scratch28.py`): bot-like folds 09-20..10-11 exactly as `scratch27.py`; baseline = cached v9 P/H (`cache/oof_v9_PH_0920_1011.parquet`, first-fold reproduction check); candidate = v9 + these 17 features.
Rule: candidate C2 if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0 and pnl is not worse than v9 by more than 20 over the 22 days. C2 then goes to the fresh-day confirmation of 4bs (10-12 onward) with the 4bs rule; only that decides v10.

## 4bu. Exploration (not a test): robustness of the shrink weight

On the cached v9 P/H (22 days; these days are not a fair test of anything shrink-related). Shrink P_k, k >= 4, toward base with weight w (1.0 = v9):

| w | trades | old (09-20..10-03) | fresh (10-04..10-11) | all |
|---|---|---|---|---|
| 1.0 | 513 | +90.1 | -13.4 | +76.7 |
| 0.9 | 429 | +79.3 | +0.3 | +79.6 |
| 0.8 | 378 | +77.6 | +3.6 | +81.2 |
| 0.7 | 350 | +82.1 | +2.9 | +85.0 |
| 0.6 | 330 | +54.0 | +4.2 | +58.2 |
| 0.5 | 326 | +44.5 | +5.2 | +49.7 |

- A plateau for w = 0.7-0.9 (fresh about 0 to +4, old 78-82); below 0.6 the big days are lost. Graded weights (stronger for tp 7) were worse (+44 to +66 all). Supports keeping C1 at the pre-registered w = 0.7; no parameter change.

## 4bv. Result of 4bt (`scratch28.py`): launch metadata not adopted

Cached v9 reproduced on the first fold. Features sensible (24% non-ipfs launch tools; tips and gas prices span orders of magnitude; copycat counts median 0, max 32).

| level | AUC v9 | AUC + launch |
|---|---|---|
| 3 | 0.6707 | 0.6718 |
| 4 | 0.6812 | 0.6792 |
| 5 | 0.6965 | 0.6959 |
| 7 | 0.7174 | 0.7196 |

- Mean per-day AUC gain **+0.0007, 90% [-0.0016, +0.0029]**, 14/22 days. pnl: v9 old +90.1 / fresh -13.4 / all +76.7; + launch old +72.1 / fresh +8.8 / all +80.9, 13/22 days > 0.
- **Rule failed (interval includes 0): not a candidate.** Weak signal at most; the launch-tool/tip information is largely already reflected in curve and bundle features.

## 4bw. More weight / capacity for CatBoost (pre-registered 2026-10-13 19:45 UTC, before running)

CatBoost gave the largest reliable gain (4be). One pass over the bot-like folds 09-20..10-11 (as `scratch27.py`) stores per level the components: LightGBM (10 seeds, as v9), ExtraTrees (1000, as v9), CatBoost seed 0 (as v9), CatBoost seeds 1 and 2 (same parameters), CatBoost-L (1500 iterations, lr 0.03, depth 6, seed 0). `fit_miss` = cached v9 H. First check: (LGB + ET + CB0)/3 equals the cached v9 P.
Candidates (P blends; decision as v9):
- **K1** CatBoost weight 1/2: 0.25 LGB + 0.25 ET + 0.5 CB0.
- **K2** CatBoost 3 seeds: (LGB + ET + mean(CB0, CB1, CB2)) / 3.
- **K3** CatBoost-L: (LGB + ET + CB-L) / 3.
Rule (per candidate, vs v9 on the 22 days): candidate for the fresh confirmation (4bs) if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3, 4, 5, 7 is above 0 and pnl is not worse by more than 20. If several qualify, the one with the largest AUC gain.

## 4bx. Result of 4bw (`scratch29.py`): no CatBoost blend qualifies

Components reproduce the cached v9 P exactly.

| blend | AUC gain vs v9 [90%] | days + | trades | old | fresh | all |
|---|---|---|---|---|---|---|
| v9 (equal thirds) | | | 513 | +90.1 | -13.4 | +76.7 |
| K1 CatBoost weight 1/2 | +0.0004 [-0.0001, +0.0009] | 14/22 | 617 | +77.7 | -14.2 | +63.5 |
| K2 CatBoost 3 seeds | -0.0001 [-0.0006, +0.0004] | 12/22 | 501 | +76.7 | -10.6 | +66.1 |
| K3 CatBoost-L (1500 it) | -0.0006 [-0.0017, +0.0005] | 9/22 | 555 | +50.7 | +8.9 | +59.6 |

- Single families (pooled AUC, tp 3/4/5/7): LightGBM .668/.677/.690/.708, ExtraTrees .663/.673/.689/.708, CatBoost .665/.679/.692/.721; the equal blend is better than each and no reweighting beats it. **None qualifies.**
- Tonight's conclusion (4bt, 4bv, 4bw, 4bx): the model side looks saturated with the current information (launch metadata, CatBoost variants, LightGBM capacity all failed). The open lever is the decision layer: C1 (shrink k >= 4) goes to the fresh confirmation (4bs), scored by `confirm_fresh.py` from 10-12 on.

## 4by. Seller track records (pre-registered 2026-10-13, before running)

New per-token features from first-minute **pool sells** (ts_rel 0..60, direction normalised as for buys): sell participation (token, wallet, SOL sold), scored with the same combined pool+curve records as v9 (one-hour rule; test day as of start - 3600):
- `sw_rep_mean` (SOL-weighted mean record of first-minute sellers), `sw_smart_share` (share of sold SOL from wallets with >= 5 resolved tokens and record >= 0.25), `sw_cold_share` (record <= 0.08), plus `sw_sell_share_known` (share of sold SOL from wallets with >= 1 resolved token).
Test (`scratch30.py`): bot-like folds 09-20..10-11 as `scratch28.py`; baseline = cached v9 P/H (first-fold reproduction check); candidate = v9 + 4 features.
Rule: candidate C3 if the 90% day-bootstrap interval of the mean per-day AUC gain is above 0 and pnl not worse by more than 20; C3 then needs the 4bs fresh confirmation.

## 4bz. Result of 4by (`scratch30.py`): seller records rejected

2.80M first-minute seller pairs; cached v9 reproduced on the first fold. AUC tp 3/4/5/7: v9 .6707/.6812/.6965/.7174 vs + sellers .6717/.6809/.6951/.7154. Mean per-day AUC gain **-0.0009, 90% [-0.0024, +0.0006]**, 10/22. pnl +73.4 vs +76.7 (old +93.0, fresh -19.6). **Rejected.** First-minute sell flow is already reflected by the pool features (net flow, sell share, curve-buyer selling).

## 4ca. Exploration (not a test): adaptive per-level shrink

Scale P_k by the realised/predicted hit ratio of v9's chosen trades at level k over the previous N days (clipped to [0.4, 1]; levels with < 5 trades unscaled), cached v9 P/H, days 09-27..10-11. v9 -13.3 (241 trades). Adaptive: N = 5/7/10, all levels or k >= 4: -9.5 to -19.0 (20-138 trades). The fixed shrink (b) on the same days: about +6.8. Adaptive reacts late and over-cuts; not registered.

## 4cb. v10 = v9 + shrink k >= 4, shipped for practice before the fresh confirmation completes (user decision, 2026-10-14)

- User: waiting for 5+ fresh days is too slow. Rationale for shipping now: days before the 30 Nov freeze do not count for prizes, so running v10 on the bot costs nothing and adds real evidence daily; the confirmation (4bs, `confirm_fresh.py`) continues and decides which version is ranked at the freeze.
- v10: in `expected_profit`, P_k for k >= 4 = 0.7 P_k + 0.3 base_k (base_k = training share with max_x >= k), before the monotone step. Reproduces rule (b) exactly on the cached 22 days (350 trades, +85.0; v9 513, +76.7).
- Notebook run on the 10-13 data (test day 10-12, the bot's current test day): 160 s, valid, static scan clean, **2 takes** (tp 3: 1, tp 7: 1); v9 on the same day 3 (adds a tp 4). sha256 `22559d34e86006af...`. v9 kept in `versions/`.
- **Prediction for the bot's trial: 2 takes** (if the bot is still on test day 10-12). Uploaded on 10-14, v10 counts from test day 10-15 after `/use v10` (or `/use latest`).

## 4cc. v10 registered; re-issued tapes contain new rows (2026-10-14)

- **v10 registered:** run ok, 658 rows, **1 take** (local prediction 2), look-ahead check passed, test day 10-12, **trial -1.00**. Ranked stays v9 (pinned). Local v10 picks on 10-12: `DxntSNPA` tp 7 (EV 0.464) and `373DCoHs` tp 3 (EV 0.248, 0.048 above the margin: more than the usual near-tie noise). v9 on the same day: bot 2 takes vs local 3.
- **Cause found: the tapes re-issued on Kaggle (4bm) also changed rows for some days.** 10-02 pool tape: 21 first-minute trades on 9 of 724 tokens exist only in the new file (consistent with the 10-01 changelog "several swaps in one transaction are all kept"). 10-05 curve tape: 46 new rows (wash trades on one token two weeks before migration) and a new column `is_post_trade` (all 0). The 09-20 pool tape checked in 4bm was identical, so the change is day-specific. The bot reads the new tapes; our local copies were stale, so local and bot features differ for a few tokens a day. (4bm's "existing columns identical" holds for 09-20 only.)
- Fix: `pull_day.sh` now re-fetches every tape inside the window whose size differs from Kaggle's (replacing in place). Re-fetch started 10-14 (`runs/pull_reissue.log`). Then re-run v10 on 10-12 to check that the local take count becomes 1.
- Experiments 4am-4ca used the stale tapes; the differences are a few tokens per day and affect both arms alike, so their conclusions stand, but exact numbers would shift slightly.

## 4cd. Re-fetched tapes reproduce the bot; 10-14 refresh; 10-13 bot row (2026-10-15)

- Re-fetch of re-issued tapes (4cc) finished. **v10 re-run on test day 10-12 with the new tapes: 1 take (tp 7), as the bot** (stale tapes gave 2). Stale-tape cause confirmed. `runs/sub_v10_2026-10-12.csv` replaced by the re-fetched run (old one kept as `_staletapes.csv`).
- 10-14 refresh pulled 10-15 ~08:05 UTC (Kaggle file 10-14 09:14 UTC): window 09-13..10-12, test 10-13 (650 tokens). Tapes 10-07 and 10-08 (curve) re-issued again and re-fetched. Disk 6.0 GB free.
- Predictions for 10-13: v9 13 takes (tp 4: 1, tp 5: 2, tp 7: 10); v10 2 takes (tp 7: 2, both also in v9).
- **10-13 standings: dataarthur (v9) -7.49, 13 takes (matches the prediction exactly), 50th of 82.** Day top +9.01, median about -5.4.
- 10-13 is the first day where v9 and v10 differ a lot (11 tp 4-7 picks dropped by the shrink); scored after the 10-15 refresh (labels to 22:00), complete after the 10-16 refresh. No fresh day complete yet for `confirm_fresh.py`.

## 4ce. Public notebooks, discussions and competition pages, second review (2026-10-15)

Sources: all 33 public notebooks (24 new or updated since 4z, in `public_nbs/*.new`), the 4 forum threads and every competition page (`public_disc/`, not committed). Forum: nothing technical (download bug, prize payout in SOL/USDC, prizes ranked by the organisers' 14-day table, final notebooks published after 30 Nov). User confirmed `/use v10` sent on 10-15.

**New information source (most important):** `train_archive.csv` (changelog 2026-10-14): `mint, mt, max_x, final_x` for every token from 08-21 to the window start, growing daily. Data page: "The daily rotation does not read it; **if your notebook wants it in training, it has to load it explicitly.** The 30-day window and two-hour gap are unchanged." So a bot run may train on 45-55 days instead of 30. Open question: whether the bot mounts the day tapes before the window (needed to build features for archive tokens). The tape "starts on 08-21 and only grows" and Kaggle lists all 108 tape files; the 4z mismatch that suggested otherwise may have come from stale local tapes (4cc).

**Decision-layer ideas seen (not yet tested by us):**
- kozykappa: per-token **ensemble-disagreement penalty** `EV - u * std(P) * (k - 1.3)`; a **P3 gate** (no buy at any level if P(3x) < p3_min); a **log-tp penalty** `- c * log(k/3)`; one logistic calibrator over (logit p, log t, product) giving P for any tp (fine grid); also a per-day top-k cap (test-day ranking: not allowed for us).
- chaitanyajamble (most-voted after Avik): **shrink P toward the base rate with weight 0.15-0.25**, the same as v10 (independent support for the direction).
- grit77: per-level EV bias = mean(realised payoff - predicted EV) on 9 inner walk-forward days, shrunk n/(n+500), capped at 0; levels 3, 5, 7.5, 10, 15, 20, margin 0.25 (close to our rejected adaptive shrink 4ca).
- Artem / grit77: direct payoff regression (CatBoost MultiRMSE, targets clipped to [-1, 30]) blended with structural EV (direct alone was rejected by us).

**Features seen that we do not have:** failed curve attempts by timing and gas (`failed_recent60`, `failed_gas`, `failed_buyshare`), `pfamm_migrations` fields (`sol_amount`, fee, tx index; `depth_vs_migration`), the new tape columns `signers` / `num_signatures` (multi-signer share) and `is_post_trade`. Everything else overlaps ours or was rejected (launch metadata 4bv, creator history, calendar, market temperature).

Organisers' notes on the Description page agree with our findings: "exclusion beats selection", "flow beats price", "depth is the enemy" (few trades a day), "do not believe a comparison smaller than the seed spread".

## 4cf. Longer training window via `train_archive.csv` (pre-registered 2026-10-15 09:40 UTC, before running)

Idea (4ce): the bot mounts `train_archive.csv`, so the notebook may train on more than 30 days. Locally, labelled days with tapes start 08-31 (the 08-21..08-30 tapes were deleted; re-fetching them is 3.2 GB with 5.4 GB free, so not now). The direct test therefore has short extensions; a dose-response arm adds power.

Script `scratch31.py`. Bot-like folds on test days 09-20..10-11 (22 days), re-fetched tapes. In every arm the labels, the wallet tapes and the track records cover the same window [lo, test day] (training rows up to start - 2 h), exactly as `solution.py` would with that window. Model and decision = v10 (shrink 0.7 for k >= 4, margin 0.2).
- **W20:** lo = test day - 20 days.
- **W30:** lo = test day - 30 days (= v10 on the bot).
- **WL:** lo = max(08-31, test day - 60 days). Differs from W30 only on 10-01..10-11 (1 to 11 extra days, 3% to 37% more rows).

Rules (signal metric = mean per-day AUC gain over levels 3/4/5/7, 90% day-bootstrap; pnl under the v10 rule):
1. **Dose-response:** W30 vs W20 on all 22 days. "More data helps" if the interval is above 0.
2. **Direct:** WL vs W30 on 10-01..10-11 (11 days). **C3 (= v10 + archive labels, window up to 60 days) qualifies for the fresh confirmation** if (a) the WL interval is above 0 and pnl is not worse by more than 10; or (b) rule 1 holds and the WL point gain is > 0 and pnl not worse by more than 10.
3. Otherwise the idea is rejected for now; it may be re-tested only on fresh days (10-12 onward), where the extension is 12+ days.
4. A qualifying C3 is scored on fresh days 10-12 onward against v10 with the 4bs rule (>= 5 fresh days, 90% interval of the pnl difference above 0, or the signal metric above 0); only that decides an upload. Before any upload: check that the notebook only uses archive days whose tapes are mounted (the bot may lack tapes before the window; the trial take count tells).

## 4cg. Result of 4cf (`scratch31.py`): longer training helps; C3 qualifies for the fresh confirmation

55 folds, ~80 min, re-fetched tapes, cache `cache/window/`.

| comparison | days | mean per-day AUC gain, 90% | days with gain | pnl (v10 rule) | pnl difference, 90% |
|---|---|---|---|---|---|
| Rule 1: W30 vs W20 | 22 (09-20..10-11) | **+0.0030 [+0.0003, +0.0056]** | 15/22 | W20 +59.1 (359 trades), W30 +90.0 (348) | +30.9 [+7.0, +53.8] |
| Rule 2: WL vs W30 | 11 (10-01..10-11) | **+0.0047 [+0.0018, +0.0078]** | 9/11 | W30 +5.3 (39), WL +9.2 (25) | +3.9 [-12.3, +18.1] |

- Per level, WL vs W30: tp 3 0.6549 -> 0.6573, tp 4 0.6871 -> 0.6908, tp 5 0.7100 -> 0.7174, tp 7 0.7350 -> 0.7404. The gain grows with the level, as expected where positives are scarce. Rule 1 per level: tp 7 +0.0135, tp 3 -0.0021.
- Note: on 09-20 W20 and W30 are the same window (both clipped to 08-31), so one of the 22 days adds an exact 0; the registered result stands and is slightly conservative.
- WL has only 3%-37% more rows than W30 here (20,608 vs 17,632 on average); the bot would have up to 60 days.
- **Verdict:** rule 2(a) holds (interval above 0, pnl not worse), and rule 1 holds too. **C3 (v10 + archive labels) goes to the fresh confirmation** (4cf rule 4). Not adopted yet.
- Open choice for C3's cap: up to 60 days as registered, or 45. With 45, every test day from 10-15 on has its window start at or after 08-31, so local runs use exactly the bot's tapes and the trial take count can be checked; 60 needs the 08-21..08-30 tapes (3.2 GB) to reproduce the bot before 10-30. Tested range locally: up to 41 days.

## 4ch. 10-15 refresh; 10-13 scored; tapes re-issued again (2026-10-15)

- Refresh (Kaggle 12:07 UTC) pulled 12:20 UTC: window 09-14..10-13, test 10-14 (572 tokens). **13 more tapes re-issued (09-27..10-07)**, re-fetched. Every file on Kaggle carries the refresh timestamp, so only the size shows a change. Disk 5.1 GB.
- 10-13 with labels to 22:00 (saved picks, made on the 10-14 refresh tapes): v9 13 takes (12 labelled), 2 wins (CTt9 tp 7 +5.70; AXXU held at 4.2x +2.92), **-1.38**; v10 2 takes, 0 hits, **-2.00**.
- **Bot v9 on 10-13: -7.49**, which the saved picks cannot produce (one unlabelled pick costs at most -1). Rebuilding v9 on 10-13 with today's tapes: 12 takes on the labelled tokens, **CTt9 and HVRk dropped, 6x5f (tp 7) and Fh8m (tp 4) added, -8.08**; one late pick of about +0.6 among the 53 unlabelled tokens would give the bot's -7.49. So the bot ran on tape versions we received only today. Same take count, different picks. Lesson: a matching take count does not prove matching picks while Kaggle keeps re-issuing tapes; score versions on rebuilds with the latest tapes, not on saved picks.
- 4cf/4cg ran on tapes since re-issued for 09-27..10-07; both arms alike, conclusion unaffected.
- Prediction for the bot on 10-14 (v9 still ranked): **4 takes** (tp 4: 1, tp 5: 2, tp 7: 1); v10 on the same day 1 (tp 5).

## 4ci. Routine 10-16; C3 built as v11 (45 days); first fresh-day numbers (2026-10-16)

- User decision: cap C3 at **45 days** (from test day 10-15 on, the window starts at or after 08-31, so local runs use the same tapes as the bot).
- Refresh 10-16 (Kaggle 09:46 UTC) pulled 17:10 UTC: window 09-15..10-14, test 10-15 (504 tokens); no re-issued tapes. `pull_day.sh` now also fetches `train_archive.csv` (13,281 tokens, 08-21..09-14; labels identical to our archived ones where they overlap). Disk 4.2 GB.
- **Standings 10-15 (v10's first ranked day): +0.00, 0 takes, 31st of 89** (top +18.20). Local v10 takes 2 at tp 3 with EV 0.217 and 0.216, both within 0.02 of the 0.2 margin: near-ties (4bk), consistent with the bot's 0. The 10-14 table was replaced before it was saved.
- 10-14 with labels to 22:00: v9 4 takes, 0 hits, -4.00; v10 1 take, -1.00.
- **v11 = v10 + `train_archive.csv`, `WINDOW_DAYS = 45`** (`solution_v11.py` / `solution_v11.ipynb`, sha256 `5bc8f4e7a2eb58b8...`): `load()` appends archive labels, keeps days >= test day - 45 whose two tapes are mounted; wallet tapes and records follow the training window. Notebook executed (220 s), equals the script run, static scan clean. `build_nb.py` now takes a source and output name. `rebuild_day.py` now writes a `train_archive.csv` (labels before the window), so any version can be rebuilt on a past day.
- **Fresh days, rebuilt with the latest tapes:**

| day | v9 (confirm_fresh) | v10 / C1 | v11 |
|---|---|---|---|
| 10-12 | -3.00 | -1.00 (1 take) | -1.00 (1 take, 42 training days locally) |
| 10-13 | -6.08 | -1.00 (C1 on v9 components) / -2.00 (v10 rebuild) | -2.00 (2 takes, 43 days) |
| 10-14 (to 22:00) | | -1.00 (1 take) | +0.00 (0 takes, 44 days) |

  C1 vs v9 on the 2 complete fresh days: +7.08 [+4.00, +10.17], ahead on 2/2 (needs >= 5 days). v11 vs v10: same picks on 10-12/10-13, v11 skips v10's losing pick on 10-14; far too early. Locally v11 lacks 08-28..08-30 for 10-12..10-14 (the bot would have them).
- v11 on the bot's current test day 10-15: **1 take** (tp 3, `3EC7gRDG`, EV 0.206, 0.006 above the margin: near-tie, so 0 is as likely on the bot). v10 2 (near-ties), v9 5 (tp 4: 5).

## 4cj. Exploration (not a test): disagreement penalty and P3 gate; standings in perspective (2026-10-16)

- User: "we r down to 30th place". The 10-15 place (31st) was a 0-take day. Over the 5 saved standings days (10-08, 10-09, 10-12, 10-13, 10-15), among the 53 entrants present on all of them, we are **40th, -15.79** (median -6.03, best +13.03); -15.49 of it comes from v9's 10-09 and 10-13. Top entrants take 2-24 trades a day and lose little on bad days (10-13: best ones -0.4 to -3.7 vs our -7.49). Three top entries have identical results (same public notebook).
- `scratch32.py`, cached v9 components 09-20..10-11, on top of v10's rule. v10: 350 trades, +85.0 (tp 3 +29.0, tp 4 +3.0, tp 5 +16.2, tp 7 +36.8).
  - A, disagreement penalty `EV - u * std(lgb, et, cb) * (k - 1.3)`: u 0.5 +45.5, u 1 +27.3, u 2 +27.2. It removes the tp 7 trades, which carry the profit. Rejected.
  - B, P3 gate (no buy if P3 < g): g 0.25 +86.0, 0.30 +88.0, 0.35 +74.6, 0.40 +71.0. Noise. Rejected.
- v10 earned +82.1 on 09-20..10-03 and only +2.9 on 10-04..10-11. Reach rates by week: 09-21 week was hot (3x 19.3%, 7x 5.2%, mean held outcome -0.41); October is normal (3x 15-18%, 7x 3.1-3.5%). v9's AUC by week holds (10-05 week: tp 3 0.650, tp 5 0.702, tp 7 0.718), lower at tp 3. Much of the September profit was a hot week, not lost skill.

## 4ck. New tape columns: multi-signer, tips, priority fees, failed-attempt timing, migration amount (pre-registered 2026-10-16 18:11 UTC, before running)

Idea (4ce): information in columns we have never used. 13 features ("N"), all from rows at or before migration + 60 s of the token itself (no cross-token statistics):
- Pool, first 60 s: `n_p_multisig` = share of trades with `num_signatures >= 2`; `n_p_gas_buy` = log1p median `provided_gas_fee` of buys.
- Curve, executed (`failed == 0`, `ts_rel <= 0`): `n_c_multisig` (share of trades with >= 2 signatures); `n_c_tip` (share of buys with `tip_index >= 0`, i.e. a Jito tip); `n_c_gas_last60` (log1p median `provided_gas_fee` of buys in the last 60 s before migration).
- Curve, failed attempts (`failed != 0`, `ts_rel <= 0`): `n_f_last60` (log1p count in the last 60 s), `n_f_last60_frac` (share of failed attempts in the last 60 s), `n_f_buy_share`, `n_f_nwallet` (log1p distinct wallets), `n_f_gas` (log1p median `provided_gas_fee`), `n_f_tip` (share with a tip).
- Migration (`pfamm_migrations.csv`, the token's own row): `n_m_sol` (`sol_amount` / 1e9), `n_m_fee` (`pool_migration_fee` / 1e9).

Script `scratch33.py`: bot-like folds 09-20..10-11 (22 days), 30-day window, latest tapes; both arms recomputed in the same script (v10 features vs v10 + N), v10 model and decision.
Rule (as 4bt): N qualifies for the fresh confirmation if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3/4/5/7 is above 0 **and** pnl (v10 rule) is not worse by more than 20. Otherwise rejected.

## 4cl. H2O AutoML as a fourth model family (pre-registered 2026-10-16 19:02 UTC, before running)

User request ("try h2o automl"). H2O is in the Kaggle image (the user's past Kaggle notebooks import it without installing), so the bot can run it; locally `h2o` 3.46.0.12 with Java 17.
- Per level k in 3/4/5/7, per fold: `H2OAutoML(max_models=8, nfolds=3, seed=1, exclude_algos=['DeepLearning'], sort_metric='AUC')`, no time limit (H2O is reproducible only with `max_models` and without DeepLearning); binary target `max_x >= k` on v10's 79 features; P from the leader model.
- Arms on the same folds as 4ck (`scratch33.py` cache `cache/newcols/base_*`, 09-20..10-11, 30-day window, latest tapes): **v10** (P = mean of LightGBM, ExtraTrees, CatBoost) vs **v10 + H2O** (P = mean of the four, i.e. (3 P_v10 + P_h2o) / 4). H2O alone is reported but not a candidate. Miss model H and the decision rule are v10's.
- Script `scratch34.py`. Rule (as 4bi for CatBoost): v10 + H2O qualifies for the fresh confirmation if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3/4/5/7 is above 0 **and** pnl (v10 rule) is not worse by more than 20. Run-time cost on the bot is recorded.

## 4cm. Result of 4ck (`scratch33.py`): new tape columns not adopted (near miss)

- First run crashed: local pool tapes 08-31..09-11 were old copies without `num_signatures` (`pull_day.sh` only refreshes window days). All 24 tapes 08-31..09-11 (pool and curve) re-fetched from Kaggle in place (disk unchanged); the feature cache from the stale tapes deleted. v11's 10-15 prediction re-run on the fresh tapes: identical EVs (1 take, EV 0.206).
- Result (22 days, both arms in one script, latest tapes):

| | tp 3 | tp 4 | tp 5 | tp 7 |
|---|---|---|---|---|
| v10 mean per-day AUC | 0.6713 | 0.6857 | 0.7011 | 0.7236 |
| v10 + N | 0.6740 | 0.6867 | 0.7013 | 0.7237 |

  Mean per-day AUC gain **+0.0010 [-0.0007, +0.0026]**, 12/22 days. Pnl (v10 rule): v10 +93.2 (341 trades), v10 + N +106.9 (355); difference +13.7 [-10.5, +41.2].
- **Verdict: rejected** (interval includes 0; pnl alone does not count). Near miss, mostly at tp 3; may be re-tested only on fresh days (10-12 onward). `n_m_fee` is constant (0.015) and `n_m_sol` nearly so (median 84.99): no information there.
- Baseline note: v10 on these 22 days with the latest tapes gives +93.2 (earlier cached +85.0 on older tapes).

## 4cn. Routine 10-17; `ranking_history.csv` and `/takes`; bot vs local check; every version placed in the real standings (2026-10-17/18)

- Refresh 10-17 (Kaggle 15:56 UTC) pulled 18:55 UTC: window 09-16..10-15, test 10-16 (527 tokens); no re-issued tapes. Disk 2.8 GB.
- **Standings 10-16: v10 +0.00, 0 takes, 37th of 92** (34 positive, 14 zero, 44 negative). Local v10 on the same input takes 1 (tp 3, `edWxH37c`, EV 0.228).
- 10-15 with labels to 22:00: v9 5 takes -1.57; v10 saved picks 2 takes +0.70; v11 1 take +1.70. `confirm_fresh.py` (10-12..10-14 complete): C1 vs v9 **+10.08 [+7.00, +13.17]**, ahead 3/3 (needs >= 5).
- Predictions for test day 10-16: v9 3 takes (tp 4/5/7), v10 1 (tp 3), v11 1 (same token).
- **New on the competition pages (added ~10-15):** (1) `ranking_history.csv` in the data = the standings table for every test day, one day behind the page (fills the days we missed: 10-07 v7 -6.00, 10-10 v9 +6.10, 10-11 v9 +2.70, 10-14 v9 -4.00); (2) bot command `/takes YYYY-MM-DD` returns the exact `submission.csv` scored that day (`/chart` draws it). Bot environment per the pages: Kaggle CPU image pinned at `v170` (4 CPUs, 31 GB, 1 h); its requirements include catboost (and h2o).
- **Bot vs local, token level** (`bot_vs_local.py`; `/takes` in `data/bot_takes/`, not committed). Hypothesis "CatBoost not running on the bot" (no-CatBoost rebuilds matched 10-15/10-16 with 0 takes and 10-11's two tokens): **rejected**. With CatBoost, local matches the bot on the v9 days: 10-09 5 of the bot's 8, 10-11 2/2, 10-13 11/13 (10 same tp), 10-14 4/4 (3 same tp); without CatBoost local takes 0-3 per day (10-10: 0 vs the bot's 4; 10-13: 3 vs 13). Dropping a family just lowers EVs, so it "matched" on the 0-take days. The remaining differences are edge tokens (EV within ~0.03 of 0.2, or close tp levels) plus tapes re-issued after the bot's run; they go both ways (10-09 the bot took 3 more, 10-15/16 fewer). `rebuild_day.py` gained `NOCB=1` for this check.
- **Every kept version rebuilt on every standings day 10-04..10-15** (`allver.sh`, `place_versions.py`; latest tapes, archived training window when we have it), placed among the real entrants of that day:

| version | 12-day pnl | place among the 41 entrants present on all 12 days (+ us) |
|---|---|---|
| v6 | -12.28 | 28th |
| v7 | -7.99 | 25th |
| v8 | -4.26 | 18th |
| v9 | -25.25 | 35th |
| v10 | +3.60 | 12th |
| v11 | +3.20 | 12th |
| actual bot record (v6/v7/v9/v10) | -16.94 | 30th |

  Best of the 41: +101.61, median -6.62. Over all days in the history the leader `quantative` has +132.88 in 17 days. Per day v10 places 8th-52nd; v9's losses on 10-07..10-14 (13-take days) explain most of our deficit. v10 and v11 are close (same picks most days); neither is near the top.

## 4co. Result of 4cl (`scratch34.py`): H2O AutoML rejected (2026-10-17)

- 22 folds 09-20..10-11 (run stopped once by the host for low memory after 19 days; resumed from the per-day cache with `max_mem_size` 4G). Leader at every level and day: StackedEnsemble.
- Mean per-day AUC (v10 / v10 + H2O / H2O alone): tp 3 0.6713 / 0.6721 / 0.6678; tp 4 0.6857 / 0.6859 / 0.6801; tp 5 0.7011 / 0.7014 / 0.6952; tp 7 0.7236 / 0.7214 / 0.7075.
- **v10 + H2O vs v10: AUC gain -0.0002, 90% [-0.0012, +0.0007]**, 10/22 days. Pnl (v10 rule) +92.4 vs +93.2, difference -0.8 [-20.7, +19.5].
- **Rule failed: not adopted.** H2O alone is weaker than v10 at every level; as a fourth member it adds nothing. Cost would also be large: 94-316 s per fold for four AutoML runs (vs ~160 s for all of v10).

## 4cp. Ensembling the existing model outputs: logit mean, all members, walk-forward stacking, bagged ridge-logistic (pre-registered 2026-10-18 03:30 UTC, before running)

User request ("try some complex ensembling, bagging ridge ... or ensembling existing model results"). All arms change only P; the decision layer is v10's (shrink P_k for k >= 4 by 0.3 toward base_k, non-increasing in k, miss model H, EV > 0.2).
- Inputs (per token, out-of-fold, 09-20..10-11, 22 bot-like folds): `cache/oof_components_0920_1011.parquet` (lgb = 10 LightGBM seeds, et = ExtraTrees, cb0/cb1/cb2 = CatBoost seeds 0/1/2, cbL = CatBoost 1500 it), `cache/oof_v9_PH_0920_1011.parquet` (H, base), `cache/h2o/` (H2O leader, 4co), and a new family **ridge** = bagged L2 logistic regression (25 bags: bootstrap rows, 70% of columns; signed-log inputs, training-median fill, standardized; C = 0.1) fitted per fold on the v10 features (`scratch33` folds, latest tapes), cached in `cache/ridge/`.
- Arms:
  - **B0** v10: P = mean(lgb, et, cb0).
  - **E1** logit mean of (lgb, et, cb0).
  - **E2** equal mean of all members: lgb, et, cb0, cb1, cb2, cbL, h2o.
  - **E3** (lgb, et, cb0, ridge) equal mean (ridge as fourth family).
  - **E4** walk-forward stacker per level: logistic regression (C = 1) on the logits of lgb, et, cb0, h2o, ridge, fitted on every earlier fold's out-of-fold tokens with mt <= test-day start - 7200.
  - **E5** cross-level stacker: as E4 but each level's stacker sees all four levels' logits of the five members (20 inputs).
- Evaluation days **09-27..10-11** (15 days; 09-20..09-26 only warm up the stackers); all arms scored on the same tokens.
- Rule (as 4bi/4cl): an arm qualifies for the fresh-day confirmation (10-12 onward) if the 90% day-bootstrap interval of its mean per-day AUC gain over levels 3/4/5/7 vs B0 is above 0 **and** its pnl is not worse than B0's by more than 20. Six arms are tested, so at most one goes forward (largest AUC gain among those that qualify), and a qualifier is only a candidate until the fresh days confirm it.
- Script `scratch35.py`.

## 4cq. Result of 4cp (`scratch35.py`): only the logit mean qualifies, by a hair (2026-10-18)

Member AUCs over 09-20..10-11 (pooled): lgb 0.668/0.677/0.690/0.708, et 0.663/0.673/0.689/0.708, cb0 0.665/0.679/0.692/0.721, cb1/cb2/cbL similar or lower, h2o 0.667/0.677/0.691/0.704, **ridge 0.649/0.659/0.672/0.686** (weakest). Evaluation 09-27..10-11 (15 days, 10,441 tokens), v10's decision layer:

| arm | mean per-day AUC 3/4/5/7 | trades | pnl | AUC gain vs B0 [90%] | pnl diff [90%] |
|---|---|---|---|---|---|
| B0 v10 | 0.6609 / 0.6883 / 0.7139 / 0.7403 | 133 | +6.8 | | |
| E1 logit mean | 0.6608 / 0.6888 / 0.7145 / 0.7413 | 125 | +2.7 | **+0.0005 [+0.0002, +0.0008]** (12/15) | -4.1 [-13.2, +4.3] |
| E2 mean of 7 | 0.6608 / 0.6888 / 0.7133 / 0.7405 | 190 | -6.7 | +0.0000 [-0.0016, +0.0016] | -13.5 [-34.0, +5.8] |
| E3 + ridge | 0.6621 / 0.6879 / 0.7120 / 0.7350 | 109 | +9.2 | -0.0016 [-0.0031, +0.0002] | +2.4 [-15.5, +19.5] |
| E4 stack | 0.6568 / 0.6835 / 0.7094 / 0.7395 | 63 | +6.1 | -0.0035 [-0.0062, -0.0007] | -0.7 [-20.2, +15.8] |
| E5 cross-level stack | 0.6578 / 0.6884 / 0.7127 / 0.7376 | 68 | +1.6 | -0.0017 [-0.0082, +0.0048] | -5.3 [-20.6, +10.2] |

- **E1 passes the rule** (interval above 0, pnl within 20) and is the only qualifier, so it is the one candidate for the fresh confirmation. The gain is very small (+0.0005, a tenth of CatBoost's +0.0045) and its pnl here is lower; expectation: practically v10.
- Stackers lose AUC: 7-21 days of out-of-fold tokens are too few to learn weights better than equal ones, and the members are highly correlated. More members (E2) add trades without signal. Ridge is too weak to help as an equal member.
- Fresh days 10-12..10-15 were not used for E1, but their labels arrived before this registration; per 4bs, E1's confirmation counts days from **10-16** on (10-12..10-15 reported as secondary).

## 4cr. Exploration (not a test): how the top entrants trade (`ranking_history.csv`), and v10's EV bands by period (2026-10-18)

- 63 entrants with >= 7 scored days. Top by pnl per day: quantative +7.82/day (31.7 takes/day, +0.25 per take, worst -37.4, best +55.6), wukiwi +5.00 (10.2/day, +0.49/take), lukinalexey +4.25 (10.0, +0.42), zabojeb +4.04 (16.4, +0.25), anon-c4eb00 +3.62 (17.4, +0.21), emoslut +2.45 (9.9, +0.25). **Us: -1.84/day (4.6 takes/day, -0.40/take), 45th of 63.**
- Volume alone does not win: across entrants, pnl/day vs takes/day correlation -0.40 (vs pnl/take +0.62); by takes quartile the median pnl/day is -0.71, -0.12, -0.68, -2.14 and the worst day deepens (-4.9 to -21.9). The winners trade 10-30 a day *and* earn +0.2-0.5 per take; big single-day scores come from a few high multiples (wukiwi 10-10 +8.7 on 1 take).
- Day effects are shared: 10-13 was bad for everyone (median -5.72; top entrants -15 to -37); 10-15 was good for the top (+12.8 to +18.2) while v10 took nothing. Top entrants do not trade less on bad days (takes vs day median pnl: -0.18 to -0.73).
- v10's best-level EV by period (out-of-fold, v10 rule), tokens/day with EV > 0.2: **23.4 in 09-20..10-03, 2.7 in 10-04..10-11, 0.6 in 10-12..10-14**: after the hot week the model stopped finding trades. Realized pnl per token in the bands just below the margin: 0.1-0.2: -0.11 (hot period), +0.25 (10-04..10-11), -0.26 (10-12..10-14, 4 tokens/day); 0.05-0.1: +0.18, +0.03, -0.10. Calibration is roughly right on average; lowering the margin adds trades with about zero mean over all periods (sum of the 0.1-0.2 band over all 25 days: -5.4).
- Reading: the gap to the top is in ranking skill (they find ~10-30 positive-EV tokens a day; we find ~1), not in the threshold. A lower margin would match their volume but not their edge. Ideas that are consistent with this and still untested on fresh days: margin 0.1/0.15 (rejected earlier on September-era days, STATE section 7; never seen on 10-16+), and high multiples (level 10 was rejected earlier; winners' big days come from them).

## 4cs. Decision layer: margins 0.1/0.15 on fresh days; level 10 back under the shrink (pre-registered 2026-10-18 04:47 UTC, before running)

User decision after 4cr. Two parts; models and features unchanged.
- **Part 1, fresh-day candidates** (`confirm_fresh.py`, v9 components + v10 shrink, judged against C1 = v10 on fresh days **from 10-16 on**; 10-12..10-15 secondary only): **C5** margin 0.1, **C6** margin 0.15 (everything else v10). Rule: a margin candidate replaces v10 only if, over >= 5 fresh days from 10-16, its pnl beats C1 with the 90% day-bootstrap interval of the difference above 0. At most one of C5/C6 (the larger gain) goes forward.
- **Part 2, level 10 under the shrink** (`scratch36.py`): per bot-like fold 09-20..10-11 (scratch33 folds, latest tapes), fit P10 with `solution.fit_level` (LightGBM 10 seeds + ExtraTrees + CatBoost), H10 with `fit_miss`, base10 = training share with max_x >= 10; levels 3/4/5/7 from the cached v10 run on the same folds (`cache/newcols/base_*`). Arms: **B0** v10 (levels 3/4/5/7) vs **L10** (levels 3/4/5/7/10; shrink 0.7 toward base for every k >= 4 including 10; P non-increasing; margin 0.2). Rule (as 4bq): L10 qualifies for the fresh confirmation if its pnl beats B0 on **both** 09-20..10-03 and 10-04..10-11 **and** the 90% day-bootstrap interval of the 22-day pnl difference is above 0. Reported too: AUC of P10, tp 10 trades, their hit rate vs predicted (the winner's-curse ratio that sank level 10 in v1, 0.62).

## 4ct. Result of 4cs part 2 (`scratch36.py`): level 10 under the shrink does not qualify (2026-10-18)

- 22 folds 09-20..10-11 (15,136 tokens; reach-10 rate 2.2%). P10 AUC: pooled 0.7264, mean per day 0.7396.
- B0 v10: 341 trades (tp 3: 283, 4: 7, 5: 8, 7: 43), hit 0.370, pnl +85.9 / +7.3 / **+93.2**.
- L10: 346 trades (tp 3: 283, 4: 7, 5: 8, 7: 12, **10: 36**), hit 0.358, pnl +87.5 / +5.3 / **+92.8**. tp 10 trades: 6 hits of 36, predicted (shrunk) P10 0.185, **realised/predicted 0.90** (v1 without the shrink: 0.62), pnl +31.1.
- **L10 - B0: -0.4, 90% [-8.0, +9.8]**; old +1.6, fresh -2.0 (fails "beats B0 on both sets" and the interval). Not adopted.
- Reading: the shrink fixes level 10's calibration, but level 10 mostly takes over trades v10 already makes at tp 7 (tp 7 picks fall from 43 to 12, tp 10 has 36, total trades rise by only 5); it finds almost no new tokens, so the pnl is a reshuffle of the same bets.

## 4cu. Routine 10-19 refresh (pulled 10-20); **v10 confirmed on 5 fresh days** (2026-10-20)

- 10-18 refresh missed (session down); 10-19 refresh (Kaggle 12:26 UTC) pulled 10-20 11:35 UTC: window 09-18..10-17, test 10-18 (417 tokens). **Pool tapes 10-11..10-16 re-issued again**, re-fetched. Disk 2.3 GB.
- Standings: 10-17 v10 1 take -1.00 (50th of 98, median -1.00; from `ranking_history.csv`); **10-18 v10 0 takes +0.00 (26th of 101**; 18 > 0, 31 at 0, 52 < 0). Local v10 on 10-18: 0 takes (= bot); v9 1 (tp 5), v11 0.
- Saved picks with labels: 10-15 v10 +0.70 (2 takes), v11 +1.70; 10-16 v10 +1.70 (1 take, the EV 0.228 edge pick the bot skipped), v11 +1.70, v9 +3.10 (3 takes, 1 hit).
- **`confirm_fresh.py`, fresh days 10-12..10-16 (5 complete): C1 (= v10's rule) vs v9 +13.93, 90% [+9.79, +18.85], ahead on 5 of 5 days. Rule 4bs met: v10 confirmed over v9.** v10 stays ranked.
- Candidates counted from 10-16 (1 day so far): C4 logit mean +1.00 vs C1, C5 margin 0.1 +0.70, C6 margin 0.15 +1.70 (secondary 10-12..10-15: C4 0.00, C5 -3.66, C6 -1.20). Fresh components for 10-15/10-16 were computed on the re-issued tapes; on them C1's 10-16 pick differs from the saved v10 pick (C1 -1.00 vs saved +1.70).

## 4cv. Routine 10-24 refresh (pulled 10-25); fresh-day candidates decided (2026-10-25)

- Refreshes 10-20..10-23 missed (user away). 10-24 refresh pulled 10-25 11:10 UTC after `uv cache clean` (user's yes; freed only ~0.8 GB net, uv hard-links into `.venv`): window 09-23..10-22, test 10-23 (480 tokens), new tapes 10-19..10-23, pool tape 10-18 re-issued. Disk 2.1 GB.
- **Bot: v10 0 takes on every test day 10-18..10-23** (14th-43rd). League 10-16..10-22 (90 entrants on all 7 days): us -1.00, 30th; only 19% positive, median -2.64; leader quantative +14.33 now at 4.6 takes/day (31 in early October); georgeglorio +8.70 on ~1 take.
- Local 10-23: v10 0, v11 0, v9 1 (tp 7).
- `confirm_fresh.py` crashed once (SIGABRT when the laptop suspended at 17:18 IST; Chrome died at the same second); it now saves each fresh day as it finishes, and long runs go under `systemd-inhibit`.
- **Fresh days 10-12..10-21 (10 complete):** C1 (= v10) vs v9 **+7.24 [-9.30, +22.12]**, ahead on 7 of 9 differing days (v9 had good days 10-17 +3.70, 10-19 +5.74). The 5-day confirmation (4cu) stands, but the margin has narrowed.
- **Candidates vs C1 on 10-16..10-21 (6 counting days):** C4 logit mean **-3.21** (2 of 4 differing days) -> rejected; C5 margin 0.1 **-0.01** (1 of 2) -> rejected; C6 margin 0.15 **+1.70** but only 1 differing day (10-16), interval not above 0 -> not met, keeps running.
- Re-issued tapes move EVs: `edWxH37c` (10-16) had EV 0.228 on the tapes the bot used and 0.171 on the re-issued ones. The fresh rebuild's v10 picks on 10-19 (EV 0.246) and 10-20 (0.221) would have hit (+2.04, +3.17); the bot took neither. Since 10-15 every bot/local difference has gone against us (bot fewer takes on 10-15, 10-16, 10-19, 10-20); before that, both ways (10-09: bot more). Worth one `/takes` check of 10-19/10-20 EVs if the user wants; the bot's 0 takes are certain from the table.

## 4cw. Public "wallet sniper" rule as a candidate and as an add-on to v10 (pre-registered 2026-10-25 17:55 UTC, before running)

Source: public notebook `shafiquatalishah/memecoins-wallet-sniper` (run 10-21; read in full, causal: wallet credit only from earlier days, tokens of the last 2 h of a day not credited, cuts from training tokens only). Rule: per (mint, wallet), curve buys/sells before migration plus the first 60 s on the AMM; wallet rate r3 = (earlier tokens with max_x >= 3 + 5 base3) / (earlier tokens + 5); token score = equal-weight mean and SOL-weighted mean of its wallets' r3; **buy tp 4 if either score exceeds the 98.5th percentile of the training window's scores**, else skip. Its author reports +92.1 on the 30-day window (09-21..10-20) and +14.1 on the last 5 days; tp 4 and q 0.985 were chosen on those days, so **09-20..10-21 is in-sample for the rule**.
- Implementation `scratch37.py`: the notebook's functions copied unchanged (`day_wallets`, `wallet_features`), run per test day on a bot-like rebuild (training window = archived `train.csv` of that rotation if we have it, else the 30-day rule; `train_archive.csv` = labels before it; tapes as now).
- Arms per day: **SN** sniper alone; **V+S** v10's pick where v10 buys, else the sniper's tp 4; reference **v10** (fresh-day C1 components on 10-12..10-21, `cache/newcols` folds 09-20..10-11).
- Sanity set 09-20..10-21: reported only (in-sample for the rule).
- **Decision set: test days from 10-22 on** (unseen by the author and by us). Rule: V+S (or SN) replaces v10 if, over >= 5 decision days, its pnl beats v10 with the 90% day-bootstrap interval of the difference above 0. Then a v12 notebook is built and checked before any upload.

## 4cx. Result of 4cw (`scratch37.py`, `scratch37_check.py`): the public wallet-sniper rule fails badly; rejected (2026-10-25)

- Walk-forward, bot-like, 09-20..10-21 (sanity, in-sample for the rule): **SN -311.67 on 499 buys**, V+S -238.58, v10 +69.49 (349 buys); SN - v10 -381.16 [-461.8, -300.5], ahead on 2 of 32 days. First decision day 10-22: SN -14.60 (22 buys), v10 0.00.
- The notebook's own in-window backtest, run with its functions on today's `data/` (window 09-24..10-23): union 492 buys, **-312.4**, tp 4 hit rate 6.9% vs 8.7% for all tokens. Its markdown claims +92.1 / 446 buys on 09-21..10-20; the published notebook has no saved outputs and the claim does not reproduce on the competition files.
- The score has almost no signal: AUC (reach 3x / 4x) 0.525 / 0.530 for the equal-weight mean, 0.507 / 0.506 SOL-weighted. Most tokens sit at the smoothed prior (0.128); the top ventiles reach 4x 7-8% of the time (below base): the high scores come from wallets with long histories (bots touching many tokens), not skill. Our own wallet features (records with the one-hour rule, pool and curve buyers separately) are what carries the signal in v10.
- Rejected. Lesson: public notebook claims in this competition need reproduction before any attention; check the saved outputs first.
- Routine (10-25 refresh, Kaggle 13:58 UTC, pulled ~14:30): window 09-24..10-23, test 10-24 (387 tokens), 8 curve tapes 09-25..10-08 re-issued. Bot 10-24: v10 0 takes, +0.00, 23rd (7th zero day in a row); local v9/v10/v11 all 0. Fresh 10-22 complete: no candidate bought; C6 still +1.70 on 1 differing day.

## 4cy. Public notebook `iwance/pump-or-dump-wallet-transformer`: run on our data; no better than v10, its gate closes too (2026-10-26)

- Read in full (1,422 lines; no network, writes only into its run folder). Production path: LightGBM payoff model (`treepay15`), buy tp 3 for the top 1% of calibration scores (5 calibration days), then an admission gate (>= 20 calibration analogues, positive realised pnl and positive shrunk EV), with a conservative fallback (top 0.5%). New inputs vs ours: PPMI/SVD co-buy wallet graph with a learned wallet "student", 7-day half-life wallet records, creator history, 5-s trade intervals.
- Run by the user (auto mode blocks running downloaded code) in `runs/wt_run/` on the 10-25 data: code unchanged except a 3-line `torch` stub (its LightGBM path never uses torch) and an archive trimmed to tokens with first-minute AMM rows in our tapes from 08-31 (12,073 of 12,254; our old out-of-window tapes lack ~180). Runtime 1,352 s.
- **Its own walk-forward 10-17..10-23: 0 takes every day** (primary and conservative). Gate reasons: calibration pnl <= 0 or shrunk EV <= 0 on all 7 days (raw candidates 1-5 a day). Test day 10-24: 0 takes (insufficient calibration).
- Its development check 09-24..10-16 (23 days): 31 takes, +10.03 (+3.83 without its best day 09-24), not eligible by its own rule. On comparable days v10 did better: 10-04..10-16 notebook -0.76 vs v10 rebuilds about +3.6; 09-24..09-30 notebook +10.79 vs v10 (bot-like folds) far more in the hot week.
- Reading: a more elaborate pipeline with new wallet-graph inputs lands in the same place as v10 in this market (no trades), and was not better before. No test inside v10 warranted on this evidence. Public notebooks reviewed so far: none beats v10.

## 5. What this means

- **Selection decides the score.** Higher `tp` pays more per hit, but the model must be far more selective.
- **Caveat on break-even P.** It assumes a miss loses the average miss outcome across all tokens. For the tokens we select, the held outcome may differ. The walk-forward test will measure it.
- **Few positives at high levels.** In 30 days there are roughly 300 tokens at 10x and 100 at 20x. Models for those levels will be noisy.

## 6. Open decision: strategy

- **A:** one fixed `tp`, buy only the confident tokens.
- **B:** train one reach-classifier per level and pick the `tp` with the best EV for each token.

Proposed order:
1. Start with A at `tp = 5`, then try 3 and 4.
2. Run the 7-day walk-forward and see which level is least negative.
3. Move to B only if A finds any edge.

**Decision (user):** start with A at `tp = 3`, then try `tp = 5` once the model is sharper.

**Model structure (agreed direction):** one shared feature pipeline and one binary classifier per level.
- The `tp = 3` model targets `max_x >= 3` (14% positives, ~2,300 in 30 days).
- The `tp = 5` model targets `max_x >= 5` (6% positives).
- Same features, different labels. For B later, pick per token the `tp` with the best EV.
- A single multi-level model is not planned, since high levels have too few positives.

**Env:** `.venv` was created with `uv venv --python 3.12` and `uv pip install`, so it reuses the uv cache.

## 6b. Backlog: Strategy B (later)

Parked until A at `tp = 3` has a walk-forward result above zero.
- Train a reach-classifier per level (3, 4, 5, 7, 10, ...), same feature set, different label `max_x >= k`.
- For each token, compute `EV(k) = P_k * (k - 1.3) + (1 - P_k) * E[held outcome]` for every level, and submit the `k` with the highest EV, or 0 if none is above zero.
- Needs calibrated probabilities, since a distorted P distorts the choice of level. Check calibration per level before trusting it.
- High levels (10x+) have few positives (~300 at 10x and ~100 at 20x in 30 days), so expect noisy models there.
- Open: how to estimate `E[held outcome]` for a miss. A constant is the first try; a regressor on `final_x` is the refinement.

## 7. Status and next steps

**See `STATE.md`** (current version, bot record, open evaluation, next steps) and **`ROUTINE.md`** (daily steps). As of 2026-10-14: v9 ranked on the bot; v10 (= v9 + shrink k >= 4, 4cb) sent for upload as practice; fresh-day confirmation v9 vs v10 runs daily via `confirm_fresh.py` on test days 10-12+ (4bs) and decides the version for the 30 Nov freeze.

## 8. Traps to keep in mind

- AMM `direction` is relative to `base_token`. Normalise it against the WSOL mint.
- The curve tape uses `buy`/`sell` and the AMM tape uses `B`/`S`.
- Prices come from pool reserves, never from a trade's own amounts.
- Never use `groupby` over the whole file for cross-token stats. A feature for token X must not change if other tokens are deleted.
- The last 2 hours before the test day are excluded from `train.csv` (documented embargo), so the newest labelled day covers 00:00 to 22:00 UTC until the next refresh. A post-mortem of "yesterday" sees 22 hours.
- A bot version counts only for test days that start after its upload; the standings row for a test day can belong to an older version.

## 4cz. New information sources: draft list (2026-10-26, NOT yet registered; the user picks, then each picked test is registered before running)

The user chose "new information" over robustness for the 5 weeks to the freeze. The model side is saturated (STATE section 7), so only information v10 does not see can raise its ranking skill (4cr: the gap to the top is ranking, not threshold). Checked on the 10-24 tapes: tapes hold only migrated tokens and end at migration + 60 s, so all new information must come from columns or cross-token links not yet used. Unused columns with real variation:

| column (tape) | 10-24 variation |
|---|---|
| `parent_program` (curve, pool) | null 26% curve / 60% pool; top programs FLASHX..., 6Vo32..., GMgn..., DF1ow..., JUP6..., term9...; per-token share via the top program: p10 0, p50 0.03, p90 0.36 |
| `is_exact_quote` (pool) | 51% / 49% |
| `quote_token_amount_limit` vs executed (pool) | buys: p50 1.00, p90 1.15; sells: p50 0.73, p90 0.95 (slippage tolerance) |
| `max_amount_in`, `min_amount_out` (curve) | half unset (0), others 1.01-1.06 |
| `transaction_version`, `lookup_tables` (curve) | 1 / 0 / -1 = 55% / 31% / 14%; lookup tables 13% |
| `top_level_transfers_json` (curve, pool) | SOL sent to terminal fee and tip accounts per trade (amount; only tip presence and gas were used in 4ck) |
| `holder_rewards_bps` (curve) | 0 or 30 (token type) |

Constant or unusable: `is_post_trade` (all 0), `can_boost` (all 1), `cash_back_fees` (all 0), `buy_back_fees` (almost always > 0), migration amounts (4cm).

Draft families. All use only the token's own rows at or before migration + 60 s, curve rows in the last 10 min before migration, and no cross-token statistics except where stated:
- **A. Routing / trading-terminal mix:** for first-minute pool trades and last-10-min curve trades, separately:
  - share of buy volume with no parent program;
  - share via each of the K = 6 most common programs. The ID list is frozen from counts on 08-31..09-19 only;
  - number of distinct programs;
  - program HHI.
  Retail terminals versus direct bots measure who is buying.
- **B. Order type and urgency:**
  - pool buys: `is_exact_quote` share; median slippage tolerance (limit / executed - 1); share of buys with tolerance > 10%;
  - pool sells: median tolerance;
  - curve: share of buys with an unset `max_amount_in`; share of transaction version -1 (legacy); share using lookup tables;
  - `holder_rewards_bps > 0`.
- **C. Fee spend:** from `top_level_transfers_json`, SOL sent to accounts other than the pool and curve, as a share of the trade's SOL:
  - median per first-minute buy;
  - share of buys paying over 1%;
  - total in SOL.
  4ck used only tip presence and gas.
- **D. Narrative outcome (cross-token, one-hour rule):** among tokens migrated in the 24 h before mt - 3600 whose labels are known, those sharing a lowercase symbol or name word: count, max of their `max_x`, and share reaching 3x. 4bv tested only copycat counts, not outcomes.
- **E. Re-test of 4ck N (near miss: tp 3 gain, CI [-0.0007, +0.0026]):** allowed only on fresh days, as stated in 4cm.

Draft protocol (same for each family; recommended single combined test A+B+C to limit multiple testing, D and E separate):
1. Stage 1: 22 dev days 09-20..10-11, folds and arms as 4ck (`scratch33.py` cache), v10 model and decision. Advance if the 90% day-bootstrap interval of the mean per-day AUC gain (levels 3/4/5/7) is above 0 and pnl is not worse by more than 20. E skips stage 1.
2. Stage 2 (decides): fresh days 10-12 onward (13 days with labels by 10-26), never used for feature choice. Adopt as v12 candidate if the AUC-gain interval is above 0 again and pnl is not worse by more than 10. A v12 candidate then goes to the user for the upload decision.
3. Runtime on the bot must stay under 30 min (v10 about 3 min).

## 4da. A+B+C "who is buying and how urgently" (pre-registered 2026-10-26, before running; user: "register abc and run it")

The user picked families A+B+C from the 4cz draft as one combined test. D and E come later. 33 features `q_*`, from the token's own rows only:
- pool: first 60 s (`0 <= ts_rel <= 60`); "buys" means buys of the memecoin, with WSOL-base inversion as in `pool_features`;
- curve: executed rows in the last 10 minutes (`failed == 0`, `-600 <= ts_rel <= 0`).

- **A. Routing (18):**
  - Program list: the 6 most frequent non-null `parent_program` values, frozen from pool + curve rows of 08-31..09-19 in the windows above (printed by the script).
  - For pool and curve separately:
    - `q_{p,c}_direct`: share of buy SOL with a null parent;
    - `q_{p,c}_prog1..6`: share of buy SOL via each listed program;
    - `q_{p,c}_nprog`: number of distinct non-null programs over all trades;
    - `q_{p,c}_hhi`: HHI of buy SOL over programs, with null as its own category.
- **B. Order type and urgency (9):**
  - Pool:
    - `q_p_exact`: `is_exact_quote` share among buys.
    - Tolerance per trade on the raw quote leg: raw buy `limit / quote_amount - 1`; raw sell `1 - limit / quote_amount`; clipped to [0, 10].
    - `q_p_tol_buy`: median tolerance of buys.
    - `q_p_tol_big`: share of buys with tolerance > 0.10.
    - `q_p_tol_sell`: median tolerance of sells.
  - Curve:
    - `q_c_unset`: share of buys with `max_amount_in` 0 or missing.
    - `q_c_tol_buy`: median `max_amount_in / quote_coin_amount - 1` over buys where it is set.
    - `q_c_legacy`: share of trades with `transaction_version == -1`.
    - `q_c_lut`: share with non-empty `lookup_tables`.
  - Token: `q_rewards` = 1 if any curve row has `holder_rewards_bps > 0`.
- **C. Fee spend (6):**
  - Fee SOL of a trade = sum of `top_level_transfers_json` lamports over the transfers that are each below 0.5 x the trade's SOL. Larger ones are the swap leg or a SOL wrap; on 09-25, 39-42% of rows have one.
  - `q_{p,c}_fee_med`: median fee share (fee SOL / trade SOL) over buys.
  - `q_{p,c}_fee_big`: share of buys with fee share > 1%.
  - `q_{p,c}_fee_sum`: log1p total fee SOL over buys.

**Stage 1 (`scratch38.py`):**
- Days: bot-like folds 09-20..10-11 (22 days), 30-day window, the same fold code as 4ck.
- Data: the cached v10 feature table `feat_0831_1011_1016tapes`; current tapes for `q_*` and wallet participation.
- Both arms are refitted in this script on identical folds: v10 (79 features) vs v10 + q (112 features), with the v10 model, miss model and decision.
- **Advance to stage 2** if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3/4/5/7 is above 0 **and** pnl (v10 rule) is not worse by more than 20. Otherwise rejected. A+B+C are not split after seeing the result.

**Stage 2 (decides):**
- Days: fresh 10-12..10-23 (12 labelled days, never used for feature choice), same protocol with the newest tapes.
- **Adopt as v12 candidate** if the AUC-gain interval is above 0 again **and** pnl is not worse by more than 10.
- Also required: bot runtime stays under 30 minutes.
- Upload stays the user's decision.

## 4db. Result of 4da stage 1 (`scratch38.py`): A+B+C not adopted (near miss) (2026-10-26)

- Frozen programs, from 08-31..09-19 counts: FLASHX8..., 6Vo3245..., DF1ow4..., term9YP..., JUP6Lk... (Jupiter), GMgnVF... (GMGN). Features ranged sensibly on the 09-25 check; 24,960 tokens, 79 → 112 features.
- Run time: about 4.5 min per fold for both arms. Total about 95 min.

| | tp 3 | tp 4 | tp 5 | tp 7 |
|---|---|---|---|---|
| v10 mean per-day AUC | 0.6745 | 0.6877 | 0.7104 | 0.7215 |
| v10 + q | 0.6781 | 0.6891 | 0.7122 | 0.7236 |

- Mean per-day AUC gain **+0.0022 [-0.0008, +0.0049]**, 15/22 days. This is the largest point gain of any feature family since CatBoost (+0.0044); 4ck's N was +0.0010.
- Pnl (v10 rule): v10 +41.5 (254 trades), v10 + q +52.7 (264); difference +11.1 [-16.1, +39.0]. By period, 09-20..10-03: +50.1 vs +58.2; 10-04..10-11: -8.6 vs -5.5.
- **Verdict: not adopted at stage 1** (interval includes 0). Under the rules, a near miss may be re-tested only on days not used for the idea: fresh days 10-12 onward. That re-test needs its own registration.
- **Baseline drift (note):** the same v10 arm on the same 22 days gave +93.2 in 4ck (10-16 tapes, 341 trades) and +41.5 here (current tapes, 254 trades). Feature table and code are identical; only the tapes (re-issued since) and the wallet participation built from them differ. Within-script arm comparisons stay valid. Absolute backtest pnl across dates is not comparable.

## 4dc. Fresh-day re-test of two near misses: A+B+C (4db) and N (4cm) (pre-registered 2026-10-26 15:20 UTC, before running; user: "yes do both")

- **Days:** 10-12..10-23, the 12 days labelled in the latest window. These days were never used to choose either feature set; 4cv used them only for decision-layer candidates. Bot-like folds, 30-day window (earliest fold start 09-12), current tapes.
- **Rebuilt inputs:** v10 features, `q_*` (4da definitions, programs frozen as in 4db) and N (4ck definitions, all 13 columns as registered).
- **Script `scratch39.py`:** three arms refitted on identical folds: v10, v10 + q, v10 + N. v10 model, miss model and decision rule.
- **Rule, each arm separately vs v10:**
  - **adopt as v12 candidate** if the 90% day-bootstrap interval of the mean per-day AUC gain over levels 3/4/5/7 is above 0 **and** pnl (v10 rule) is not worse by more than 10;
  - otherwise rejected for good;
  - if both pass, the larger mean AUC gain is the candidate (q + N together is not tested here).
- Bot runtime is checked before any upload, which stays the user's decision. Twelve days is a small sample, and the interval is reported as computed.

## 4dd. Result of 4dc (`scratch39.py`): q and N both rejected on fresh days (2026-10-27)

12 fresh days 10-12..10-23, 25,417 tokens labelled 09-12..10-23. The tapes are the ones re-fetched by the 10-26 auto-pull (window 09-25..10-25); the features were built after it.

| arm | AUC tp3 | tp4 | tp5 | tp7 | trades | pnl | days > 0 |
|---|---|---|---|---|---|---|---|
| v10 | 0.6385 | 0.6816 | 0.7018 | 0.7367 | 4 | +2.70 | 1/12 |
| v10 + q (A+B+C) | 0.6431 | 0.6847 | 0.7064 | 0.7338 | 6 | -3.30 | 1/12 |
| v10 + N (4ck) | 0.6420 | 0.6856 | 0.7014 | 0.7389 | 4 | -4.00 | 0/12 |

- q: AUC gain **+0.0024 [-0.0031, +0.0081]**, 6/12 days; pnl -6.00 [-19.10, +3.70].
- N: AUC gain **+0.0023 [-0.0006, +0.0058]**, 6/12 days; pnl -6.70 [-17.10, +0.00].
- **Verdict: both rejected for good** (registered rule: interval above 0 required). The point gains repeat at about the size seen on the dev days (q +0.0022, N +0.0010 → +0.0023), but on 12 days of a cold market the interval cannot separate them from 0. v10 itself took 4 trades in 12 days, so pnl carries almost no information here.
- Note for later: across 34 days, both families show a small positive AUC gain. With the current day counts that is not enough to adopt, under our own rule.

## 4de. D "narrative outcome" (pre-registered 2026-11-01 17:20 UTC, before running; the user asked for overnight work to improve scores)

Idea (4cz, family D): memecoin narratives come in waves (tickers, celebrities, themes). Did tokens sharing this token's ticker or a name word reach high multiples in the last day? 4bv tested only copycat *counts* (rejected); this tests their labelled *outcomes*.

**Keys** (from `pumpfun_token_creation.csv`):
- `s:` + lowercase symbol;
- `w:` + each lowercase name word of 3 or more letters, except the, coin, token, official, and, for, sol, solana, pump, fun, meme, inu.
- About 40-60% of migrated tokens have a name or symbol row; the rest get NaN.

**Matches for a token t:** tokens j of the fold's *training labels* that share at least one key with t, with `mt_t - 86400 <= mt_j <= mt_t - 3600` (one-hour rule, migration time). Training tokens use the same lookup within the training set. Test-day tokens therefore see only labels up to the window end, as in the bot.

**Four features:**
- `d_n`: log1p number of matches;
- `d_max`: log of the matches' maximum `max_x`;
- `d_hit3`: share of matches with `max_x >= 3`;
- `d_fin`: mean log `final_x`.
The last three are NaN when there is no match.

**Stage 1 (`scratch40.py`):**
- Days: folds 09-20..10-11 (22 days), the same fold code and cached v10 feature table as 4da.
- Both arms refitted on current tapes: v10 vs v10 + D.
- **Advance** if the 90% day-bootstrap AUC-gain interval (levels 3/4/5/7) is above 0 **and** pnl is not worse by more than 20.

**Stage 2 (decides, only if stage 1 passes):**
- Days: fresh 10-12..10-29 (18 labelled days).
- **v12 candidate** if the interval is above 0 again **and** pnl is not worse by more than 10.
- Upload stays the user's decision.

## 4df. Routine 10-31 (pulls 10-28 and 11-01 by the timer); league position; fresh scoreboard over 18 days (2026-11-01)

- **Pulls:** the timer pulled on 10-28 (window 09-27..10-26) and on 11-01 (window 10-01..10-30, test day 10-31). It ran nothing on 10-29..10-31: the laptop was off, and `Persistent` catches up only once. Disk is **1.3 GB free**, so the next pull will skip (threshold 2 GB).
- **League (`ranking_history` + page, 10-16..10-31, 16 days, the 92 entrants present every day):** us **+3.50, 16th**. 23 positive, leader +16.78. v10 loses ground on hot days (10-31: 63rd despite +2.80) and gains it on cold ones (0 takes while the median is negative).
- **10-31:** local v10 takes 16, the bot took 8. That is a much larger gap than the usual 1-2 edge tokens; the exact submission is needed (`/takes`).
- **Fresh scoreboard, 10-12..10-29 (18 days):**
  - C1 (v10) vs v9: +12.54 [-5.64, +29.44], ahead on 10 of 14 differing days.
  - C6 (margin 0.15) vs C1 from 10-16: +5.10 over 14 days, ahead on **2 of 2** differing days. Still open: 2 differing days cannot give an interval.
  - C4 and C5 stay rejected (-4.91, -1.61).
- **Correction to 4de:** every competition token has a row in `pumpfun_token_creation.csv` (100% of the labelled tokens). The ~50% gap is only among migrations outside the competition set. The registered rule is unchanged.

## 4dg. Result of 4de stage 1 (`scratch40.py dev`): D narrative outcome rejected (2026-11-02)

| arm | AUC tp3 | tp4 | tp5 | tp7 | trades | hit | pnl | days > 0 |
|---|---|---|---|---|---|---|---|---|
| v10 | 0.6756 | 0.6869 | 0.7057 | 0.7131 | 162 | 0.327 | +41.72 | 7/22 |
| v10 + D | 0.6741 | 0.6862 | 0.7038 | 0.7098 | 166 | 0.380 | +36.61 | 8/22 |

- AUC gain **-0.0018 [-0.0028, -0.0008]**, 6/22 days: a significant loss. Pnl -5.12 [-48.37, +32.15].
- **Verdict: rejected; stage 2 not run.** A likely reason: training tokens see same-name outcomes up to 1 h before them, while test-day tokens see only labels up to the window end (a 2-26 h gap). The features therefore mean different things in training and at test time. A narrative signal that would survive the bot's label cut would need label-free inputs (counts, already rejected in 4bv).
- Baseline note: v10 on these 22 days gives +41.72 here (162 trades) vs +41.5 (254 trades) in 4db. The tapes were re-issued again between the runs; the comparison inside each script stays valid.

## 4dh. 10-31: local v10 takes 16, bot 8; not an edge-token effect (2026-11-02)

- v10 run locally on the 11-01 data (test day 10-31, 422 tokens, the same count as the page) buys 16: tp 3 ×12, tp 4 ×3, tp 5 ×1. Best EVs: 0.200, 0.210, 0.221, 0.222, 0.227, then 0.263-0.390 for the other 11. Only 5 of 16 are within 0.03 of the 0.2 margin, so the edge-token explanation (4bk, 4cn) cannot account for 8 missing takes.
- Candidate causes:
  - (a) the bot ran on tapes that were re-issued afterwards (the 11-01 pull re-fetched window tapes 10-23..10-27);
  - (b) the bot ran a different version or settings.
  Both need the bot's exact submission (`/takes 2026-10-31`) to tell apart. Run in the scratchpad (`ev1031.py`); picks saved as `runs/sub_v10_2026-10-31.csv`.

## 4di. `/takes 2026-10-31`: the bot's 8 are a subset of local v10's 16; not a missing-CatBoost image (2026-11-02)

- All 8 bot takes are among the 16 local picks. 5 have the same tp; three differ (local / bot: 8sAS 3 / 4, GW4d 3 / 4, GY8p 4 / 3).
- Local picks the bot skipped include high EVs: 4ARG 0.342, 5rj4 0.296, ERng 0.267, CEay 0.263, AFqw 0.222. This is not edge noise: the bot's P is lower across the board.
- **No-CatBoost run of v10 on the same data: 0 takes.** The bot does run CatBoost (as in 4cn).
- **Working hypothesis:** the bot scores with the tapes as published at rotation time. Re-issues later add rows (4cc: multi-swap transactions, late trades), so our later pulls give more wallet records and higher P. Since 10-15 every mismatch has gone the same way (the bot takes fewer).
- **Test (from the next pull):** `daily_auto.sh` now predicts v10 right after its pull (`runs/auto_pred_v10_<test day>.csv`). Compare that with `/takes` for the same day. If the immediate prediction matches the bot and the later one does not, our backtests run on "completed" tapes and overstate the bot's takes.
- Row counts of tapes 10-20..10-31 as of 11-02 are saved in `runs/tape_rows_2026-11-02.txt`, to see which days a later pull re-issues.

## 4dj. Every version predicted on the test day right after its pull; forward test of "tapes as the bot sees them" (2026-11-02)

- **Why:** the user asked which version scores best on the tapes the bot actually sees. Old bot-time tapes cannot be rebuilt (`pull_day.sh` overwrites in place, no copies kept), so the only faithful comparison is forward. Note: in 4cd a re-fetch of newer tapes reproduced the bot, so the tape hypothesis (4di) is not settled.
- **Setup:** `predict_all.py` runs v10, v10 at margin 0.15 (C6), v9 and v11 on the current test day and writes `runs/auto_pred/<day>_<tag>.csv` (mint, tp, best EV). `daily_auto.sh` calls it right after each pull. `score_auto_pred.py` scores these files once labels exist and compares them with `data/bot_takes/takes_<day>.csv`.
- **Pre-registered use:** once there are ≥5 days that have both immediate predictions and `/takes`:
  1. check which version's immediate prediction reproduces the bot's takes; this settles the 4di hypothesis;
  2. compare versions on pnl over labelled forward days, reported together with the 18-day fresh scoreboard.
  
  No switch on fewer than 5 forward days, and none on pnl alone; this follows the C6 rules in 4cz.
- **10-31 (run 11-02 on the 11-01 pull, so after re-issues; not a true immediate run):**

  | version | takes | shared with the bot's 8 |
  |---|---|---|
  | v9 | 20 | 8 |
  | v10 | 16 | 8 |
  | v10m015 | 18 | 8 |
  | v11 | 14 | 7 |

  On these tapes no version comes near the bot's 8, which fits the bot having less data at rotation time.

## 4dk. Pre-registration: more candidates in the forward test (2026-11-02)

- The user asked for more models in the 4dj forward test. `predict_all.py` now writes 14 candidates per test day.
  - **Full runs:** v10 (ranked), v9, v11, v8, v7, v6, and v10nw (v10 without the w_*/cw_* buyer track-record features; these may be the ones most affected by how complete the tapes are).
  - **From v10's own run (no refit):** margins 0.10 / 0.15 / 0.25 / 0.30, and each model family alone (v10lgb, v10et, v10cb) with the same shrink, H and margin 0.2.
- **Sanity check:** the hooked v10 must reproduce the earlier 10-31 v10 picks (16 takes).
- **Selection rule, fixed now:**
  - After ≥5 forward days that have both an immediate prediction and `/takes`, rank the candidates by pnl summed over labelled forward days.
  - A candidate replaces v10 only if all three hold:
    1. it beats v10 on more differing days than it loses;
    2. its pnl lead is positive;
    3. it is not worse than v10 on the 18-day fresh scoreboard, where one exists (v9 / v11 / C6).
  - With 14 candidates, the top forward pnl is partly luck. A lead of under about 5 units over v10 counts as a tie, and a tie keeps v10.
- Separately, the candidate whose takes best reproduce the bot's `/takes` (by shared and same_tp) answers the 4di tape question.
- **10-31 run (11-01 pull; not immediate):** the hooked v10 reproduces the earlier picks exactly (16 takes, EV difference under 1e-15).
  - Take counts: v9 20, v10 16, v11 14, v8 2, v7 0, v6 0, v10nw 0.
  - v10 by margin: 0.10 → 23, 0.15 → 18, 0.25 → 11, 0.30 → 7.
  - v10 by family alone: lgb 3, et 0, cb 27.
  - Of the bot's 8 takes, v10m025 shares 7 and v10m030 shares 6.
  - **v10's take count is driven by CatBoost.** LightGBM and ExtraTrees alone sit almost entirely below the margin. Anything that lowers CatBoost's P (fewer tape rows, a different library build) cuts takes sharply.

## 4dl. Status 11-11: few forward days (laptop off, disk full); first immediate day matches the bot (2026-11-11)

- **Daily job:** it ran on 11-02 (pulled test day 11-01), 11-03 (stopped after one check), 11-06 (pulled test day 11-05) and 11-11 (now waiting). No runs on the other days, because the laptop was off or asleep and the timer needs a logged-in session.
- **Disk:** 388 MB free. The 11-02 delete (tapes 08-31..09-11) was not run, so every further pull will skip.
- **Bot rows (`ranking_history`):**

  | day | takes | pnl | rank |
  |---|---|---|---|
  | 11-01 | 15 | -2.57 | 74th |
  | 11-02 | 0 | 0.00 | 63rd |
  | 11-03 | 5 | +5.80 | 28th |
  | 11-04 | 1 | +1.31 | 19th |

  League 10-16..11-04 (20 days, the 92 entrants present every day): us **+8.04, 10th**; leader +21.92; 19 positive.
- **11-01, the first immediate prediction (made at pull time):** v10 takes 15 for -2.69, against the bot's 15 for -2.57. The counts match; on 10-31, run on re-issued tapes, they were 16 vs 8. This supports 4di: the bot sees the tapes as first published, and our later pulls see more rows. `/takes 2026-11-01` is needed to confirm the picks one by one.
- **Forward pnl, 11-01 only** (the only labelled immediate day):
  - v10nw +5.05 (1 take), v10m030 +2.31, v11 +0.77;
  - v10 -2.69, v10cb -2.79, v9 -4.99, v10m010 -8.29.
  - One day; no decision (4dk needs ≥5).
- **11-05 (immediate, not labelled yet):** v10 0, v10cb 6, v10m010/m015 4, v9 2, v11 1, v6 1.
- **11-11 handoff:** the user deleted tapes 08-31..09-25 (disk 4.7 GB free). Today's refresh is out (train.csv dated 11-11), and the waiting daily job pulls at its next check, then predicts 11-10 with all 14 candidates. STATE.md, ROUTINE.md, the memory and the Kaggle-skill lessons are updated.

## 4dm. `/takes` 11-01 and 11-05 vs the immediate predictions: counts close, picks not identical (2026-11-12)

- **11-01:** bot 15 takes, immediate local v10 15. 12 are shared; 6 shared picks have a different tp. Local-only picks have high EVs: 6o8q 0.46, uvt8 0.44, 14rz 0.47. The bot's three extra picks are local non-buys (EV -0.05, 0.13, 0.17).
- **11-05:** bot 1 take (FsTN tp 3), local v10 0. That token's local EV is 0.192, a near-tie under the 0.2 margin.
- **Reading:** the immediate prediction fits much better than the later one (10-31: 16 vs 8), but it is not a copy of the bot. Several disagreements are far from the margin, so some other difference remains. Candidates: the library stack (4cn: same picks, different tp levels, the pattern seen here), or tapes differing between the bot's run (rotation 10:40-15:20 UTC) and our pull (11-02, after 13:00 UTC).
- **Consequence for 4dk:** the forward comparison stays valid as a comparison between candidates (all see the same data), but an individual day's local pnl is an approximation of the bot's.
- **11-01 shared counts with the bot's 15:** v10cb 14, v9 14, v10m010 14, v11 13, v10m015 13, v10 12, v10m030 7.
- **11-10 (immediate, 11-11 pull at 18:40 UTC):** v10 and all of its margin variants 0, v9/v11/v6-v8/v10nw 0, v10lgb 2, v10cb 2. A cold day for the model. Third immediate day (with 11-01 and 11-05); disk 4.2 GB after the pull.
- **11-12 pull (test day 11-11, immediate):** v10 0; v10m010 3, v10m015 2, v10cb 9, v9 2; all others 0. Disk 3.6 GB.
- **Bot rows:**

  | day | takes | pnl | rank |
  |---|---|---|---|
  | 11-05 | 1 | +1.70 | 11th |
  | 11-06 | 2 | -2.00 | 128th |
  | 11-07 | 1 | -1.00 | 100th |
  | 11-08 | 3 | -2.67 | 132nd |
  | 11-09 | 0 | 0.00 | 25th |
  | 11-10 | 0 | 0.00 | 36th |

  - On 11-10 the immediate v10 also took 0, a match.
  - League 10-16..11-10 (26 days, the 92 entrants present every day): us +4.07, still 10th; leader +17.31; 17 positive.
- **Immediate labelled days so far: 11-01 and 11-05.** Summed pnl:
  - v10nw +5.05, v11 +2.47, v10m030 +2.31;
  - v10 -2.69, v10cb -5.06, v10m015 -5.26, v9 -6.99.
  - Two days; no decision under 4dk.

## 4dn. Review for 1st place: league profile, mismatch cause, where the edge is (2026-11-15)

The user asked for a full rethink aimed at 1st place. Everything below is analysis of data already on disk (`ranking_history.csv`, cached fold components), plus the released notebooks. No new model was run.

**1. What wins a 14-day window (`ranking_history`, 46 test days, 179 entrants).**
- Rolling 14-day windows since 10-04: the winner scores +20 to +40 (earlier, hotter windows up to +130). 5th is about +14, 10th about +9. 22-29 entrants finish positive in recent windows.
- Winners usually take 100-250 trades in 14 days (zabojeb 114-158, lgmusic 174-221, g33k4n 150) or hit a few big multiples (fedorchupr 42 takes +31.0; muazhus 10-14 takes +18).
- Last 26 days: us +4.07 on 38 takes (+0.11 per take), 10th of 88. zabojeb +15.97 on 274 takes (+0.06), gorizontniy +11.46 on 112 (+0.10), viktorparamonov +9.00 on 130 (+0.07). Per take we are level with them; they trade 3-7 times as often.
- Volume without a model loses: correlation of takes/day with pnl is -0.83, and entrants with 400-800 takes sit at -90 to -245.
- Persistence is weak (Spearman 0.34 between halves). zabojeb is the only high-volume entrant positive in all three 13-day blocks (+48.5/197 takes, +2.8/89, +13.2/185).
- Prizes: ten places, $1,250 down to $150, positive scores only.

**2. Bot vs local mismatch: CatBoost seed noise, not tapes. Correction to 4di and 4dl.**
- Tape row counts for 10-20..10-31 recorded on 11-02 are identical today (24 files, row difference 0; file sizes differ by a few hundred bytes). "Re-issued" tapes are rewritten files with the same rows. The hypothesis that the bot sees tapes with fewer rows is withdrawn.
- v10 uses one CatBoost seed, and CatBoost drives the takes (4dk). On the 18 fresh days (`cache/fresh_components.parquet`, v10 rule, margin 0.2), changing only the CatBoost seed gives 12 / 9 / 14 takes and +3.31 / +0.91 / -8.60. Seed pairs share 7-8 picks. That is the same size as the bot-vs-local gaps (11-01: 12 of 15 shared).
- Among tokens with EV > 0.1, the EV differs between two seeds by 0.068 on average (90th percentile 0.16), against a margin of 0.2.
- **3 seeds vs 1 seed, signal metric over 40 days: per-day AUC gain +0.00054, 90% [+0.00045, +0.00064], 37/40 days.** Small and certain. The run uses about 5 minutes of the 60 allowed, so more seeds are free.

**3. Where v10's edge is (40 bot-like fold days: 22 dev 09-20..10-11, 18 fresh 10-12..10-29; 3-seed CatBoost mean).**

| best EV | dev n | dev pnl/trade | fresh n | fresh pnl/trade |
|---|---|---|---|---|
| > 0.3 | 182 | +0.411 | 4 | -0.325 |
| 0.2 to 0.3 | 151 | +0.009 | 6 | -0.278 |
| 0.1 to 0.2 | 257 | +0.022 | 28 | +0.104 |
| 0 to 0.1 | 379 | -0.041 | 70 | -0.229 |
| -0.1 to 0 | 516 | +0.021 | 200 | -0.089 |
| < -0.1 | 13598 | -0.517 | 7956 | -0.504 |

- In the hot period the profit is all in EV > 0.3 (8.3 trades a day). Between -0.1 and 0.3 the trades break even. In the cold period almost no token clears 0.2, and nothing shows an edge.
- Ranking by P alone (top 2-20 per day by P3 or P7, any fixed tp from 3 to 100) earns about zero or less in both periods. The edge comes from the EV rule with the miss model.
- 14-day sums by bootstrap of days, v10 rule:

  | margin | hot: mean | hot: P(>25) | cold: mean | cold: P(>9) | cold: P(>25) |
  |---|---|---|---|---|---|
  | 0.3 | +47.3 | 76% | -1.0 | 0% | 0% |
  | 0.2 | +48.3 | 77% | -2.3 | 0% | 0% |
  | 0.1 | +52.1 | 72% | +0.0 | 13% | 0% |
  | 0.0 | +41.6 | 59% | -12.4 | 1% | 0% |

  The dev days were used to build the model, so the hot numbers are optimistic. **Reading: v10 contends in a hot market and scores about zero in a cold one, at any margin.** The market has been cold since mid-October.

**4. Released notebooks (downloaded to `public_nbs/new_1115/`, 19 notebooks).**
- The organisers published three league solutions on 11-08: Petro S v1, emoslut (early v2, league v6), viktorparamonov v11.
- Petro S: 130 features, LightGBM per level plus a stacked monotone survival model across levels 3-20, six seed groups; buys at 3/4/5/7/10/20 with margin 0.275 for 3-5x and 0.025 for 7x and above. Their own 24-day backtest gets most profit from 10x and 20x (20x: +94 from two days).
- viktorparamonov v11: transaction-netted pool features, failed-transaction demand features, wallet reputation measured as excess over the trailing-24h base rate (regime-adjusted), 72-hour reputation, buy-fingerprint reputation (terminal / gas limit / priority / tip combos), good/bad wallet lists from the last 3 days; LightGBM + CatBoost, Platt calibration on 14 walk-forward days inside the run, levels 3-10, margin 0.1.
- Rules re-read: "one token, one decision" forbids top-N per day, ranks or caps. Run budget is 4 cores, 31 GB, one hour.

**5. Candidates for the next tests (to register separately before running).**
- S: more CatBoost seeds (noise; evidence above).
- U: union of the regime-adjusted and recent-window wallet features and the failed-transaction features from the released notebooks, on cold days never used for selection (10-30..11-13).
- T: levels 10 and 20 with a survival-style model (tail payoffs are the cheapest variance in a cold market); level 10 alone was rejected in 4ct.

## 4do. Pre-registration: S (CatBoost seeds), F (same record cut in training and test), U1/U2 (features from the released notebooks) (2026-11-15)

Approved by the user on 11-15 ("start on it"). Code written by Sonnet agents to the spec below, reviewed before running.

**Folds.** Bot-like, as in scratch39/40: training = at most 30 labelled days before the test day minus the last 2 hours, tapes and records only inside that window, ties sorted by (`mt`, `mint`). Tapes exist from 09-26.

**Test days.** Every fully labelled day from 2026-10-30 to the newest complete one (10-30..11-12 after today's pull: 14 days). None of these days was used to choose a feature, a model setting or a rule. Their bot results and the 10-31 / 11-01 pick comparisons have been seen.

**Model.** v10's settings for every arm (LightGBM 10 seeds, ExtraTrees 1000 trees, CatBoost 500 iterations depth 6, miss model as v10, shrink 0.7, margin 0.2). CatBoost uses seeds 0-2 averaged in every arm, so that seed noise does not hide a feature effect. The base arm also fits seeds 3-9.

**Arms.**
- **base:** v10's 79 features.
- **S (seeds):** base with CatBoost = mean of seeds 0-9, compared with base using seed 0 alone. No refit of anything else.
- **F (same cut):** v10's wallet track-record features (`w_rep_mean`, `w_smart_share`, `w_cold_share` and the three `cw_*`) computed for every training token as of its own day's start minus 3600 s (labels with `mt_j <= day start - 7200`), the cut a test-day token gets. In v10 a training token sees records up to its own `mt - 3600`, so training rows have fresher records than test rows. Same 79 columns.
- **U1:** base + 12 wallet features adapted from viktorparamonov v11, all with the day-start cut (`mt_j < day start - 7200`) and labels from the fold's training window only:
  - excess reputation: for each labelled token, x = [max_x >= 3] minus the trailing-24h base rate of labelled tokens before it; per wallet the sum of x and the count over its earlier tokens (pool buys in the first 60 s plus successful curve buys); per token the SOL-weighted mean of sum-x, of sum-x / (n + 5) and of "known", plus the number of known wallets; over all history in the window and over the last 72 h (8 features);
  - good / bad wallet lists from the last 3 days (bad: >= 2 non-3x tokens, no 3x, in at most 5% of the tokens; good: >= 2 3x tokens and more 3x than not): count and SOL share of each among the token's buyers (4 features).
- **U2:** U1 + 12 buy-fingerprint reputation features (the same excess measure per terminal, gas limit, priority fee, signature count, tip flag, transaction version, lookup-table flag, fresh-wallet flag and their combination, over the last 7 days; concentration, number of combinations, fresh-wallet SOL share) + 7 failed-transaction features (failed buys, failed unique wallets, failed after completion, failed in the last 60 s and 300 s, failed share, failed wallets over wallets).

**Metric and rules (fixed now).**
- Signal: per-day AUC gain averaged over levels 3/4/5/7, 90% day-bootstrap interval (2000 draws, seed 0). An arm passes if the interval is above 0.
- Pnl guard: the arm's pnl over the test days under the v10 rule must not be more than 5 units below the arm it is compared with.
- S passes or fails on its own. F is compared with base. U1 and U2 are compared with base; if both pass, U2 is taken; if only U1 passes, U1.
- If F and a U arm both pass, the combination is run once on the same days as a check (not a new selection) before it goes into a version.
- 14 days is a short sample; an arm with the interval crossing 0 is not adopted, and a near miss is re-tested only on later days.

**Leakage checks required in the code.** Features of a token must not change when later tokens are removed (asserted on one fold by recomputing with the test day's later half deleted). Label-based features use only labels with `mt_j <= day start - 7200`. The fingerprint and fail features use rows with `ts <= mt + 60` only.
- **Change to 4do before any run (11-15):** the fresh-wallet flag and the fresh-wallet SOL share are dropped from U2. They need each wallet's first appearance over all mounted tapes, which differs between the bot (tapes from 08-21) and local (from 09-26). U2 is therefore U1 + 10 fingerprint features (8 components, concentration, number of combinations) + 7 failed-transaction features.

## 4dp. Routine 11-15: bot rows, forward tally, daily job made clock-independent (2026-11-15)

- **Bot rows (`ranking_history`):** 11-10 0 takes (36th of 179), 11-11 0 (55th of 186), 11-12 0 (22nd of 189), 11-13 0 (44th of 194). Standings page 11-14: -2.00 on 2 takes. League 10-16..11-13 (29 days, the 92 entrants present every day): us +4.07, 10th; leader +17.25.
- **Immediate predictions for 11-14 (pull of 11-15):** v10 1 take, v9 1, v11 1, v10cb 3, v10m030 0; the bot took 2.
- **Forward tally, immediate labelled days 11-01, 11-05, 11-10, 11-11 (4 days):** v10nw +5.05, v11 +2.47, v10m030 +2.31, v9 -0.59, v10m015 -2.56, v10 -2.69, v10cb -4.89, v10m010 -6.86. The differences come almost entirely from 11-01. No decision (4dk needs ≥5 days; by 4dn single-seed CatBoost noise alone moves these totals by several units).
- **`daily_auto.sh`:** the job compared Kaggle's date with the local clock, which is hours off right after wake-up. It now pulls when train.csv's creation time differs from the last one pulled (`runs/last_pull_ts`), makes three quick checks before the 30-minute ones, exits without pulling if no new refresh appears, and its disk floor is 1 GB.
- Days 11-13 and 11-14 had no pull (laptop off), so their test days 11-12 and 11-13 have no immediate predictions.

## 4dq. Pre-registration: WL, a longer window re-tested on cold days (2026-11-15)

- **Why:** 4cg found that more training days help (W30 vs W20 +0.0030 [+0.0003, +0.0056]; WL vs W30 +0.0047 [+0.0018, +0.0078] with only 1-11 extra days). `train_archive.csv` now holds every label from 08-21 to the window start (33,753 tokens), and the bot mounts every tape since 08-21. Locally tapes start on 09-26, so on the 4do test days the window can reach 34 to 47 days.
- **Arm WL:** v10's 79 features and settings (3-seed CatBoost, as the 4do arms), with labels, wallet tapes and track records from `max(09-26, test day - 60 days)`. Compared with `base` (30 days) from 4do on the same test days (10-30..11-12).
- **Rule:** the 4do rule (AUC interval above 0, pnl not more than 5 units worse). Because this repeats an earlier positive result on new days, a pass counts as confirmation of "longer window" and the window length for a version is then the user's choice among lengths the bot can supply (45 as v11, 60, or all days).
- Run after the 4do fits finish (same harness, mode `fitwl`).

## 4dr. Pre-registration: window dose-response with the full history, run on Kaggle (2026-11-15)

- **User permission (11-15):** heavy experiments may run as private notebooks on Kaggle ("yes I giving permission to do them"). Kernels are private scripts with internet off and the competition data attached; `build_kexp.py` builds them with `solution.py` embedded.
- **Why on Kaggle:** every tape since 08-21 is mounted there, as on the bot. Locally tapes start on 09-26 (4dq reaches 34-47 days).
- **Arms:** v10's features and settings with 3 CatBoost seeds; labels (`train_archive.csv` + `train.csv`), wallet tapes and track records from `test day - W` days: **W30** (reference), **W45** (= v11's window), **W60**, **WALL** (everything since 08-21: 70-83 days on these test days).
- **Test days:** 10-30..11-12 (the 4do days), split over several kernels.
- **Rule:**
  - Each longer window is compared with W30 from the same kernel: per-day AUC gain over levels 3/4/5/7, 90% day-bootstrap; pass = interval above 0 and pnl not more than 5 units worse.
  - Among passing windows the one with the highest mean gain is the candidate. If its gain over the next shorter passing window has an interval that includes 0, the shorter window is taken (less regime risk, less run time).
  - Run time counts: the kernel prints the seconds per arm on 4 cores. The bot allows one hour and the archive grows by a day every day; a window whose fit could not finish with a wide safety factor is not eligible, whatever its AUC.
- A smoke kernel (5 labelled days, one fold) runs first to check paths and library versions; it produces no result.

## 4ds. Status at 13:55 UTC, 11-15: runs in progress, waiters stopped (2026-11-15)

- **4do fits (local):** two workers still running, 10 of 14 days done (`cache/u/fit/`, logs `runs/scratch41_A.log`, `_B.log`). When they end: `.venv/bin/python scratch41.py score`.
- **Low memory (14 of 15 GB):** Claude Code stopped the three background waiters. Not started, to be run by hand:
  - 4dq: `NT=6 .venv/bin/python scratch41.py fitwl` (one process, after the 4do workers end), then `score` again;
  - 4dr: for k in a b c d e: `.venv/bin/kaggle kernels output dataarthur/pod-exp-window-$k -p runs/kexp/dl_$k`, copy `W*.parquet` to `runs/kexp/out/`, then `.venv/bin/python score_kexp.py`. The five Kaggle kernels run on Kaggle and do not depend on the laptop.
- No result has been read yet for 4do, 4dq or 4dr.

## 4dt. Result of 4do: S passes, U1 passes, U2 fails the pnl guard, F rejected (2026-11-15)

14 test days 10-30..11-12 (5,407 test tokens), `scratch41.py`, about 100 minutes with two workers. Leak check passed before the run.

| comparison | mean per-day AUC gain, 90% | days > 0 | pnl (v10 rule) | pnl difference, 90% | rule |
|---|---|---|---|---|---|
| **S:** 10 CatBoost seeds vs 1 | **+0.0015 [+0.0002, +0.0026]** | 12/14 | +0.92 (40 trades) vs +0.92 (44) | -0.00 [-10.31, +9.70] | **pass** |
| **F:** day-start record cut in training vs base | **-0.0060 [-0.0094, -0.0027]** | 4/14 | -4.03 (36) vs +1.92 (39) | -5.94 [-15.83, +1.70] | **fail** |
| **U1:** + 12 wallet features vs base | **+0.0069 [+0.0012, +0.0129]** | 9/14 | +2.77 (40) vs +1.92 (39) | +0.86 [-10.52, +11.67] | **pass** |
| **U2:** U1 + fingerprints + failed-tx vs base | +0.0086 [+0.0028, +0.0148] | 10/14 | -7.37 (37) vs +1.92 (39) | -9.29 [-24.29, +5.09] | **fail** (pnl guard) |

- **S:** the gain is larger than on the cached 40 days (+0.0005 for 3 seeds). Adopted for the next version: 10 CatBoost seeds.
- **U1:** gain per level tp 3 +0.0063, tp 4 +0.0040, tp 5 +0.0084, tp 7 +0.0091; present inside each family (LightGBM +0.0034, ExtraTrees +0.0072, CatBoost +0.0037). For scale, CatBoost as a third family gave +0.0044 and the longer window +0.0047. **By the registered rule U1 is taken.**
- **U2:** the AUC interval is above 0 and its point gain is higher than U1's, but pnl is 9.29 below base, past the 5-unit guard. With 37-40 trades the pnl interval is wide ([-24.29, +5.09]). Not adopted; a near miss that may be re-tested on later days only.
- **F:** clearly worse, most at the high levels (tp 7 -0.0148). Fresher records in training help more than matching the test-day cut. Rejected; Petro S reports the same for his model.
- All arms earn about zero on these cold days (base +1.92 on 39 trades in 14 days), as 4dn found.
- **Next:** the window results (4dq local, 4dr Kaggle), then one combined check of the planned v12 (v10 + U1 + 10 CatBoost seeds + the chosen window) on the same days before the notebook is built.

## 4du. Pre-registration: combined check of the planned v12 on Kaggle (U1 features at each window) (2026-11-15)

- **Purpose:** the check required by 4do/4dt before a version is built, and a replication of U1 on Kaggle's library stack (pandas 2.3.3, LightGBM 4.6.0, scikit-learn 1.6.1, CatBoost 1.2.10; local: 3.0.6, 4.7.0, 1.9.1, 1.2.10). Not a new selection.
- **Arms:** U30, U45, U60, UALL = the 4dr arms with the 12 U1 columns appended (`solution_v12.py` embedded; `build_kexp.py --u`), same test days 10-30..11-12, same seeds and settings. They are compared with the 4dr W arms day by day.
- **Reading, fixed now:**
  - Replication: U30 vs W30. Reported with its interval; U1 stays adopted unless the interval lies entirely below 0.
  - v12 check: with W* the window chosen by the 4dr rule, U(W*) vs W30 must have its AUC interval above 0, U(W*) vs W(W*) must have a point gain ≥ 0, and the pnl of U(W*) must not be more than 5 units below W30's. If the check fails, v12 falls back to the passing parts only (the window alone or U1 at 30 days), whichever has the higher gain over W30.
- `solution_v12.py` (draft, `WINDOW_DAYS` not final) was written by a Sonnet agent; `check_v12.py` confirms its 12 columns equal `scratch41_feats.u_features` on the 11-12 fold (max difference 0) and that the full run works (91 features, 348 s locally with 10 CatBoost seeds at 30 days while another job was running).

## 4dv. 14:43 UTC, 11-15: second low-memory stop; 4dq left unfinished (2026-11-15)

- Claude Code stopped all three background commands again when the system ran critically low on memory: the local 4dq fit (`scratch41.py fitwl`, one process with 8 threads) and the two Kaggle watchers. The fit itself was the memory user: windows of up to 47 days with the fingerprint table loaded.
- **4dq is unfinished: 5 of 14 days fitted (`cache/u/fit/WL_*.parquet`), no score read.** It is not restarted. 4dr on Kaggle covers the same question with more history (30 / 45 / 60 / all days) and does not use the laptop's memory; 4dq stays open and is reported as not completed.
- **Kaggle at 14:45 UTC:** `pod-exp-window-e` complete and downloaded (days 11-11, 11-12); `window-a..d` running; `windowu-a` running; `windowu-b..e` built in `runs/kexp/u{b..e}` but not pushed (limit of 5 batch CPU sessions).
- **Kaggle timings (4 cores, 3 CatBoost seeds, fold + fits):** W30 269 s, W45 436 s, W60 600-613 s, WALL (83 days, 45,000 rows) 877-911 s; features for all 85 days 437 s.
- To continue by hand: push `runs/kexp/ub..ue` when slots free (`.venv/bin/kaggle kernels push -p runs/kexp/ub`), fetch outputs as in 4ds, then `.venv/bin/python score_kexp.py`.

## 4dw. Result of 4dr: no longer window passes on the cold days; the window stays at 30 days (2026-11-15)

Five private Kaggle kernels (`pod-exp-window-a..e`), 14 test days 10-30..11-12, every tape since 08-21, Kaggle's library stack.

| comparison | mean per-day AUC gain, 90% | days > 0 | per level (tp 3 / 4 / 5 / 7) | pnl difference, 90% | rule |
|---|---|---|---|---|---|
| W45 vs W30 | +0.0018 [-0.0025, +0.0058] | 8/14 | +0.0046 / +0.0025 / +0.0010 / -0.0010 | +4.86 [-1.78, +11.59] | fail |
| W60 vs W30 | -0.0027 [-0.0075, +0.0017] | 6/14 | +0.0003 / +0.0001 / -0.0049 / -0.0064 | +4.01 [-5.48, +13.03] | fail |
| WALL vs W30 | -0.0025 [-0.0097, +0.0042] | 6/14 | -0.0006 / -0.0039 / -0.0039 / -0.0017 | +9.81 [-3.60, +22.35] | fail |
| W60 vs W45 | **-0.0045 [-0.0084, -0.0010]** | 5/14 | | -0.84 | |

- Pnl under the v10 rule: W30 -3.48 (39 trades), W45 +1.37 (34), W60 +0.53 (25), WALL +6.33 (30). All within noise of each other.
- **No window passes, so by the 4dr rule the window stays at 30 days.** v11 (45 days) is not adopted either.
- Reading: in October (4cg) extra days came from the same hot regime and helped. Now the extra days are the hot September-October market and the test days are cold; beyond 45 days the old data hurts (W60 vs W45 is below 0). A longer window is a regime bet, not a free gain.
- W30 on Kaggle gives -3.48 on 39 trades; the local base arm (3 seeds) gave +1.92 on 39. Same data and seeds, different library versions: one more measure of how much the pick set moves between software stacks.
- 4dq (local WL, 34-47 days) was restarted on the user's word at 14:47 UTC with the U tables unloaded; its result is reported when it finishes, for the record.
- **v12 = v10's 30-day window + U1 + 10 CatBoost seeds.** The 4du check for it is U30 vs W30 on Kaggle (kernels `pod-exp-windowu-a..e` running).

## 4dx. Result of 4dq (local WL, 34-47 days): fails the signal rule; pnl better; not adopted (2026-11-15)

- 14 days 10-30..11-12, restarted run with the U tables unloaded: **WL vs base: AUC gain -0.0006, 90% [-0.0048, +0.0035], 8/14 days: fail.** Per level: tp 3 0.6699 vs 0.6626, tp 4 0.6834 vs 0.6827, tp 5 0.7060 vs 0.7121, tp 7 0.7224 vs 0.7266.
- Pnl: WL +11.65 (33 trades, hit 0.303) vs base +1.92 (39 trades, hit 0.256); difference +9.73, 90% [+1.90, +18.45].
- The Kaggle arms show the same pattern (4dw): no AUC gain, pnl +4.0 to +9.8 with fewer trades. The four comparisons share the same 14 days, so they are one observation, not four.
- Exploratory split (not a test): swapping only P, only the miss model or only the base rates between the short and long windows does not isolate the pnl difference (local: P long with the rest short +5.95 on 31 trades; H long with the rest short -2.78 on 39). With 30-40 trades the pnl difference is a handful of tokens.
- **Decision by the rule: not adopted (pnl alone never decides).** v11 (45 days) stays a candidate in the forward test, where it is also ahead of v10 on pnl so far (+2.47 vs -2.69 on 4 immediate days).
- `predict_all.py` now also predicts **v12** (`solution_v12.py`: 30-day window, U1 features, 10 CatBoost seeds) after each pull.

## 4dy. v12 notebook built and verified; trial prediction (2026-11-15)

- **v12 = v10 (30-day window, shrink 0.7, margin 0.2) + 12 U1 wallet features + CatBoost averaged over 10 seeds.** `solution_v12.py` → `build_nb.py` → `solution_v12.ipynb` (12 cells, sha256 `d0adfc9130640816...`). 91 features.
- Check on the current data (window 10-15..11-13, test day 11-14, 259 tokens): script run 229 s, notebook executed with nbconvert 231 s, **submissions identical** (259 rows). Static scan clean (no network, shell, pickle or installs; no file written except the submission).
- **Trial prediction for test day 11-14: 0 takes.** The best EV is 0.123 (next 0.022), far below the 0.2 margin, so no near-tie. v10 predicted 1 take on the same data and the bot's v10 took 2.
- Not sent yet: the 4du check (U30 vs W30 on Kaggle) is still running.

## 4dz. Result of 4du: U1 replicates on Kaggle; v12 check passes; notebook sent for upload (2026-11-15, 20:10 UTC)

Five private kernels `pod-exp-windowu-a..e`, same 14 days, Kaggle's library stack.

| comparison | mean per-day AUC gain, 90% | days > 0 | per level (tp 3 / 4 / 5 / 7) | pnl difference, 90% |
|---|---|---|---|---|
| **U30 vs W30** | **+0.0068 [+0.0018, +0.0120]** | 10/14 | +0.0045 / +0.0041 / +0.0079 / +0.0108 | +7.26 [+1.29, +13.76] |
| U45 vs W45 | +0.0044 [-0.0010, +0.0104] | 7/14 | | -5.51 [-18.80, +5.25] |
| U60 vs W60 | +0.0037 [-0.0026, +0.0101] | 8/14 | | +2.32 [-11.52, +14.90] |
| UALL vs WALL | +0.0020 [-0.0041, +0.0080] | 6/14 | | -14.81 [-41.39, +4.75] |

- **Replication:** U1 at 30 days gives +0.0068 on Kaggle's stack against +0.0069 locally (4dt), with the interval above 0 both times. Pnl U30 +3.77 (39 trades, hit 0.333) vs W30 -3.48 (39 trades, hit 0.205).
- **v12 check (W\* = 30 days by 4dw):** U30 vs W30 interval above 0, point gain ≥ 0, pnl not worse. **Passed.**
- U1's gain shrinks as the window grows (+0.0044, +0.0037, +0.0020), in line with 4dw: old hot-market labels dilute the records.
- **`solution_v12.ipynb` (sha256 `d0adfc9130640816...`) sent to the user for upload at 20:10 UTC (01:40 IST 11-16).** Predicted trial: 0 takes if the bot's test day is 11-14 (4dy). The upload and `/use` are the user's.
- Evidence summary for v12 over v10: S +0.0015 [+0.0002, +0.0026] (4dt) and U1 +0.0069 / +0.0068 (two stacks), all on 14 cold days never used for selection. On those days every arm earns about zero, so the expected effect on the league score in a cold market is small; the gain should show when the market offers picks.

## 4ea. v12 bot trial matches; the bot reports "Ranked version: v11" (2026-11-16, ~02:30 IST)

- **Bot reply to the v12 upload:** "Registered: v12. Run: ok: 259 rows, 0 takes"; look-ahead check passed (answers unchanged when later tokens of the day are removed, 3 cuts); train 10-15..11-13; test day 11-14; **trial score +0.0000, 0 takes of 259** (buy-all at 5x: -146.4). **Prediction was 0 takes: match.** The run finished inside the bot's limit with 10 CatBoost seeds.
- **Open point:** the same reply says "Ranked version: v11 (your choice via /use)". Our records have v10 pinned since 10-15 and v11 (45-day window) as "not uploaded". The bot numbers uploads in order, so an 11th file was uploaded and pinned at some time we did not log. Asked the user which file and when.
  - If v11 = `solution_v11.ipynb`, the bot rows since that upload belong to v11, not v10. The saved takes cannot tell the two apart (10-31: bot 8, shared with local v10 8 and v11 7; 11-01: bot 15, shared 12 and 13; 11-05: bot 1, local v10 0 and v11 1 with the same token and tp).
  - Until `/use v12` (or `/use latest`) is sent, v12 is registered but not ranked.

## 4eb. Routine 11-17; where the league gap comes from (exploration, not a test) (2026-11-17, 07:00 UTC / 12:30 IST)

**Routine.**
- No new refresh yet today (Kaggle's train.csv is still the 11-16 06:28 UTC one). Newest standings page: test day 11-15, **us +0.00 on 0 takes, shown 46th of 195**. That place is a tie: 114 entrants scored 0.00 (places 8 to 121); 7 were positive, 74 negative. 11-14 (`ranking_history`): -2.00 on 2 takes, 146th of 194.
- The 11-16 daily job stopped before v12 (no end line in `runs/auto_2026-11-16.log`; the laptop most likely slept). v12 for 11-15 was run today on the same tapes (no pull in between): **0 takes**, best EV 0.039 (v10: 0 takes, best EV 0.021). `predict_all.py` now runs v12 and v11 right after v10.
- Open points from 4ea are unchanged: the user has not yet said whether `/use v12` was sent, or when the bot's v11 was uploaded.

**League position (`ranking_history` + the 11-15 page, entrants present on every day of the window).**

| window | us | place | 1st | 5th | 10th |
|---|---|---|---|---|---|
| 11-02..11-15 (14 days) | +1.14 on 15 takes | 26th of 148 | +15.83 | +9.78 | +6.74 |
| 10-16..11-15 (31 days) | +2.07 on 40 takes | 12th of 92 | +17.25 | +8.27 | +3.00 |
| 11-09..11-15 (7 days) | -2.00 on 2 takes | 88th of 174 | +15.88 | +8.56 | +1.98 |

**The 14-day table was decided on two days.**
- The top 10 of 11-02..11-15 made on average **+12.8 on 11-02 and 11-03 together and -2.8 on the other twelve days**. Examples (two days / other twelve): andrewshivalin +19.1 / -3.3, viktorparamonov +15.6 / -3.3, nguyenchicuong +16.4 / -5.2, emoslut +16.5 / -8.3, quantative +25.7 / -16.0. Only gunratnaborkar and grit77 earned outside those days (+9.6, +10.6).
- Us: +5.8 on the two days (42nd of 148; 0 takes on 11-02, 5 takes +5.8 on 11-03) and -4.66 on the other twelve (49th of 148).
- League-wide, of the entrants who traded: 11-02 55% positive, 11-03 71% positive (median +0.28 per take); 11-04..11-14 23% positive, median -0.58 per take.
- The window start matters: on 10-30, just outside it, andrewshivalin scored -30.3 on 35 takes and forneuroparadigm -17.8 on 35. viktorparamonov is the steady one: 10-30..11-03 = +5.8, +4.1, -4.6, +10.5, +5.1 (+20.9 on 47 takes); ours +6.0 on 28.

**What our model did on those days (cached 4do fits, `cache/u/fit`, 14 days 10-30..11-12, 3-seed CatBoost; these days were already used as test days, so this is description only).**
- 11-02, U1 arm (v12's features): the ten highest-EV tokens hit 3x 7 times, but the best EV was 0.13, so 0 takes at margin 0.2. At margin 0.1 it takes 5 for +8.5; 11-03: 9 takes for +7.2.
- Over all 14 days margin 0.1 does not pay: U1 +1.93 on 102 takes against +2.77 on 40 at margin 0.2 (base arm -1.65 on 90 against +1.92 on 39). The two warm days give +15.7 and the other twelve give it back (-13.8). Margins 0.15 / 0.05 / 0 give -9.4 / -19.3 / -47.6. A lower fixed margin adds spread (sd of a 14-day sum 16.5 against 9.0), not mean.
- The leaders differ from "our model at margin 0.1" on the cold days, not on the warm ones: andrewshivalin took 24 trades on 11-02/11-03 and 7 in the next twelve days; nguyenchicuong 38 and then 14. Their trade count follows the day; ours at a fixed lower margin does not.
- Calibration at the top on these days (U1 arm): predicted P(3x) 0.35-0.40 → realised 0.26 (198 tokens); 0.40-0.50 → 0.37 (81 tokens). Break-even at tp 3 needs about 0.37. The top bin is at break-even; no bin has a clear edge.

**Reading.**
- The daily place on a zero-take day says nothing. Over 14 days we are 26th, over 31 days 12th.
- The distance to the top 5 is two warm days on which several entrants traded 8-20 times at 50-70% hit rates while v10 sat out, and on which our own ranking was good but under the margin.
- AUC gains of the size we have been testing (+0.002 to +0.007) do not address this. The open question is what makes the steady leaders' models open up on a warm day and stay shut on a cold one. viktorparamonov's v11 is public (`public_nbs/new_1115/`), which makes that question answerable: run it bot-like on 11-01..11-04 and compare its picks and probabilities with ours token by token.

**Candidate next steps (nothing registered; the user picks).**
- R: replicate the released viktorparamonov v11 (and emoslut league v6) on Kaggle for 10-30..11-04 plus cold days, check against their bot rows, compare picks with v12's. Exploration first; any change it suggests is then registered and tested on 11-13 onward only.
- T: levels 10 and 20 (4dn item 5), not yet tested in survival form.
- Margin 0.1 as a pure spread bet for the prize table (top 10, positive only): no gain in mean on these 14 days; a strategy choice, not an edge.

## 4ec. Pre-registration: R, replay of the released league notebooks on Kaggle (exploration; no adoption rule) (2026-11-17, ~08:00 UTC, before running)

The user confirmed on 11-17 that **v12 is in use on the bot** (`/use v12` sent) and chose step 2 of 4eb ("start with step 2").

**What.** Run two released league notebooks unchanged, as the bot would have run them, on past test days, in private Kaggle kernels (`build_krep.py`, kernels `pod-rep-vp-*` and `pod-rep-emo-*`):
- viktorparamonov v11 (`rl_run`: 69 transaction/curve/launch features + reputation, fingerprint, wallet-list and holder features; LightGBM 3 seeds + CatBoost per level 3/4/5/7/10; Platt calibration on out-of-fold predictions of the last 14 training days; constant miss payoff per level; buy when EV > 0.1);
- emoslut league v6 (three LightGBM ensembles on tape, launch, creator/buyer reputation and 14-day wallet-profile features; levels 3/4/5/6/8; constant miss payoff; buy at tp 7 when the best EV > 0.35).

**Folds.** For test day D: `train.csv` = labels (`train_archive.csv` + `train.csv`) with `D - 30 days <= mt <= D - 2 h`; `test.csv` = the tokens of D; tapes up to D (all earlier days for viktorparamonov, D-45 onward for emoslut, whose features do not reach further back). Tapes hold nothing after migration + 60 s on any day, so a replay sees what the bot saw. The notebook code is executed as released; the only edits are the data path and a wrapper that records viktorparamonov's uncalibrated probabilities.

**Days.** 10-30..11-12, the 14 days of 4do, so the per-token outputs can be set against the cached base and U1 fits. These days are already used. **11-13 onward is not replayed** and stays reserved for whatever test comes out of this.

**Reported (description only, nothing is adopted from this step).**
1. Reproduction: takes and pnl per day against the entrants' own bot rows in `ranking_history` (their live version on those days may differ from the released one).
2. Against our U1 arm on the same tokens: per-day AUC per level, hit rate and payoff of each model's top picks, overlap of picks, and the same for the average of the two models' probabilities.
3. Where their trade count comes from on 11-02 / 11-03 against the cold days: uncalibrated against Platt-calibrated probabilities, the constant miss payoff against our per-token miss model, level 10, and the margin.

**After it.** Any change this suggests (blend, calibration step, miss payoff, level set) is registered separately with a signal metric and a pnl guard, and tested on 11-13 onward only.

## 4ed. Result of 4ec (R): the released notebooks replayed on 10-30..11-12; they are not better models (2026-11-17, 11:20 UTC)

Eighteen private Kaggle kernel-days (`pod-rep-emo-*`, `pod-rep-vp-*`; viktorparamonov 43 min per day, emoslut 8 min), full output in `runs/kexp/score_krep_1117.txt` (`score_krep.py`). Description only, as registered.

**1. Reproduction.** Replay against the authors' bot rows over the 14 days:
- emoslut v6: 91 takes, +10.84 against 94 takes, +9.97; 10 of 14 days identical.
- viktorparamonov v11: 77 takes, +5.67 against 70 takes, +16.98; cold days identical (11-06, 11-09, 11-10, 11-12), warm days differ by 1-3 units (11-02: 5 takes +8.1 against 8 takes +10.5) and 11-04 has 8 takes against 1. The released notebook is the live one or close to it; the remaining gap is the size of seed noise.
- Ours on the bot (v10/"v11" at the time): 36 takes, +3.37. Our U1 arm with the v10 rule: 40 takes, +2.78.

**2. Signal (per-day AUC, levels 3/4/5/7, gain against U1, 90% day-bootstrap).**

| model | tp 3 | tp 4 | tp 5 | tp 7 | gain vs U1 | days > 0 |
|---|---|---|---|---|---|---|
| U1 (v12's features) | 0.669 | 0.687 | 0.721 | 0.736 | | |
| viktorparamonov (raw) | 0.666 | 0.677 | 0.707 | 0.725 | -0.009 [-0.021, +0.003] | 6/14 |
| emoslut (3/4/5) | 0.663 | 0.670 | 0.696 | | -0.016 [-0.030, -0.002] | 4/14 |
| mean of U1 and viktorparamonov (calibrated) | 0.672 | 0.686 | 0.723 | 0.746 | **+0.004 [-0.001, +0.008]** | 10/14 |
| mean of U1, viktorparamonov, emoslut (3/4/5) | 0.674 | 0.688 | 0.723 | | +0.003 [-0.004, +0.010] | 9/14 |

Our probabilities rank tokens at least as well as both released notebooks. The two-model mean is a near miss.

**3. Decisions (14 days, takes / pnl).** U1 v10 rule 40 / +2.78; viktorparamonov as run 77 / +5.67; emoslut as run 91 / +10.84 (tp 7 only, 11 hits of 91). Differences of 3-8 units over 14 days are inside the noise measured in 4dn.
- viktorparamonov's Platt step does what our shrink does: on his raw probabilities his own rule would take 392 trades for -80.7 (margin 0.1) or 267 for -26.0 (0.2); calibrated, 77 for +5.7. Without our shrink: 78 takes, +4.2 (margin 0.2), 143 takes, -7.1 (0.1).
- Our per-token miss model H matters: the v10 rule with his constant miss payoff instead of H gives 59 takes, -7.8 (margin 0.2) and 154, -11.4 (0.1).
- Mean of U1 and his calibrated P, with H: 35 / -0.37 (0.2), 73 / +4.27 (0.1).

**4. 11-02.** He took 5 (+8.1), emoslut 6 (+0.7), we took 0. Our top 10 by EV hit 3x 7 times, his 6. His calibrated EV crossed 0.1 on 5 tokens; ours crossed 0.2 on none and 0.1 on 5 (3 shared with his). On this day the difference was the margin, not the ranking.

**5. Top of the ranking by P alone (pooled, exploratory).** Top 5 per day by P3: U1 hit 3x 28.6%, his calibrated P 30.0%, the two-model mean 32.9%; payoff at tp 3 -15.0 / -6.0 / -3.0. Blend minus U1, top 5 at tp 3: +12.0, day-bootstrap [+5.4, +19.4]; at top 10 the difference vanishes (-1.9, [-18.2, +16.2]). One sample of 14 days, selected after looking.

**Reading.**
- The leaders do not have a better model. On the same tokens our probabilities rank as well or better; their 14-day totals are 3-8 units above ours, within noise.
- The two-model mean is the only lead (signal +0.004, 10/14 days, best top-5 hit rate). It is a near miss on used days, so by the rules it can only be adopted after a test on new days.
- Running his pipeline inside our notebook costs about 43 minutes per day on Kaggle; by the 4-to-1 Kaggle-to-bot ratio (11-15 note) about 11 minutes on the bot, plus v12's 4. It fits the one-hour limit with room, but it is a large code import.

## 4ee. Pre-registration: B = mean of v12's and viktorparamonov's probabilities, on 11-13 onward (2026-11-20, 19:55 UTC / 01:25 IST 11-21, before running)

Approved by the user on 11-21 IST ("continue", in reply to the 4ed pathway steps 1-3). The laptop was off 11-17..11-20, so the forward predictions for 11-17..11-19 were not made.

**Arms (per test day, bot-like folds as in 4do: 30-day window, last 2 h cut, tapes only inside the window for our features).**
- **U1** = our 91 features (v12's), CatBoost seeds 0-2 averaged (as in 4dt/4dz), P_k = mean of LightGBM, ExtraTrees and CatBoost for k in 3/4/5/7. Run as the `U30` arm of `build_kexp.py --u` on Kaggle.
- **B** = for k in 3/4/5/7, P_k = (P_k(U1) + P_k(vp)) / 2, where P_k(vp) is viktorparamonov v11's Platt-calibrated probability, from the unchanged released notebook replayed for the same day (`build_krep.py vp`).
- Both arms go through the v10 rule unchanged: shrink 0.7 for k >= 4, non-increasing in k, per-token miss model H from the U1 fit, margin 0.2.

**Test days.** Every fully labelled day from 2026-11-13 on that is available by the decision on 11-25 (expected 11-13..11-23; 11-13..11-18 can be run now). None of these days has been used for anything except bot rows and forward predictions of other versions.

**Rule (fixed now).**
- Signal: mean per-day AUC gain of B over U1, averaged over levels 3/4/5/7, 90% day-bootstrap (2000 draws, seed 0). Pass if the interval is above 0.
- Pnl guard: B's pnl under the v10 rule must not be more than 5 units below U1's over the test days.
- If both hold, v13 = v12 + B is built and uploaded (step 3 of 4ed); otherwise v12 stays. Fewer than 6 test days by 11-25: no adoption.
- Reported, not deciding: B and U1 at margin 0.1; top-5-per-day hit rate at 3x.

**Engineering in parallel (no decision content):** a v13 notebook with viktorparamonov's pipeline embedded, timed on Kaggle, so that it can be uploaded on 11-25/26 if B passes.

## 4ef. Status 11-20 (20:30 UTC / 02:00 IST 11-21): kernels for 4ee running; v13 built; league (2026-11-20)

- Laptop was off 11-17..11-20; the 11-20 refresh was pulled by the timer at wake-up (window 10-20..11-19, test day 11-19). Disk 1.7 GB free.
- **Bot rows (`ranking_history`):** 11-13 0 takes (64th), 11-14 -2.00 on 2 (146th), 11-15 0, 11-16 0, 11-17 -1.00 on 1 (170th of 205), 11-18 0. Standings page 11-19: 0.00, 134th (a tie at 0). v12 counts from 11-16 or 11-17 (upload around 21:00 UTC 11-15).
- League 11-05..11-18 (14 days, 160 entrants present every day): us -6.97 on 10 takes, 83rd; 1st +20.93, 10th +1.37. Daily best scores 11-16 +12.37, 11-18 +16.01; 7-25 entrants positive per day.
- **4ee kernels pushed 19:58 UTC:** `pod-exp-windowu-f1` (U30 arm, 11-13..11-17), `pod-rep-vp-fa/fb/fc` (viktorparamonov, same days). Kaggle's labels at this refresh are complete to 11-17 (11-18 stops at 22:00), so 11-18 joins after the next refresh.
- **v13 (`solution_v13.py` / `.ipynb`, sha256 `17338571748c3eeb...`)**: v12 + viktorparamonov v11's code embedded verbatim and run in its own namespace first; on the test day P_k = (ours + his calibrated) / 2 before the shrink; falls back to v12's P if his code fails or covers < 95% of the test tokens. Unit-checked on synthetic inputs (Sonnet agent; reviewed). Timing and a real-data run: private kernel `pod-v13-check` on today's data (test day 11-19). Not adopted: waits for the 4ee result.
- **Disk cleanup (user: "delete whatever u can", 11-21 IST):** removed local tapes 09-26..10-04 (2.9 GB; the longest window in use, v11's 45 days, starts at 10-05 or later; experiments now run on Kaggle, which mounts every tape), `cache/sniper` (4cx, rejected), `cache/wallet_part.parquet`, the 4do feature/pair caches in `cache/u` (fits in `cache/u/fit` kept), `cache_old_window`, `data_old`, `subs_stale`, `runs/wt_run`, `runs/rb_*`, `runs/nocb_*`, `runs/av_solution_*`. Free space 1.6 GB → 6.5 GB. Local `scratch41.py` re-runs would now need the feature caches rebuilt and tapes from 10-05 only.

## 4eg. v13 run time on Kaggle: 52 min, too close to the bot's hour; window-limited tapes being checked (2026-11-20, 21:00 UTC)

- `pod-v13-check` (notebook, today's data, test day 11-19, 275 tokens): **3,114 s total**; viktorparamonov's part 2,423 s (reputation features 804 s, reading every tape since 08-21; OOF calibration folds about 1,000 s), ours 667 s. 275 of 275 tokens blended; **0 takes** (local v12 forward prediction for 11-19 also 0).
- The organisers give 4 cores, 31 GB, one hour, the same as a Kaggle CPU kernel, so Kaggle time is the safe estimate of bot time. 52 minutes leaves no margin, and the reputation step grows with every new tape day. **v13 is not uploadable as it stands.**
- Check started (`build_krep.py vpw`, kernels `pod-rep-vpw-a/b`): the same replay with only the last 31 days of tapes mounted, on 11-13..11-17. It measures the time saved and how far his probabilities move. Only his "fresh wallet" fingerprint flag uses tapes outside the window (first-seen time of a wallet). If the probabilities barely move, v13 would mount his code on the window's tapes only (patching his `day_files`), and the 4ee test would be scored with the vpw probabilities, the arm that would then be shipped.
- Score for the 4ee test stays as registered; which vp variant enters it is decided from the timing check before any test day is scored for the decision.

## 4eh. Window-limited tapes save no time; 4ee keeps viktorparamonov's code as released (2026-11-20, 22:45 UTC / 11-21 04:15 IST)

- `pod-rep-vpw-a/b` (31 tape days mounted) against `pod-rep-vp-fa/fb/fc` (all tapes), same test days 11-13..11-17:

| day | vpw s | vp s | P3 corr | P5 corr | takes vpw / vp |
|---|---|---|---|---|---|
| 11-13 | 2,159 | 1,742 | 0.976 | 0.976 | 2 / 2 |
| 11-14 | 2,074 | 2,308 | 0.966 | 0.980 | 3 / 4 |
| 11-15 | 2,076 | 2,399 | 0.955 | 0.944 | 0 / 0 |
| 11-16 | 1,995 | 1,634 | 0.973 | 0.981 | 1 / 0 |
| 11-17 | 2,046 | 2,278 | 0.969 | 0.962 | 0 / 2 |

- The reputation step drops only from 510-560 s to about 445 s. The rest (transaction table about 600 s, 14 calibration folds about 1,000 s) does not depend on the tapes, and Kaggle's machine speed varies by ±20%, which is more than the window saves. The probabilities also move (correlation 0.95-0.98).
- Decision (made before any 4ee day was scored): **the 4ee test uses the full-tape vp probabilities**, his code as released. vpw is dropped.
- The run-time risk is handled by changing how v13 runs, without touching any probability. v13 will run v12 first and write its submission. It then runs his code under a hard deadline (an alarm at a fixed total elapsed time). Only if his code finishes in time does v13 blend and overwrite the submission. If the alarm fires, the day is plain v12. This needs v12's probabilities and H kept from the first pass, so the second decision does not refit anything.
- **Interim 4ee score, 5 of the 6 days needed (11-13..11-17), reported only**: B against U1, per-day AUC gain **−0.0051, 90% [−0.0145, +0.0042]**, positive on 1 of 5 days. Mean AUC by level, U1 / B: k3 0.637 / 0.647, k4 0.621 / 0.623, k5 0.658 / 0.627, k7 0.642 / 0.640. The blend helps at 3x and hurts at 5x. Pnl at margin 0.2: both −1.00 (1 take each). His pipeline as run: 8 takes, +1.40 (pnl only, not a criterion). The rule needs at least 6 days, so the decision waits for 11-18 (and later days, through 11-25). The v13 deadline restructure is built only if B passes.

## 4ei. 4ee result on 7 test days: the blend fails; v12 stays (2026-11-22, 17:30 UTC / 23:00 IST)

- Days 11-13..11-19 (7 days; 11-18 and 11-19 added after the 11-22 pull, kernels `pod-exp-windowu-f2`, `pod-rep-vp-g/h`). Registered rule applied unchanged (`score_b.py`).
- **B vs U1 per-day AUC gain −0.0059, 90% [−0.0128, +0.0006], positive on 1 of 7 days. RULE (4ee): not passed.** Pnl at margin 0.2: both −1.00 (1 take each). Mean AUC by level, U1 / B: k3 0.630 / 0.638, k4 0.624 / 0.622, k5 0.627 / 0.602, k7 0.634 / 0.631. The blend adds a little at 3x and costs at 5x.
- Reported only: his pipeline as run took 8 trades for +1.40 over the 7 days (the +1.40 is from days 11-13 and 11-14); margin 0.1: 2 takes, −2.00 for both arms; top-5 hit at 3x 2.2 (U1) against 2.0 (B).
- **Decision: v13 (blend) is not adopted; v12 stays ranked.** The mean is negative and the interval's top is +0.0006, so more days up to 11-25 cannot reasonably turn it into a pass; 11-20 onward is not scored for this decision. `solution_v13.*` stays in the repo as a record, not a candidate. The deadline restructure is not built.
- 11-21 (pulled late on 11-22 04:34 UTC after the 11-21 refresh was missed): v12 predicts 0 takes on 270 tokens; the bot row for 11-21 was 0 takes, +0.00.

## 4ej. Decision-layer exploration for a cold market; registered split (2026-11-22, 18:30 UTC / 11-23 00:00 IST)

Context: v12 took 3 trades in the 7 days 11-14..11-20; the leaders' trade count follows the day (4eb) and ours at a fixed margin does not. The model's ranking is not the open question (4ed); the decision layer is.

- Data: `runs/dec/table.parquet` (7,645 tokens, 21 days 10-30..11-19, the U1/v12-like arm with 3 CatBoost seeds; `runs/dec/lib.py` reproduces the 4eb numbers exactly: +2.775 on 40 takes at margin 0.2, +1.927 on 102 at 0.1 for 10-30..11-12).
- **Split:** ideas are explored and every parameter fixed on **10-30..11-12 only** (the days that motivated them, description, not evidence). Each idea ends as one frozen rule spec. **11-13..11-19 is not touched** by exploration; it is the confirmation set, together with every later labelled day (11-20 onward).
- **Three explorations (Sonnet agents, read-only on the table):** (A) a day gate: margin by a day-level statistic of the day's own predictions (no labels); (B) a per-day take budget (top-n by EV, n by day); (C) level-specific margins / level restriction.
- **Rule for adoption (registered now, applies to any frozen rule X against v12 = margin 0.2):** X must (1) be fully specified from information available at decision time, with no parameter picked on 11-13 onward; (2) on 11-13 onward, not lose more than 1.0 pnl against v12 in total and change the trade count by at most +25 trades on the confirmation days; (3) on 10-30..11-12 reproduce a gain over v12 that is not carried by one day (dropping the best single day keeps pnl ≥ v12's); and (4) have a mechanism that makes sense a priori. Because the confirmation days are cold, passing (2) shows only that X does not bleed when the market is cold; it does **not** show X wins when it is warm. **A rule that passes is adopted only with the user's yes, as a documented bet on a warm market, never as evidence of edge.**

## 4ek. Exploration results (10-30..11-12 only) and the held-out look (2026-11-22, 19:30 UTC / 11-23 01:00 IST)

Frozen rules (files in `runs/dec/{A,B,C}/`, not committed; `runs/` is ignored):

| rule | 10-30..11-12 pnl / takes (v12: +2.77 / 40) | drop-best-day | verdict of its author |
|---|---|---|---|
| A: margin 0.1 if mean of the day's top-10 best EV ≥ 0.10 else 0.2 | +9.22 / 92 | without 11-02: +0.72; without 11-02 and 11-03: −6.48 (v12 +0.37) | two-day luck; the statistic mostly dates the day (s decays over time) |
| B: top-10 per day by best EV, each EV > 0.10 | +15.58 / 70 | without best day +7.08 (v12 −3.43) | one cell of 45 (median cell −2.4), leave-one-day-out +0.58 < v12; two days carry it |
| C: v12 at margin 0.2, levels {3,4} only (never tp 5 or 7) | +8.50 / 33 | without best day +2.30 (v12 −3.43) | direction fits the tail-calibration note; 15 tokens change, 13 on 11-01 |

- Margin tempering and a constant miss payoff: nothing beyond rescaling the margin. Margins 0.15 / 0.25 / 0.30 swing ±10 on every variant (spiky), so no margin change is considered.
- **Confirmation days 11-13..11-19, rules frozen before looking** (v12: 1 take, −1.00 on 11-17): A 1 take −1.00 (same as v12); B 2 takes −2.00 (extra take on 11-14); C 1 take −1.00 (same as v12). On these cold days A and C trade exactly like v12 and B bleeds one more. This satisfies registered criterion (2) for A and C but cannot show an edge: it does not touch any warm day.
- Criterion (3) as I wrote it was ambiguous. Read strictly (the rule's total without its best day against v12's own total, +2.77): A fails (+0.72), B passes (+7.08), C fails by 0.47 (+2.30). Read as each arm without its own best day, all three pass. I do not adopt a rule on the reading that suits it.
- **C is the only candidate with a prior** (tp 5 and 7 hits are the rarest, probabilities weakest and a miss costs most; v12's 14 tp-5 takes made −0.93 at mean EV 0.41 and its one tp-7 take −1.00; 4eb found the top bins at break-even). It is also the only one that changes fewer tokens, never lowers the take count's discipline, and does not depend on the market being warm. A, B depend on warmth and fail the dropped-day tests. A and B are rejected.
- **Registered next check for C (before any result is seen):** the same C-versus-v12 comparison on the older days that have genuine out-of-time per-token predictions (agent `C2`, `runs/dec/C2/report.md`; days before 10-30 are independent of the idea). C passes this check if the total pnl difference (C − v12) is ≥ 0, the 90% day-bootstrap interval of the difference has a lower bound > −3, and the tp-5/tp-7 takes of the unrestricted rule have a negative total pnl there. If it passes, C is brought to the user as a low-risk tweak (never as evidence of edge); if the differences are mixed, v12 stays.

## 4el. Rule C on the older days: rejected (2026-11-22, 20:10 UTC / 11-23 01:40 IST)

- Check registered in 4ek, run by agent C2 (`runs/dec/C2/report.md`): 34 days 09-20..10-23, genuine out-of-time v10-arm predictions (`cache/window/W30_*`, `cache/q2/base_*`); 10-24..10-29 have no per-token file. Model is v10 (1 CatBoost seed, no wallet features), so only the level restriction is out of sample.
- v12 rule 352 takes **+92.71**; C 329 takes **+34.80**; difference **−57.91, 90% [−117.05, −10.69]**, better on 6 days and worse on 8. v12's tp 7 takes: 44 takes, 13 hits, **+53.18**; tp 5: 11 takes **+7.80**. Without 09-23 (30 tp7 takes) C still trails by about 27.5.
- Against the registered pass conditions (difference ≥ 0; lower bound > −3; tp5/tp7 pnl negative) C fails all three. **C is rejected; v12 stays as is.** The tp7 takes pay on a hot market and cost 1.0 each on a cold one; removing them is a bet on the cold market that the September days contradict. The 10-12..10-23 cold stretch alone is a wash (−3.7 [−15.1, +4.0]).
- **Conclusion of 4ej-4el:** no decision-layer change survives. A and B depend on warmth and fail the drop-day tests, margin changes spike by ±10, tempering is a rescaled margin, a constant H adds nothing, and the level restriction fails out of sample. The 4ee blend failed in 4ei. **v12 is unchanged and remains the version to freeze.** What would pay is a warm market, in which v12's rule earned about +90 on 22 days in September; no rule change earns it back in a cold one.

## 4em. Routine 11-23 and a look at the tp 10-30 tail (2026-11-23, 14:30 UTC / 20:00 IST)

- Daily job ran (pull 11-23 04:19 UTC). Test day 11-22 (202 tokens): **v12 0 takes**, best EV +0.042 (median −0.46), every candidate 0 takes. The 11-22 standings page shows four entrants at +19.9..+22.4 on only 3-7 takes (anon-5c6dee +22.42 on 7, fedorchuprakov +20.93 on 3, albert2718 +20.52 on 6, azytrang +19.93 on 4). Our row: +0.00, 0 takes. 11-22 labels arrive with the 11-24 refresh; then compare what those tokens did (max_x) with our scores.
- Disk: 3.2 GB free at the start; tapes 10-05..10-22 deleted with the user's leave (outside the 30-day window of every current test day; re-pullable from Kaggle): 7.4 GB free.
- Exploration, tp 10-30 tail on the 21-day table (description only): share of tokens with max_x ≥ 10 / 15 / 20 / 30 is 0.90% / 0.27% / 0.12% / 0.05% (69 / 21 / 9 / 4 tokens). P7 as a score: AUC 0.72 for ≥10x (20 days with positives), 0.63 for ≥20x (8 days). A fixed tp 10-30 on the day's top-n by P7: n=1 earns +10.6 to +19.6 over 21 days (1 hit at most; the gain is mostly the miss payoff final_x−1.3 of one token a day), n=3 −16 to −25, n=5 −41 to −50, n=10 −113 to −124. No usable signal for a moonshot rule; not pursued. Level 10 under the shrink was already rejected (4ct).

## 4en. Rank-objective check of the frozen candidates on 34 older days (pre-registered 2026-11-24, 02:00 UTC / 07:30 IST, before running)

Why: every test so far scores mean pnl or AUC. The league is a rank tournament on a 14-day sum, and a version that takes about 0 trades in a cold market finishes tied in mid-table (10th needs about +3 to +7). Margin 0.1 and 0.2 are tied in mean (+1.93 on 102 takes vs +2.77 on 40) but differ in variance (sd of a 14-day sum 16.5 vs 9.0). Whether to trade mean for variance is a risk-appetite choice for the user; this check supplies the numbers. A and B were never run on the older days, which include 7 hot days.

- **Candidates, frozen as written, no tuning:** v12 (margin 0.2), M1 (margin 0.1, all levels), A (`runs/dec/A/rule_A.py`), B (`runs/dec/B/rule_B.py`).
- **Data:** the 34 older days 09-20..10-23 (loader of `runs/dec/C2/check.py`; v10 arm, genuine out-of-time) plus the 21 days 10-30..11-19 (`runs/dec/table.parquet`). For the older days build EV3..EV7 as in C2 so the rules run unchanged.
- **Report per candidate:** pnl and takes on the 34 older days (total, hot days, other days; hot = the 11 days labelled in C2), the day-bootstrap difference against v12 (2000 draws, `default_rng(0)`), and the same for 10-30..11-19.
- **Rank metric (descriptive; windows overlap; model is v10 on the old days):** for every 14-day window with all 14 days covered by predictions and by `data/ranking_history.csv` (from 09-25), the candidate's 14-day sum and the rank it would have had among entrants present on all 14 days; the share of windows in the top 10 and in the top 25, and the median rank.
- **Offered to the user only if** the candidate's lower bound against v12 on the 34 older days is not below −10 and its share of top-10 windows exceeds v12's. It is then presented as a risk choice with these numbers, never as edge. If M1 and A lose on the hot days too, say so and drop them. Verdict by 11-25; a notebook, if any, is sent by 11-27.

## 4eo. Result of 4en: none of the frozen candidates is offered; v12 stays (2026-11-24)

Full tables in `runs/dec/R/report.md` (not committed). Sanity: v12 on the 34 older days 352 takes +92.71 (matches C2); the 21-day table gives v12 +1.77 on 41 takes (the +2.77 on 40 in 4en is the 10-30..11-12 subset).

| | older 34 days pnl | hot / other days | diff vs v12 [90%] | 10-30..11-19 pnl |
|---|---|---|---|---|
| v12 | +92.7 | +91.0 / +1.8 | | +1.8 |
| M1 (margin 0.1) | +86.6 | +79.5 / +7.1 | −6.1 [−33.9, +22.6] | −0.1 |
| A | +87.5 | +79.5 / +8.0 | −5.2 [−32.1, +22.9] | +8.2 |
| B | +69.5 | +44.1 / +25.3 | −23.3 [−76.9, +22.3] | +13.6 |

- M1 and A are identical on the hot days and lose 11.5 to v12 there; B loses 46.8 on the hot days (the cap cuts the winners) and gains 23.6 on the others.
- Rank metric (14-day windows; 14 older windows, only 1-28 entrants in the first six, plus 8 recent windows): median rank pooled 9.5 (v12), 9.5 (M1), 8.0 (A), 6.5 (B); top-10 share pooled 0.50 / 0.50 / 0.59 / 0.59. Sd of the 14-day sum on the older windows: v12 6.9, M1 12.5, A 12.6, B 9.1. The recent windows are in-sample for A and B (frozen on 10-30..11-12); v12's median rank there is 62.5.
- **Registered offer rule (lower bound against v12 on the older days not below −10): all three fail (−33.9, −32.1, −76.9). None is offered; v12 stays.** The top-10 gain of A and B is small (0.50 to 0.59 pooled) against intervals that include losing 30 or more.
- Note: our live bot rows against the local table: daily pnl correlation 0.48; live +0.37 on 39 takes against table v12 +1.77 on 41 over 10-30..11-19 (the CatBoost-seed noise of 4dn).
