# Pump or Dump

Our entry for the Kaggle competition [Memecoins: Pump or Dump?](https://www.kaggle.com/competitions/memecoins-pump-or-dump). For each pump.fun token, 60 seconds after it migrates to PumpSwap, we choose a sell target `tp` (3 to 100) or skip it (`tp = 0`). The score is simulated trading PnL.

The ranked solution runs through the league bot, @pumpfun_competition_bot. It re-trains the notebook every day on the latest 30 days and scores one new day.

## Current version: v10

`solution.ipynb`, built from `solution.py`:

- **Features (78):** first 60 s on the pool, the bonding curve, cross-wallet activity, launch data, holdings at the snapshot (who still holds the supply), and the track records of the token's first-minute pool buyers and bonding-curve buyers (records from both kinds of buys, one-hour rule). No calendar features.
- **Models:** per exit level (3, 4, 5, 7), P(`max_x >= k`) is the equal average of LightGBM (ten seeds), ExtraTrees (1000 trees) and CatBoost.
- **Decision:** expected profit `P_k * (k - 1.3) + (1 - P_k) * H_k` per level, where `H_k` is the token's predicted held outcome if it misses k. Above tp 3, P is first shrunk 30% toward the training base rate (picking the best of several noisy EVs is optimistic). Buy at the best level if it exceeds 0.2, otherwise skip.

The notebook trains inside the run, uses CPU only, needs no internet and loads no saved models. It takes about 3 minutes and 3.7 GB.

## Layout

| file | what it is |
|---|---|
| `solution.py` | the full solution; cells are marked with `# %%` |
| `build_nb.py` | turns `solution.py` into `solution.ipynb` |
| `solution.ipynb` | the notebook sent to the bot |
| `feats.py`, `feats_hold.py`, `feats_wallet.py` | feature builders used by the experiments |
| `scratch1.py` to `scratch30.py` | experiments, in the order they were run |
| `STATE.md` | current state and handoff: ranked version, bot record, open evaluation, next steps |
| `ROUTINE.md` | the daily steps (pull, standings, scoring, confirmation, upload checklist) |
| `CLAUDE.md` | working rules for Claude sessions on this project |
| `daily_compare.py`, `confirm_fresh.py`, `rebuild_day.py`, `fetch_standings.py` | daily scoring and predictions, fresh-day scoreboard, rebuild a past rotation, save the standings table |
| `versions/` | earlier versions kept runnable (v6 to v9) |
| `research.md` | the lab notebook: every test, its pre-registered rule, results and decisions |
| `pull_day.sh` | pulls the latest data refresh and archives `train.csv` |

## Setup

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
# Kaggle credentials in ~/.kaggle, then:
.venv/bin/kaggle competitions download -c memecoins-pump-or-dump -p data/   # unzip into data/
./pull_day.sh                                  # later refreshes
.venv/bin/python solution.py                   # writes submission.csv
.venv/bin/python build_nb.py                   # rebuild the notebook after editing solution.py
```

Data is not in this repo. Starter notebooks from the organisers: [1 minimal](https://www.kaggle.com/code/parrotexplorator/pump-or-dump-1-minimal-submission), [2 full feature model](https://www.kaggle.com/code/parrotexplorator/pump-or-dump-2-full-feature-model), [3 data analysis](https://www.kaggle.com/code/parrotexplorator/pump-or-dump-3-data-analysis).
