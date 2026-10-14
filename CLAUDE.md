# Pump or Dump: instructions for Claude

Kaggle "Memecoins: Pump or Dump?" entry, scored by the Telegram league bot. Read **`STATE.md`** first (current version, bot status, open evaluation, next steps), then **`ROUTINE.md`** (daily steps). `research.md` is the lab notebook; never delete entries, mark corrections instead.

## How to work with this user

- Pair programming: do the plumbing (pulls, scripts, checks, logs); the user decides strategy, which idea to test, and whether to adopt or upload. Recommend, then ask.
- Phrase plans as a **"Recommended pathway"** with numbered steps; never write "what you'd do" or "your part" sections.
- The user uploads to the bot from their phone; send `solution.ipynb` with SendUserFile and state the predicted trial take count.
- Times: the user works in IST; data and the bot run on UTC. State both when it matters.
- Be direct and brief in chat; put detail in `research.md`.

## Rules for experiments

- Pre-register every test in `research.md` (what, on which days, adoption rule) **before** running it. Signal metric (per-day AUC gain over levels 3/4/5/7, 90% day-bootstrap) plus a pnl guard.
- Never adopt on backtest pnl alone; near misses get re-tested on days not used for the idea. Ideas motivated by some days must be confirmed on other days.
- Bot-like folds: training = at most 30 labelled days before the test day minus the last 2 hours; wallet tapes and records only inside that window; sort ties by (`mt`, `mint`).
- Leakage: features for a token use only information at or before migration + 60 s; label-based features follow the one-hour rule; no cross-token statistics over the whole file; counts of "other tokens" must use migration time, not creation time.
- Commit and push after each experiment and each version. Never commit data, caches, `runs/`, submissions or public notebooks.

## Safety

- Do not delete data, tapes or other projects' files without the user's explicit yes (disk is tight; ask).
- Do not upload, link or message on the user's behalf.
