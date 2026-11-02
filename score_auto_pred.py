"""Score the immediate predictions (predict_all.py, 4dj) once labels exist; compare with the bot's /takes where present.
Usage: .venv/bin/python score_auto_pred.py"""
import glob, os, numpy as np, pandas as pd

L = pd.concat([pd.read_csv(f) for f in sorted(glob.glob('data_archive/*.csv'))]).drop_duplicates('mint', keep='last')
L['day'] = pd.to_datetime(L.mt, unit='s').dt.strftime('%Y-%m-%d')
rows = []
for f in sorted(glob.glob('runs/auto_pred/*_*.csv')):
    day, tag = os.path.basename(f)[:-4].split('_', 1)
    s = pd.read_csv(f)
    lab = L[L.day == day]
    full = (pd.Timestamp(day) + pd.Timedelta(days=1)).timestamp() - 7200 < lab.mt.max() if len(lab) else False
    b = s[s.tp > 0].merge(lab, on='mint')
    pnl = np.where(b.max_x >= b.tp, b.tp - 1.3, np.maximum(b.final_x - 1.3, -1.0)).sum() if len(b) else 0.0
    r = {'day': day, 'tag': tag, 'takes': int((s.tp > 0).sum()), 'labelled': len(b), 'complete': bool(full), 'pnl': round(pnl, 2)}
    bt = f'data/bot_takes/takes_{day}.csv'
    if os.path.exists(bt):
        bot = pd.read_csv(bt)
        m = s.merge(bot, on='mint', suffixes=('', '_bot'))
        r.update(bot_takes=int((bot.tp > 0).sum()), shared=int(((m.tp > 0) & (m.tp_bot > 0)).sum()), same_tp=int((m.tp == m.tp_bot).sum()))
    rows.append(r)
D = pd.DataFrame(rows)
print(D.to_string(index=False))
if len(D):
    print('\npnl by version over labelled days:')
    print(D[D.labelled > 0].groupby('tag').agg(days=('day', 'nunique'), takes=('takes', 'sum'), pnl=('pnl', 'sum')).to_string())
