import numpy as np, pandas as pd

COST = 0.3
t = pd.read_csv('data/train.csv')


def pnl(tp, max_x, final_x):
    tp = np.asarray(tp, float)
    hit = (max_x >= tp) & (tp > 0)
    held = np.maximum(final_x - 1 - COST, -1.0)
    return np.where(tp <= 0, 0.0, np.where(hit, tp - 1 - COST, held))


mx, fx = t.max_x.values, t.final_x.values
held = np.maximum(fx - 1 - COST, -1.0)
print(f'tokens={len(t)}  mean held-outcome (if tp never fires) = {held.mean():+.3f}\n')
print(f'{"tp":>4} {"P(hit)":>8} {"win/hit":>8} {"mean pnl/token":>15} {"total pnl":>10} {"break-even P":>13}')
for k in (3, 4, 5, 7, 10, 20, 50):
    s = pnl(np.full(len(t), k), mx, fx)
    p = (mx >= k).mean()
    # break-even hit rate if the misses lose the average held outcome of misses
    miss_loss = held[mx < k].mean()
    be = -miss_loss / ((k - 1 - COST) - miss_loss)
    print(f'{k:>4} {p:8.3%} {k-1-COST:8.2f} {s.mean():15.3f} {s.sum():10.0f} {be:13.3%}')
