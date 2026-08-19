"""
v3 数据准备 — 严格按华泰研报图表51 (fix: aid重映射 + ratio裁剪)
"""
import numpy as np, pandas as pd, os, time

CACHE = 'data_cache_v3'
os.makedirs(CACHE, exist_ok=True)
FIELDS = ['open', 'high', 'low', 'close', 'vwap', 'vol']
RATIO_CLIP = 1e4  # float16 max 65504, 裁剪防溢出

t0 = time.time()
daily = pd.read_parquet('data_cache/daily_merged.parquet')
daily['dt'] = pd.to_datetime(daily['trade_date'], format='%Y%m%d')
daily['vwap'] = daily['amount'] * 10.0 / daily['vol']
daily = daily[daily['vol'] > 0]
daily = daily.sort_values(['ts_code', 'trade_date']).reset_index(drop=True)
print(f'[{time.time()-t0:.0f}s] daily rows={len(daily)}', flush=True)

cal = np.sort(daily['trade_date'].unique())
n_cal = len(cal)

def resample(freq):
    g = daily.groupby(['ts_code', pd.Grouper(key='dt', freq=freq)], sort=False)
    agg = g.agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'),
                close=('close', 'last'), amount=('amount', 'sum'), vol=('vol', 'sum'),
                end_date=('trade_date', 'max')).reset_index()
    agg['vwap'] = agg['amount'] * 10.0 / agg['vol']
    return agg

weekly = resample('W-FRI')
monthly = resample('ME')
print(f'[{time.time()-t0:.0f}s] weekly={len(weekly)} monthly={len(monthly)}', flush=True)

gd = dict(tuple(daily.groupby('ts_code')))
gw = dict(tuple(weekly.groupby('ts_code')))
gm = dict(tuple(monthly.groupby('ts_code')))
codes = sorted(gd.keys())
print(f'[{time.time()-t0:.0f}s] stocks={len(codes)}', flush=True)

A_START, A_STEP = 300, 5
anchor_cal_idx = np.arange(A_START, n_cal - 11, A_STEP)
anchor_dates = cal[anchor_cal_idx]
n_anchor = len(anchor_dates)
# 重映射: 日历位置 → 0..n_anchor-1
cal2anchor = {c: i for i, c in enumerate(anchor_cal_idx)}
print(f'anchors={n_anchor} {anchor_dates[0]}..{anchor_dates[-1]}', flush=True)

X1_buf, X2_buf, X3_buf = [], [], []
fwd10_buf, fwd5_buf, mv_buf, aid_buf, sid_buf = [], [], [], [], []

def ratio_win(Fmat, pos_arr, win):
    w_idx = pos_arr[:, None] + np.arange(-win + 1, 1)[None, :]
    R = Fmat[w_idx] / Fmat[pos_arr][:, None, :]
    return np.clip(R, 1e-4, RATIO_CLIP).astype(np.float16)

for si, code in enumerate(codes):
    d = gd[code]
    dts = d['trade_date'].values
    close = d['close'].values
    Fm = np.stack([d[f].values for f in FIELDS], axis=1).astype(np.float64)
    mv = d['total_mv'].values
    L = len(dts)
    pos = np.searchsorted(dts, anchor_dates, side='right') - 1
    valid = (pos >= 39) & (pos + 10 < L)
    if code in gw:
        wk = gw[code]
        wp = np.searchsorted(wk['end_date'].values, anchor_dates, side='right') - 1
        valid &= (wp >= 19)
    else:
        wp = None
    if code in gm:
        mo = gm[code]
        mp = np.searchsorted(mo['end_date'].values, anchor_dates, side='right') - 1
        valid &= (mp >= 11)
    else:
        mp = None
    sel = np.where(valid)[0]
    if len(sel) == 0:
        continue
    p = pos[sel]
    X1_buf.append(ratio_win(Fm, p, 40))
    fwd10_buf.append(close[p + 10] / close[p] - 1)
    fwd5_buf.append(close[p + 5] / close[p] - 1)
    mv_buf.append(mv[p])
    aid_buf.append(sel.astype(np.int32))  # 0..n_anchor-1
    sid_buf.append(np.full(len(sel), si, dtype=np.int32))
    if wp is not None:
        q = wp[sel]
        W2m = np.stack([wk[f].values for f in FIELDS], axis=1).astype(np.float64)
        X2_buf.append(ratio_win(W2m, q, 20))
    if mp is not None:
        q = mp[sel]
        W3m = np.stack([mo[f].values for f in FIELDS], axis=1).astype(np.float64)
        X3_buf.append(ratio_win(W3m, q, 12))
    if si % 1000 == 0:
        print(f'[{time.time()-t0:.0f}s] stock {si}/{len(codes)}', flush=True)

X1 = np.concatenate(X1_buf)
X2 = np.concatenate(X2_buf)
X3 = np.concatenate(X3_buf)
fwd10 = np.concatenate(fwd10_buf)
fwd5 = np.concatenate(fwd5_buf)
mvv = np.concatenate(mv_buf)
aid_all = np.concatenate(aid_buf)
sid_all = np.concatenate(sid_buf)
del X1_buf, X2_buf, X3_buf
print(f'[{time.time()-t0:.0f}s] samples={len(X1)}', flush=True)

def xs_zscore(X, aid, n_anchor):
    Xf = X.astype(np.float32)
    N, T, Fd = Xf.shape
    flat = Xf.reshape(N, T * Fd)
    cnt = np.bincount(aid, minlength=n_anchor).astype(np.float64)
    s = np.zeros((n_anchor, T * Fd))
    s2 = np.zeros((n_anchor, T * Fd))
    chunk = 512
    for st in range(0, N, chunk):
        en = min(st + chunk, N)
        f = flat[st:en]
        a = aid[st:en]
        np.add.at(s, a, f)
        np.add.at(s2, a, f * f)
    mu = s / cnt[:, None]
    sd = np.sqrt(np.maximum(s2 / cnt[:, None] - mu ** 2, 1e-12))
    z = (flat - mu[aid]) / sd[aid]
    return z.reshape(N, T, Fd).astype(np.float16)

print(f'[{time.time()-t0:.0f}s] z-scoring X1/X2/X3...', flush=True)
X1 = xs_zscore(X1, aid_all, n_anchor)
X2 = xs_zscore(X2, aid_all, n_anchor)
X3 = xs_zscore(X3, aid_all, n_anchor)
print(f'[{time.time()-t0:.0f}s] z-score done', flush=True)

np.savez(f'{CACHE}/prep.npz',
         X1=X1, X2=X2, X3=X3,
         fwd10=fwd10.astype(np.float32), fwd5=fwd5.astype(np.float32),
         mv=mvv.astype(np.float32), aid=aid_all.astype(np.int32),
         sid=sid_all.astype(np.int32),
         anchor_dates=anchor_dates, codes=np.array(codes))
print(f'[{time.time()-t0:.0f}s] DONE. samples={len(X1)} anchors={n_anchor}', flush=True)
