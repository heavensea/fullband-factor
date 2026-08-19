#!/usr/bin/env python3
"""v5 诊断：分解原始因子的风格暴露 + 中性化变体对比。"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

BASE = '/home/administrator/projects/full-freq-factor'
d = np.load(f'{BASE}/results_v4/preds.npz', allow_pickle=True)
preds, aid, sid, fwd5, fwd10 = d['preds'], d['aid'], d['sid'], d['fwd5'], d['fwd10']
m = np.load(f'{BASE}/results_v4/mv_aid.npz', allow_pickle=True)
mv, codes = m['mv'], m['codes']
adates = [str(x) for x in d['anchor_dates']]

ind = pd.read_parquet(f'{BASE}/data_cache/industry_map.parquet')
ind_map = dict(zip(ind.ts_code, ind.ind_code))
ind_ids = {c: i for i, c in enumerate(sorted(set(ind_map.values())))}
ind_arr = np.array([ind_ids.get(ind_map.get(c, 'OTHER'), -1) for c in codes], dtype=np.int32)
N_VAL = 323
lnmv = np.log(mv.astype(np.float64))

# ---- 诊断1: 原始因子的市值暴露逐年 ----
print('== 原始因子市值暴露 (corr(preds, lnmv)) 逐年 ==')
by_year = {}
for a in range(N_VAL, len(adates)):
    r = np.where(aid == a)[0]
    ok = np.isfinite(preds[r]) & np.isfinite(lnmv[r])
    r = r[ok]
    if len(r) < 300: continue
    c = np.corrcoef(preds[r], lnmv[r])[0, 1]
    by_year.setdefault(adates[a][:4], []).append(c)
for y in sorted(by_year):
    print(f'  {y}: {np.mean(by_year[y]):+.3f}')

# ---- 诊断2: TOP组合 vs 全市场 平均lnmv差 ----
print('\n== TOP10% 组合平均lnmv - 市场平均lnmv (正=偏大盘) ==')
by_year2 = {}
for a in range(N_VAL, len(adates)):
    r = np.where(aid == a)[0]
    ok = np.isfinite(preds[r]) & np.isfinite(fwd5[r]) & np.isfinite(lnmv[r])
    r = r[ok]
    if len(r) < 300: continue
    order = np.argsort(preds[r])
    n = len(order)
    top = r[order[int(0.9*n):]]
    diff = lnmv[top].mean() - lnmv[r].mean()
    by_year2.setdefault(adates[a][:4], []).append(diff)
for y in sorted(by_year2):
    print(f'  {y}: {np.mean(by_year2[y]):+.3f} (≈市值{np.exp(np.mean(by_year2[y])):.2f}x)')

# ---- 中性化变体 ----
def neutralize(a, use_mv=True, use_ind=True):
    r = np.where(aid == a)[0]
    ok = np.isfinite(preds[r]) & np.isfinite(lnmv[r]) & np.isfinite(fwd5[r])
    r = r[ok]
    if len(r) < 300: return None
    cols = [np.ones(len(r))]
    if use_mv: cols.append(lnmv[r])
    if use_ind:
        D = np.zeros((len(r), len(ind_ids)))
        D[np.arange(len(r)), ind_arr[sid[r]]] = 1.0
        keep = D.sum(axis=0) >= 5
        if keep.sum() >= 2: cols.append(D[:, keep][:, 1:])
    A = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(A, preds[r], rcond=None)
    return r, preds[r] - A @ beta

def evaluate(tag, gen):
    ics5, top_r, mkt_r, ls = [], [], [], []
    for a in range(N_VAL, len(adates)):
        res = gen(a)
        if res is None: continue
        r2, pr = res
        ics5.append(spearmanr(pr, fwd5[r2]).correlation)
        order = np.argsort(pr); n = len(order)
        top = fwd5[r2][order[int(0.9*n):]].mean()
        mkt = fwd5[r2].mean()
        top_r.append(top); mkt_r.append(mkt)
        ls.append(fwd5[r2][order[int(0.9*n):]].mean() - fwd5[r2][order[:int(0.1*n)]].mean())
    ics5 = np.array(ics5); top_r = np.array(top_r); mkt_r = np.array(mkt_r); ls = np.array(ls)
    ann = lambda x: np.prod(1+x)**(49/len(x))-1
    exc = top_r - mkt_r
    print(f'{tag}: IC5={ics5.mean()*100:.2f}% ICIR={ics5.mean()/ics5.std():.2f} 超额={ (ann(top_r)-ann(mkt_r))*100:+.2f}% IR={exc.mean()/exc.std()*49**0.5:.2f} 多空={ann(ls)*100:.1f}%')

evaluate('仅市值中性化   ', lambda a: neutralize(a, True, False))
evaluate('仅行业中性化   ', lambda a: neutralize(a, False, True))
evaluate('市值+行业(对照)', lambda a: neutralize(a, True, True))

# ---- 平滑+中性化组合（实盘口径） ----
print('\n== 20日平滑 + 中性化 ==')
# 构造平滑预测: 每只股票过去4个anchor的均值
from collections import defaultdict
last4 = defaultdict(list)
def smooth_neut(a, use_mv=True, use_ind=True):
    r = np.where(aid == a)[0]
    ok = np.isfinite(preds[r]) & np.isfinite(lnmv[r]) & np.isfinite(fwd5[r])
    r = r[ok]
    if len(r) < 300: return None
    # 平滑: 用当前+过去3个anchor
    sp = np.zeros(len(r))
    for k in range(4):
        ak = a - k
        if ak < 0: return None
        rk = np.where(aid == ak)[0]
        # sid对齐
        sid_cur, sid_k = sid[r], sid[rk]
        predmap = dict(zip(sid_k.tolist(), preds[rk].tolist()))
        vals = np.array([predmap.get(s, np.nan) for s in sid_cur.tolist()])
        sp += np.nan_to_num(vals, nan=0.0) * (np.isfinite(vals))
    cnt = np.ones(len(r))
    for k in range(4):
        ak = a - k
        rk = np.where(aid == ak)[0]
        predmap = dict(zip(sid[rk].tolist(), preds[rk].tolist()))
        vals = np.array([predmap.get(s, np.nan) for s in sid[r].tolist()])
        cnt += np.isfinite(vals)
    sp = sp / cnt
    cols = [np.ones(len(r))]
    if use_mv: cols.append(lnmv[r])
    if use_ind:
        D = np.zeros((len(r), len(ind_ids)))
        D[np.arange(len(r)), ind_arr[sid[r]]] = 1.0
        keep = D.sum(axis=0) >= 5
        if keep.sum() >= 2: cols.append(D[:, keep][:, 1:])
    A = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(A, sp, rcond=None)
    return r, sp - A @ beta

def smooth_raw(a):
    r = np.where(aid == a)[0]
    ok = np.isfinite(preds[r]) & np.isfinite(fwd5[r])
    r = r[ok]
    if len(r) < 300: return None
    sp = np.zeros(len(r)); cnt = np.zeros(len(r))
    for k in range(4):
        ak = a - k
        rk = np.where(aid == ak)[0]
        predmap = dict(zip(sid[rk].tolist(), preds[rk].tolist()))
        vals = np.array([predmap.get(s, np.nan) for s in sid[r].tolist()])
        sp += np.nan_to_num(vals, nan=0.0) * np.isfinite(vals)
        cnt += np.isfinite(vals)
    return r, sp / np.maximum(cnt, 1)

evaluate('平滑原始        ', smooth_raw)
evaluate('平滑+市值+行业  ', lambda a: smooth_neut(a, True, True))
