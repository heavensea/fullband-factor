#!/usr/bin/env python3
"""
v5 风格中性化实验：对 v4 滚动版预测值做截面行业+市值中性化，对比回测。

中性化方法（华泰研报因子预处理标准）：
  每个截面 pred ~ ln(total_mv) + 行业哑变量，取残差作为中性化因子
对比口径：
  1) v4 原始   2) v4 中性化   （同一评测期 20241122~20260720）
  指标：RankIC / TOP超额 / 多空 / 换手 / 分年
"""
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

N_VAL = int(len(adates) * 0.8)  # 323
print(f'anchors={len(adates)} N_VAL={N_VAL} ({adates[N_VAL]}起) 行业类别={len(ind_ids)}')

lnmv = np.log(mv.astype(np.float64))

def neutralize(p, a):
    """单截面: pred ~ lnmv + 行业哑变量 -> 残差"""
    r = np.where(aid == a)[0]
    m = np.isfinite(p[r]) & np.isfinite(lnmv[r])
    r = r[m]
    if len(r) < 300:
        return None, None
    # 设计矩阵: [1, lnmv, industry dummies(drop first)]
    iids = ind_arr[sid[r]]
    D = np.zeros((len(r), len(ind_ids)))
    D[np.arange(len(r)), iids] = 1.0
    keep = D.sum(axis=0) >= 5  # 每行业至少5只
    D = D[:, keep]
    if D.shape[1] < 2:
        return None, None
    A = np.column_stack([np.ones(len(r)), lnmv[r], D[:, 1:]])
    beta, *_ = np.linalg.lstsq(A, p[r], rcond=None)
    resid = p[r] - A @ beta
    return r, resid

def evaluate(tag, get_pred):
    """get_pred(a, r) -> 该截面上股票的预测值（与原始索引对齐）"""
    ics5, ics10 = [], []
    top_r, mkt_r = [], []
    layer_acc = []
    ls_acc = []
    year_excess = {}
    for a in range(N_VAL, len(adates)):
        r = np.where(aid == a)[0]
        m = np.isfinite(fwd5[r]) & np.isfinite(get_pred(a, r)) if False else None
        r2, pr = None, None
        # get_pred returns (r_idx, pred) already filtered
        r_full = np.where(aid == a)[0]
        res = get_pred(a)
        if res is None:
            continue
        r2, pr = res
        ic5 = spearmanr(pr, fwd5[r2]).correlation
        ic10 = spearmanr(pr, fwd10[r2]).correlation
        ics5.append(ic5); ics10.append(ic10)
        order = np.argsort(pr)
        n = len(order)
        top = fwd5[r2][order[int(0.9 * n):]].mean()
        mkt = fwd5[r2].mean()
        top_r.append(top); mkt_r.append(mkt)
        means = [fwd5[r2][order[int(L * n / 10):int((L + 1) * n / 10)]].mean() for L in range(10)]
        layer_acc.append(means)
        ls_acc.append(means[9] - means[0])
        y = adates[a][:4]
        year_excess.setdefault(y, []).append(top - mkt)
    ics5, ics10 = np.array(ics5), np.array(ics10)
    top_r, mkt_r = np.array(top_r), np.array(mkt_r)
    ls = np.array(ls_acc)
    layers = np.array(layer_acc).mean(axis=0)
    n_per_year = 49
    ann = lambda x: (np.prod(1 + x) ** (n_per_year / len(x)) - 1)
    exc = top_r - mkt_r
    print(f'\n=== {tag} ===')
    print(f'RankIC5={ics5.mean()*100:.2f}% ICIR={ics5.mean()/ics5.std():.2f} IC>0={np.mean(ics5>0)*100:.0f}%  RankIC10={ics10.mean()*100:.2f}%')
    print(f'TOP年化={ann(top_r)*100:.2f}% 基准={ann(mkt_r)*100:.2f}% 超额={ (ann(top_r)-ann(mkt_r))*100:+.2f}% 超额IR={exc.mean()/exc.std()*np.sqrt(n_per_year):.2f}')
    print(f'多空年化={ann(ls)*100:.2f}% IR={ls.mean()/ls.std()*np.sqrt(n_per_year):.2f}')
    print('分层: ', ' '.join(f'{x*100:.3f}' for x in layers))
    for y in sorted(year_excess):
        e = np.array(year_excess[y])
        print(f'  {y}: 期均超额 {e.mean()*100:+.3f}% (n={len(e)})')

# ---- 方案A: v4 原始 ----
def get_raw(a):
    r = np.where(aid == a)[0]
    m = np.isfinite(fwd5[r]) & np.isfinite(preds[r])
    return r[m], preds[r][m]

# ---- 方案B: v4 + 行业市值中性化 ----
def get_neut(a):
    r = np.where(aid == a)[0]
    m = np.isfinite(fwd5[r]) & np.isfinite(preds[r])
    res = neutralize(preds, a)
    if res[0] is None:
        return None
    return res

evaluate('v4 原始', get_raw)
evaluate('v4 行业+市值中性化', get_neut)
