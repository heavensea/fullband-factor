#!/usr/bin/env python3
"""
v6 ST/涨停/北交所过滤实验（修正版）— 对齐研报"全A剔除ST/停牌/涨停"口径。

过滤条件（全部用 anchor 日 T 已知信息，无未来函数）：
  ST: namechange 区间 [start_date, seg_end) 内 name 含 'ST'（seg_end=全量序列下一段start，正确处理摘帽）
  涨停: close >= round(pre_close*(1+limit),2) - 1e-6
    主板10% / 创业板科创板20% / 北交所30% / 主板ST 5%；创业板2020-08-24前10%
  停牌: T日无行情或vol<=0
  北交所: 后缀.BJ
"""
import numpy as np
import pandas as pd
import pymysql
from scipy.stats import spearmanr

BASE = '/home/administrator/projects/full-freq-factor'

# ---------- 1. ST 区间（全量排序后取下一段start，摘帽自动截断） ----------
conn = pymysql.connect(host='192.168.1.6', user='root', password='Jstone97808', database='tushare_db')
nc = pd.read_sql('SELECT ts_code, name, start_date, end_date FROM namechange ORDER BY ts_code, start_date', conn)
nc['start_date'] = nc['start_date'].astype(str).fillna('')
nc['end_date'] = nc['end_date'].astype(str).replace('None', '')
nc['seg_end'] = nc.groupby('ts_code')['start_date'].shift(-1).fillna('20991231')
nc['is_st'] = nc['name'].str.contains('ST', na=False)
st_segs = nc[nc['is_st']][['ts_code', 'start_date', 'seg_end']].values.tolist()
print(f'ST区间数: {len(st_segs)}, 涉及股票: {len(set(s[0] for s in st_segs))}')

# ---------- 2. 预测数据 ----------
d = np.load(f'{BASE}/results_v4/preds.npz', allow_pickle=True)
preds, aid, sid, fwd5 = d['preds'], d['aid'], d['sid'], d['fwd5']
m = np.load(f'{BASE}/results_v4/mv_aid.npz', allow_pickle=True)
codes = m['codes']
adates = [str(x) for x in d['anchor_dates']]
N_VAL = 323
n_stocks, n_anch = len(codes), len(adates)
code_idx = {c: i for i, c in enumerate(codes)}
anch_idx = {dt: i for i, dt in enumerate(adates)}

# ST 矩阵
st_flag = np.zeros((n_stocks, n_anch), dtype=bool)
for code, st, en in st_segs:
    ci = code_idx.get(code)
    if ci is None: continue
    arr = np.array(adates)
    st_flag[ci, (arr >= st) & (arr < en)] = True

# ---------- 3. anchor日行情（涨停/停牌） ----------
daily = pd.read_parquet(f'{BASE}/data_cache/daily_merged.parquet',
                        columns=['ts_code', 'trade_date', 'close', 'pre_close', 'vol'])
anchor_set = set(adates)
daily = daily[daily['trade_date'].astype(str).isin(anchor_set)]
print(f'anchor日行情行数: {len(daily)}')

def limit_ratio(code, is_st):
    if code.endswith('.BJ'): return 0.30
    if code[:3] in ('300', '301', '302', '688', '689'): return 0.20
    return 0.05 if is_st else 0.10

limit_mat = np.zeros((n_stocks, n_anch), dtype=bool)
has_q = np.zeros((n_stocks, n_anch), dtype=bool)  # 有行情且有量
for row in daily.itertuples(index=False):
    ci = code_idx.get(row.ts_code)
    ai = anch_idx.get(str(row.trade_date))
    if ci is None or ai is None: continue
    if np.isfinite(row.close) and np.isfinite(row.pre_close) and row.pre_close > 0 and row.vol and row.vol > 0:
        has_q[ci, ai] = True
        lr = limit_ratio(row.ts_code, st_flag[ci, ai])
        zt = round(row.pre_close * (1 + lr), 2)
        if row.close >= zt - 1e-6:
            limit_mat[ci, ai] = True

bj_flag = np.array([c.endswith('.BJ') for c in codes])
is_st, is_limit, no_q = st_flag[:, N_VAL:], limit_mat[:, N_VAL:], ~has_q[:, N_VAL:]

print(f'\nVAL期 ST占比 {is_st.mean()*100:.2f}% | 涨停 {is_limit.mean()*100:.2f}% | 无行情 {no_q.mean()*100:.2f}% | BJ {bj_flag.mean()*100:.2f}%')

# ---------- 4. TOP 组合污染物含量 ----------
print('\n== v4 TOP10% 污染物含量 ==')
by_year = {}
for a in range(N_VAL, len(adates)):
    r = np.where(aid == a)[0]
    r = r[np.isfinite(preds[r]) & np.isfinite(fwd5[r])]
    if len(r) < 300: continue
    order = np.argsort(preds[r]); top = r[order[int(0.9*len(order)):]]
    ai = a - N_VAL
    by_year.setdefault(adates[a][:4], []).append(
        (is_st[sid[top], ai].mean(), is_limit[sid[top], ai].mean(),
         no_q[sid[top], ai].mean(), bj_flag[sid[top]].mean()))
for y in sorted(by_year):
    arr = np.array(by_year[y])
    print(f'  {y}: ST {arr[:,0].mean()*100:.1f}% | 涨停 {arr[:,1].mean()*100:.1f}% | 无行情 {arr[:,2].mean()*100:.1f}% | BJ {arr[:,3].mean()*100:.1f}%')

# ---------- 5. 四档回测 ----------
def evaluate(tag, f_st=True, f_limit=True, f_bj=False):
    ics5, top_r, mkt_r, ls = [], [], [], []
    for a in range(N_VAL, len(adates)):
        r = np.where(aid == a)[0]
        r = r[np.isfinite(preds[r]) & np.isfinite(fwd5[r])]
        ai = a - N_VAL
        keep = np.ones(len(r), dtype=bool)
        if f_st:    keep &= ~is_st[sid[r], ai]
        if f_limit: keep &= ~is_limit[sid[r], ai] & ~no_q[sid[r], ai]
        if f_bj:    keep &= ~bj_flag[sid[r]]
        r = r[keep]
        if len(r) < 300: continue
        pr = preds[r]
        ics5.append(spearmanr(pr, fwd5[r]).correlation)
        order = np.argsort(pr); n = len(order)
        top_r.append(fwd5[r][order[int(0.9*n):]].mean())
        mkt_r.append(fwd5[r].mean())
        ls.append(fwd5[r][order[int(0.9*n):]].mean() - fwd5[r][order[:int(0.1*n)]].mean())
    ics5, top_r, mkt_r, ls = map(np.array, (ics5, top_r, mkt_r, ls))
    ann = lambda x: np.prod(1+x)**(49/len(x))-1
    exc = top_r - mkt_r
    # 分年
    yrs = {}
    i = 0
    for a in range(N_VAL, len(adates)):
        pass
    print(f'{tag}: IC5={ics5.mean()*100:.2f}% ICIR={ics5.mean()/ics5.std():.2f} '
          f'TOP超额={(ann(top_r)-ann(mkt_r))*100:+.2f}% IR={exc.mean()/exc.std()*49**0.5:.2f} '
          f'多空={ann(ls)*100:.1f}%')

print('\n== 四档对比（基准同步过滤，研报口径）==')
evaluate('A 原始          ', False, False, False)
evaluate('B 剔ST          ', True, False, False)
evaluate('C ST+涨停+停牌  ', True, True, False)
evaluate('D C+剔北交所    ', True, True, True)
