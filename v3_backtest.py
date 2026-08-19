"""
v3 分层回测 — 10层分层、TOP年化超额、多空、分年表现
采样频率: 每5个交易日一个anchor(与训练采样一致), 用5日 fwd 收益串联
只报告 val 期(最后20% anchors) + 全期对照(说明泛化)
"""
import numpy as np
from scipy.stats import spearmanr

d = np.load('results_v3/preds.npz', allow_pickle=True)
preds, aid, fwd5, fwd10 = d['preds'], d['aid'], d['fwd5'], d['fwd10']
anchor_dates = d['anchor_dates']
n_anchor = len(anchor_dates)
n_val = int(n_anchor * 0.8)

rows = {a: np.where(aid == a)[0] for a in range(n_anchor)}

def layer_backtest(a_range, n_layers=10):
    """返回 dict: 每层5日收益序列(串联)、市场基准"""
    layer_rets = [[] for _ in range(n_layers)]
    mkt_rets = []
    long_short = []
    for a in a_range:
        r = rows[a]
        m = np.isfinite(fwd5[r])
        r = r[m]
        if len(r) < 200:
            continue
        p = preds[r]
        order = np.argsort(p)
        n = len(order)
        for L in range(n_layers):
            sel = order[int(L * n / n_layers): int((L + 1) * n / n_layers)]
            layer_rets[L].append(fwd5[r][sel].mean())
        mkt_rets.append(fwd5[r].mean())
        top = order[int(9 * n / 10):]
        bot = order[:int(n / 10)]
        long_short.append(fwd5[r][top].mean() - fwd5[r][bot].mean())
    return [np.array(x) for x in layer_rets], np.array(mkt_rets), np.array(long_short)

def stats(rets_per_5d, periods_per_year=49):  # 5日一期, 年约245/5=49期
    cum = np.prod(1 + rets_per_5d) - 1
    years = len(rets_per_5d) / periods_per_year
    ann = (1 + cum) ** (1 / max(years, 1e-9)) - 1
    vol = rets_per_5d.std() * np.sqrt(periods_per_year)
    ir = rets_per_5d.mean() / (rets_per_5d.std() + 1e-12) * np.sqrt(periods_per_year)
    # max drawdown on compounded nav
    nav = np.cumprod(1 + rets_per_5d)
    dd = (nav / np.maximum.accumulate(nav) - 1).min()
    return ann, ir, dd, cum

print('=' * 70)
print(f'VAL 期分层回测: {anchor_dates[n_val]} ~ {anchor_dates[-1]}')
print('=' * 70)
a_range = list(range(n_val, n_anchor))
layers, mkt, ls = layer_backtest(a_range)
mkt_ann, mkt_ir, mkt_dd, _ = stats(mkt)
print(f'基准(全A等权): 年化{mkt_ann*100:.2f}% IR{mkt_ir:.2f} maxDD{mkt_dd*100:.2f}%')
print(f'{"层":>4} {"年化":>8} {"超额":>8} {"IR":>6} {"maxDD":>8} {"月均换手参考":>10}')
for L in range(10):
    ann, ir, dd, _ = stats(layers[L])
    exc = ann - mkt_ann
    print(f'L{L+1:>3} {ann*100:>7.2f}% {exc*100:>7.2f}% {ir:>6.2f} {dd*100:>7.2f}%')
top_ann, top_ir, top_dd, _ = stats(layers[9])
ls_ann, ls_ir, ls_dd, _ = stats(ls)
exc = top_ann - mkt_ann
print('-' * 70)
print(f'TOP层年化超额 = {exc*100:.2f}%  信息比(超额) = ', end='')
exc_rets = layers[9] - mkt
exc_ir = exc_rets.mean() / (exc_rets.std() + 1e-12) * np.sqrt(49)
print(f'{exc_ir:.2f}')
print(f'多空(L-S)年化 = {ls_ann*100:.2f}%  IR = {ls_ir:.2f}  maxDD = {ls_dd*100:.2f}%')
win = np.mean(layers[9] > mkt)
print(f'TOP跑赢基准胜率 = {win*100:.1f}%')

# 分年
print()
print('TOP层分年超额(vs 全A等权):')
years_idx = {}
for i, a in enumerate(a_range):
    if not np.isfinite(layers[9][i] if i < len(layers[9]) else np.nan):
        continue
    y = str(anchor_dates[a])[:4]
    years_idx.setdefault(y, []).append(i)
lr, mr = layers[9], mkt
for y in sorted(years_idx):
    ii = years_idx[y]
    e = lr[ii] - mr[ii]
    ann_y = (np.prod(1 + lr[ii]) - 1) - (np.prod(1 + mr[ii]) - 1)
    print(f'  {y}: 区间超额 {ann_y*100:>7.2f}%  (期数{len(ii)})')

# 单调性: 各层平均收益
print()
print('分层单调性检查(平均5日收益%):')
print('  ' + ' '.join(f'{layers[L].mean()*100:.3f}' for L in range(10)))

# 全期对照(含训练期, 诊断泛化差距)
print()
print('=' * 70)
print('全期对照(含训练期 — 仅诊断过拟合用, 非业绩):')
all_layers, all_mkt, _ = layer_backtest(list(range(n_anchor)))
al_ann, _, _, _ = stats(all_layers[9])
am_ann, _, _, _ = stats(all_mkt)
print(f'全期TOP年化 {al_ann*100:.2f}% vs 基准 {am_ann*100:.2f}% → 全期超额 {(al_ann-am_ann)*100:.2f}%')
print(f'VAL期 TOP年化 {top_ann*100:.2f}% vs 基准 {mkt_ann*100:.2f}% → VAL超额 {(top_ann-mkt_ann)*100:.2f}%')
