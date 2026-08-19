"""
v4 滚动 vs v3 静态 对比回测 — 重点看2026年修复效果
"""
import numpy as np

def load(which):
    d = np.load(f'results_{which}/preds.npz', allow_pickle=True)
    return d['preds'], d['aid'], d['sid'], d['fwd5'], d['fwd10'], d['anchor_dates']

preds_v3, aid, sid, fwd5, fwd10, adates = load('v3')
preds_v4, *_ = load('v4')
n_anchor = len(adates)
N_VAL = int(n_anchor * 0.8)

rows_by_anchor = {a: np.where(aid == a)[0] for a in range(n_anchor)}

def winsor_z(p):
    med = np.median(p)
    mad = np.median(np.abs(p - med)) + 1e-12
    lo, hi = med - 3 * 1.4826 * mad, med + 3 * 1.4826 * mad
    q = np.clip(p, lo, hi)
    return (q - q.mean()) / (q.std() + 1e-12)

def layer_bt(preds, n_layers=10):
    layer_rets = [[] for _ in range(n_layers)]
    mkt_rets = []
    year_top = {y: [] for y in (2024, 2025, 2026)}
    year_mkt = {y: [] for y in (2024, 2025, 2026)}
    for a in range(N_VAL, n_anchor):
        r = rows_by_anchor[a]
        m = np.isfinite(fwd5[r]) & np.isfinite(preds[r])
        r = r[m]
        if len(r) < 200:
            continue
        p = winsor_z(preds[r])
        order = np.argsort(p)
        n = len(order)
        for L in range(n_layers):
            sel = order[int(L * n / n_layers): int((L + 1) * n / n_layers)]
            lr = fwd5[r][sel].mean()
            layer_rets[L].append(lr)
            if L == n_layers - 1:
                year_top[int(str(adates[a])[:4])].append(lr)
        mr = fwd5[r].mean()
        mkt_rets.append(mr)
        year_mkt[int(str(adates[a])[:4])].append(mr)
    return [np.array(x) for x in layer_rets], np.array(mkt_rets), year_top, year_mkt

def stats(rets, ppy=49):
    cum = np.prod(1 + rets) - 1
    yrs = len(rets) / ppy
    ann = (1 + cum) ** (1 / max(yrs, 1e-9)) - 1
    ir = rets.mean() / (rets.std() + 1e-12) * np.sqrt(ppy)
    return ann, ir

for name, preds in [('v3 静态', preds_v3), ('v4 滚动', preds_v4)]:
    layers, mkt, year_top, year_mkt = layer_bt(preds)
    mkt_ann, _ = stats(mkt)
    top_ann, top_ir = stats(layers[9])
    exc = layers[9] - mkt
    exc_ir = exc.mean() / (exc.std() + 1e-12) * np.sqrt(49)
    print(f'=== {name} ===')
    print(f'  VAL期 {adates[N_VAL]}~{adates[-1]}  基准年化 {mkt_ann*100:.2f}%')
    print(f'  TOP年化 {top_ann*100:.2f}%  超额 {(top_ann-mkt_ann)*100:.2f}%  超额IR {exc_ir:.2f}  胜率 {np.mean(exc>0)*100:.1f}%')
    for y in (2024, 2025, 2026):
        if year_top[y]:
            t = np.array(year_top[y]); m = np.array(year_mkt[y])
            ta, _ = stats(t)
            ma, _ = stats(m)
            print(f'  {y}: TOP年化 {ta*100:.1f}% vs 基准 {ma*100:.1f}%  超额 {(ta-ma)*100:+.1f}%')
    print()
