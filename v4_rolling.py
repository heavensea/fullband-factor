"""
v4 半年滚动重训 — 研报"每半年重训"规格
与 v3 静态版的区别:
  1. VAL期每25个anchor(≈半年)重训一次, 4个滚动窗口
  2. 早停用训练段尾部20%做内部验证(不盯最终VAL——v3的隐性瑕疵)
  3. 标签泄漏防护: 训练anchor截止在评测起点前3个anchor(15交易日>fwd10的11日)
输出 results_v4/preds.npz (与v3同格式, 可直接喂backtest)
"""
import numpy as np, torch, time, os, sys, json
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_model import MultiTaskGRU

CACHE = 'data_cache_v3'
data = np.load(f'{CACHE}/prep.npz', allow_pickle=True)
X1, X2, X3 = data['X1'], data['X2'], data['X3']
fwd10, fwd5 = data['fwd10'], data['fwd5']
aid, sid = data['aid'], data['sid']
anchor_dates = data['anchor_dates']
N = len(X1)
n_anchor = len(anchor_dates)
N_VAL = int(n_anchor * 0.8)          # 323, 与v3一致
GAP = 3                               # 标签泄漏防护: 训练截止=评测起点-3 anchor
WIN = 25                              # 半年 ≈ 25 anchor

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f'samples={N} anchors={n_anchor} VAL start={anchor_dates[N_VAL]} dev={dev}', flush=True)

X1t = torch.from_numpy(X1.astype(np.float32))
X2t = torch.from_numpy(X2.astype(np.float32))
X3t = torch.from_numpy(X3.astype(np.float32))
yt = torch.from_numpy(np.nan_to_num(fwd10, nan=0.0).astype(np.float32))

anchor_rows = defaultdict(list)
for i in range(N):
    anchor_rows[int(aid[i])].append(i)
for k in anchor_rows:
    anchor_rows[k] = np.array(anchor_rows[k])

def predict_rows(model, rows):
    model.eval()
    out = np.zeros(len(rows), dtype=np.float32)
    with torch.no_grad():
        for st in range(0, len(rows), 8192):
            en = min(st + 8192, len(rows))
            r = rows[st:en]
            y1, y2, y3 = model(X1t[r].to(dev), X2t[r].to(dev), X3t[r].to(dev))
            out[st:en] = ((y1 + y2 + y3) / 3).cpu().numpy()
    return out

def rankic_rows(preds, rows, label):
    from scipy.stats import spearmanr
    l = label[rows]; m = np.isfinite(l)
    if m.sum() < 30:
        return np.nan
    ic = spearmanr(preds[m], l[m]).correlation
    return ic if np.isfinite(ic) else np.nan

def train_one_window(tr_anchors, int_val_anchors, seed, tag):
    """tr_anchors: 训练anchor列表; int_val_anchors: 内部验证(早停用, 从训练段尾部切)"""
    tr_use = [a for a in tr_anchors if a not in set(int_val_anchors)]
    torch.manual_seed(seed); np.random.seed(seed)
    model = MultiTaskGRU().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    best_vic, best_state, bad = -9, None, 0
    t0 = time.time()
    for ep in range(100):
        model.train()
        rng = np.random.default_rng(seed * 1000 + ep)
        perm = rng.permutation(tr_use)
        ep_loss, nb = 0.0, 0
        for a in perm:
            rows = anchor_rows[a]
            if len(rows) < 500:
                continue
            x1 = X1t[rows].to(dev, non_blocking=True)
            x2 = X2t[rows].to(dev, non_blocking=True)
            x3 = X3t[rows].to(dev, non_blocking=True)
            y = yt[rows].to(dev, non_blocking=True)
            y1, y2, y3 = model(x1, x2, x3)
            loss = model.loss_fn(y1, y2, y3, y)
            opt.zero_grad(); loss.backward(); opt.step()
            ep_loss += loss.item(); nb += 1
        # 内部验证IC(早停)
        vic = []
        for a in int_val_anchors:
            rows = anchor_rows[a]
            if len(rows) < 500:
                continue
            p = predict_rows(model, rows)
            ic = rankic_rows(p, rows, fwd5)
            if np.isfinite(ic):
                vic.append(ic)
        vic = np.mean(vic) if vic else np.nan
        print(f'{tag} ep{ep}: loss={ep_loss/max(nb,1):.4f} intValIC={vic*100:.2f}% [{time.time()-t0:.0f}s]', flush=True)
        if np.isfinite(vic) and vic > best_vic:
            best_vic, bad = vic, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= 10:
                print(f'{tag} early stop ep{ep}', flush=True)
                break
    if best_state:
        model.load_state_dict(best_state)
    return model

# ============ 滚动窗口定义 ============
windows = []
start = N_VAL
while start < n_anchor:
    end = min(start + WIN, n_anchor)
    train_end = start - GAP                     # 训练截止(标签泄漏防护)
    int_val = list(range(max(0, train_end - 10), train_end))   # 内部验证=训练尾部10 anchor
    tr = list(range(0, max(0, train_end - 10)))
    windows.append(dict(eval_start=start, eval_end=end, tr=tr, int_val=int_val))
    start = end
print(f'{len(windows)} rolling windows:', flush=True)
for w in windows:
    print(f"  eval {anchor_dates[w['eval_start']]}~{anchor_dates[w['eval_end']-1]} "
          f"train<={anchor_dates[w['tr'][-1]] if w['tr'] else 'NA'} (n={len(w['tr'])})", flush=True)

SEEDS = [42, 7, 2023]
os.makedirs('results_v4', exist_ok=True)
preds_roll = np.full(N, np.nan, dtype=np.float32)
log = []

for wi, w in enumerate(windows):
    eval_anchors = list(range(w['eval_start'], w['eval_end']))
    ens = np.zeros(N, dtype=np.float32)
    for seed in SEEDS:
        tag = f'W{wi+1}s{seed}'
        model = train_one_window(w['tr'], w['int_val'], seed, tag)
        torch.save(model.state_dict(), f'results_v4/model_{tag}.pt')
        # 只预测eval窗口
        for a in eval_anchors:
            rows = anchor_rows[a]
            ens[rows] += predict_rows(model, rows) / len(SEEDS)
    # 赋值: 只写eval窗口内的行
    mask = np.zeros(N, dtype=bool)
    for a in eval_anchors:
        mask[anchor_rows[a]] = True
    preds_roll[mask] = ens[mask]
    # 窗口IC
    ics = [rankic_rows(ens[anchor_rows[a]], anchor_rows[a], fwd5) for a in eval_anchors]
    ics = [x for x in ics if np.isfinite(x)]
    ic5 = np.mean(ics)
    ic10_l = [rankic_rows(ens[anchor_rows[a]], anchor_rows[a], fwd10) for a in eval_anchors]
    ic10_l = [x for x in ic10_l if np.isfinite(x)]
    rec = dict(window=wi + 1,
               eval=f"{anchor_dates[w['eval_start']]}~{anchor_dates[w['eval_end']-1]}",
               rankic5=float(ic5), rankic10=float(np.mean(ic10_l)), n_anchor=len(ics))
    log.append(rec)
    print(f"== W{wi+1} {rec['eval']}: RankIC5={ic5*100:.2f}% RankIC10={rec['rankic10']*100:.2f}% ==", flush=True)

# ============ 总评 ============
vm = np.isfinite(preds_roll) & (aid >= N_VAL)
def yearly_ic(year):
    ics = []
    for a in range(N_VAL, n_anchor):
        d = str(anchor_dates[a])
        if not d.startswith(str(year)):
            continue
        rows = anchor_rows[a]
        ic = rankic_rows(preds_roll[rows], rows, fwd5)
        if np.isfinite(ic):
            ics.append(ic)
    return np.array(ics)

print('\n====== ROLLING FINAL ======', flush=True)
all_ic = yearly_ic(0)  # placeholder
for year in (2024, 2025, 2026):
    ics = yearly_ic(year)
    if len(ics):
        print(f'{year}: RankIC5={ics.mean()*100:.2f}% (n={len(ics)})', flush=True)
ics_all = []
for a in range(N_VAL, n_anchor):
    rows = anchor_rows[a]
    ic = rankic_rows(preds_roll[rows], rows, fwd5)
    if np.isfinite(ic):
        ics_all.append(ic)
ics_all = np.array(ics_all)
print(f'VAL总: RankIC5={ics_all.mean()*100:.2f}% std={ics_all.std()*100:.2f} ICIR={ics_all.mean()/ics_all.std():.2f} IC>0={np.mean(ics_all>0)*100:.1f}%', flush=True)

np.savez('results_v4/preds.npz', preds=preds_roll, aid=aid, sid=sid,
         fwd10=fwd10, fwd5=fwd5, anchor_dates=anchor_dates)
with open('results_v4/rolling_log.json', 'w') as f:
    json.dump(log, f, indent=2)
print('saved results_v4/preds.npz', flush=True)
