"""
v3 训练+评测 — 按研报图表51
- 训练: 全样本IC损失(非均分train/val——研报只说4:1划分用于早停,这里时间4:1)
- 3种子集成
- 评测: 按anchor截面计算 RankIC(5日标签与10日标签), 报告均值
- 半年重训版本后续做; 本脚本先做全区间训练验证因子有效性
"""
import numpy as np, torch, time, os, sys
os.makedirs('results_v3', exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v3_model import MultiTaskGRU, corr_np

torch.manual_seed(42)
np.random.seed(42)

CACHE = 'data_cache_v3'
data = np.load(f'{CACHE}/prep.npz', allow_pickle=True)
X1, X2, X3 = data['X1'], data['X2'], data['X3']
fwd10, fwd5 = data['fwd10'], data['fwd5']
aid, sid = data['aid'], data['sid']
anchor_dates = data['anchor_dates']
N = len(X1)
print(f'samples={N}, anchors={len(anchor_dates)}', flush=True)

dev = 'cuda' if torch.cuda.is_available() else 'cpu'
print('device:', dev, flush=True)

# 时间4:1 划分 train/val (anchor层面)
n_anchor = len(anchor_dates)
n_train_anchor = int(n_anchor * 0.8)
train_mask = aid < n_train_anchor
val_mask = ~train_mask
print(f'train={train_mask.sum()} val={val_mask.sum()} anchors split at {anchor_dates[n_train_anchor]}', flush=True)

X1t = torch.from_numpy(X1.astype(np.float32))
X2t = torch.from_numpy(X2.astype(np.float32))
X3t = torch.from_numpy(X3.astype(np.float32))
yt = torch.from_numpy(np.nan_to_num(fwd10, nan=0.0).astype(np.float32))

tr_idx = np.where(train_mask)[0]
va_idx = np.where(val_mask)[0]

# 按 anchor 分组 train 内的样本 → 每个batch取同一anchor(保证截面corr有意义)
from collections import defaultdict
anchor_rows = defaultdict(list)
for i in tr_idx:
    anchor_rows[aid[i]].append(i)
anchor_list_tr = sorted(anchor_rows.keys())
anchor_rows_va = defaultdict(list)
for i in va_idx:
    anchor_rows_va[aid[i]].append(i)
anchor_list_va = sorted(anchor_rows_va.keys())


def predict_all(model, seeds_done):
    model.eval()
    preds = np.zeros(N, dtype=np.float32)
    with torch.no_grad():
        for st in range(0, N, 8192):
            en = min(st + 8192, N)
            y1, y2, y3 = model(X1t[st:en].to(dev), X2t[st:en].to(dev), X3t[st:en].to(dev))
            p = (y1 + y2 + y3) / 3
            preds[st:en] = p.cpu().numpy()
    return preds


def anchor_rankic(preds, label):
    ics = []
    for a in anchor_list_va:
        rows = np.array(anchor_rows_va[a])
        if len(rows) < 30:
            continue
        p = preds[rows]
        l = label[rows]
        m = np.isfinite(l)
        if m.sum() < 30:
            continue
        from scipy.stats import spearmanr
        ic = spearmanr(p[m], l[m]).correlation
        if np.isfinite(ic):
            ics.append(ic)
    return np.array(ics)


SEEDS = [42, 7, 2023]  # rerun all
ensemble_preds = np.zeros(N, dtype=np.float32)

for seed in SEEDS:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = MultiTaskGRU().to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    best_val, best_state, patience, bad = -9, None, 10, 0
    t0 = time.time()
    for ep in range(100):
        model.train()
        rng = np.random.default_rng(seed * 1000 + ep)
        perm = rng.permutation(anchor_list_tr)
        ep_loss, nb = 0.0, 0
        for a in perm:
            rows = np.array(anchor_rows[a])
            if len(rows) < 500:
                continue
            x1 = X1t[rows].to(dev, non_blocking=True)
            x2 = X2t[rows].to(dev, non_blocking=True)
            x3 = X3t[rows].to(dev, non_blocking=True)
            y = yt[rows].to(dev, non_blocking=True)
            y1, y2, y3 = model(x1, x2, x3)
            loss = model.loss_fn(y1, y2, y3, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item(); nb += 1
        # val IC
        preds = predict_all(model, None)
        ic5 = anchor_rankic(preds, fwd5)
        vic = ic5.mean() if len(ic5) else np.nan
        print(f'seed{seed} ep{ep}: train_loss={ep_loss/max(nb,1):.4f} valRankIC5={vic*100:.2f}% (n={len(ic5)}) [{time.time()-t0:.0f}s]', flush=True)
        if np.isfinite(vic) and vic > best_val:
            best_val, bad = vic, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                print(f'seed{seed} early stop at ep{ep}', flush=True)
                break
    if best_state:
        model.load_state_dict(best_state)
    preds = predict_all(model, None)
    ensemble_preds += preds / len(SEEDS)
    torch.save(model.state_dict(), f'results_v3/model_seed{seed}.pt')

os.makedirs('results_v3', exist_ok=True)
np.savez('results_v3/preds.npz', preds=ensemble_preds, aid=aid, sid=sid,
         fwd10=fwd10, fwd5=fwd5, anchor_dates=anchor_dates)

ic5 = anchor_rankic(ensemble_preds, fwd5)
ic10 = anchor_rankic(ensemble_preds, fwd10)
print('====== FINAL ======', flush=True)
print(f'Ensemble Val RankIC(5d)  = {ic5.mean()*100:.2f}%  std={ic5.std()*100:.2f}  ICIR={ic5.mean()/ic5.std():.2f}  IC>0={np.mean(ic5>0)*100:.1f}%', flush=True)
print(f'Ensemble Val RankIC(10d) = {ic10.mean()*100:.2f}%  std={ic10.std()*100:.2f}  ICIR={ic10.mean()/ic10.std():.2f}  IC>0={np.mean(ic10>0)*100:.1f}%', flush=True)
