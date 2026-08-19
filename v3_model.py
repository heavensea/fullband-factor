"""
v3 模型 — 严格按华泰研报图表50/51
共享 GRU(6→30,1层) → BN → 3×FC(30→1) → 等权合成
Loss = -[corr(ŷ1,y)+corr(ŷ2,y)+corr(ŷ3,y)] + 0.01·Σcorr(ŷi,ŷj)
"""
import torch, torch.nn as nn, torch.nn.functional as Fn


class MultiTaskGRU(nn.Module):
    def __init__(self, feat_dim=6, hidden=30, lambda_corr=0.01):
        super().__init__()
        self.gru = nn.GRU(feat_dim, hidden, num_layers=1, batch_first=True)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.bn3 = nn.BatchNorm1d(hidden)
        self.fc1 = nn.Linear(hidden, 1)
        self.fc2 = nn.Linear(hidden, 1)
        self.fc3 = nn.Linear(hidden, 1)
        self.lambda_corr = lambda_corr

    def forward(self, x1, x2, x3):
        h1, _ = self.gru(x1)  # (N,40,30)
        h2, _ = self.gru(x2)  # (N,20,30)
        h3, _ = self.gru(x3)  # (N,12,30)
        # GRU输出取最后时刻? 研报图表50结构: GRU→BN→FC。取序列末态
        z1 = self.bn1(h1[:, -1])
        z2 = self.bn2(h2[:, -1])
        z3 = self.bn3(h3[:, -1])
        y1 = self.fc1(z1).squeeze(-1)
        y2 = self.fc2(z2).squeeze(-1)
        y3 = self.fc3(z3).squeeze(-1)
        return y1, y2, y3

    def loss_fn(self, y1, y2, y3, target):
        # IC loss (Spearman近似: Pearson on rank? 研报用corr, 此处用Pearson, 简单稳妥)
        def corr(a, b):
            a = a - a.mean()
            b = b - b.mean()
            num = (a * b).mean()
            den = a.std() * b.std() + 1e-8
            return num / den
        l_ic = -(corr(y1, target) + corr(y2, target) + corr(y3, target))
        l_corr = corr(y1, y2) + corr(y1, y3) + corr(y2, y3)
        return l_ic + self.lambda_corr * l_corr


def corr_np(a, b):
    import numpy as np
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    m = np.isfinite(a) & np.isfinite(b)
    a, b = a[m], b[m]
    if len(a) < 10:
        return np.nan
    a = (a - a.mean()) / (a.std() + 1e-12)
    b = (b - b.mean()) / (b.std() + 1e-12)
    return float((a * b).mean())
