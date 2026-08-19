"""端到端冒烟测试: 合成数据 → prep→model→loss 可跑通, 输出形状正确"""
import numpy as np
import torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v3_model import MultiTaskGRU, corr_np

torch.manual_seed(0)
np.random.seed(0)

N = 600
# 合成: 特征含微弱预测信号
X1 = np.random.randn(N, 40, 6).astype(np.float32)
X2 = np.random.randn(N, 20, 6).astype(np.float32)
X3 = np.random.randn(N, 12, 6).astype(np.float32)
signal = X1[:, -1, 3] * 0.05   # 最后一天 close 相对值带信号
y = signal + np.random.randn(N) * 0.05

model = MultiTaskGRU()
y1, y2, y3 = model(torch.from_numpy(X1), torch.from_numpy(X2), torch.from_numpy(X3))
assert y1.shape == (N,), y1.shape
loss = model.loss_fn(y1, y2, y3, torch.from_numpy(y.astype(np.float32)))
assert torch.isfinite(loss)

# 数值检验: corr_np 与 numpy corrcoef 一致
a, b = np.random.randn(100), np.random.randn(100)
assert abs(corr_np(a, b) - np.corrcoef(a, b)[0, 1]) < 1e-10

# 梯度检验: 一步反向传播
loss.backward()
g = model.gru.weight_ih_l0.grad
assert g is not None and torch.isfinite(g).all()

print('SMOKE TEST PASSED: model forward/backward/loss OK')
