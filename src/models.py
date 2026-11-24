"""
models.py - The three models required by Project 12, written in pure NumPy
==========================================================================
  * LSTM                -> forecasts PM2.5 and NO2 at t+1        (BOUCHATAL Zakaria)
  * LinearRegressionRidge -> links PM2.5 to traffic volume        (BENZETTA Sami)
  * LogisticRegression  -> health-alert probability               (HASSINE Imane)
Plus evaluation metrics. NumPy only, so nothing has to be installed.
"""
import numpy as np

# ================================ metrics ==================================
def mae(y, p):  return float(np.mean(np.abs(y - p)))
def rmse(y, p): return float(np.sqrt(np.mean((y - p) ** 2)))
def r2(y, p):   return float(1 - np.sum((y - p) ** 2) / np.sum((y - np.mean(y)) ** 2))

def classification_report(y, prob, thr=0.5):
    pred = (prob >= thr).astype(int); y = y.astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0; rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec, f1=f1, auc=roc_auc(y, prob),
                tp=tp, tn=tn, fp=fp, fn=fn, threshold=float(thr))

def roc_auc(y, score):
    """AUC via the rank statistic (Mann-Whitney U)."""
    y = np.asarray(y).astype(int); order = np.argsort(score); ranks = np.empty(len(score))
    ranks[order] = np.arange(1, len(score) + 1)
    s = np.asarray(score)
    for v in np.unique(s[np.r_[np.diff(s[order]) == 0, False][np.argsort(order)]]):   # average ties
        m = s == v; ranks[m] = ranks[m].mean()
    n1 = y.sum(); n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")

def best_threshold(y, prob, beta=2.0):
    """Threshold maximising F-beta (beta=2 favours recall: missing a pollution peak is worse than a false alarm)."""
    best, bt = -1, 0.5
    for t in np.linspace(0.05, 0.95, 91):
        r = classification_report(y, prob, t); p, rc = r["precision"], r["recall"]
        f = (1 + beta**2) * p * rc / (beta**2 * p + rc) if (beta**2 * p + rc) else 0
        if f > best: best, bt = f, t
    return float(bt)

# ============================ linear regression ============================
class LinearRegressionRidge:
    """Ordinary least squares with a tiny L2 term (closed form, normal equations)."""
    def __init__(self, alpha=1e-6): self.alpha = alpha
    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), X]; P = self.alpha * np.eye(A.shape[1]); P[0, 0] = 0
        self.w = np.linalg.solve(A.T @ A + P, A.T @ y)
        res = y - A @ self.w; n, k = A.shape
        sigma2 = (res @ res) / (n - k)                       # standard errors of coefficients
        self.se = np.sqrt(np.diag(sigma2 * np.linalg.inv(A.T @ A + P)))
        return self
    def predict(self, X): return np.c_[np.ones(len(X)), X] @ self.w

# ============================ logistic regression ==========================
class LogisticRegression:
    """Binary logistic regression trained by Newton-Raphson (IRLS) with L2 regularisation."""
    def __init__(self, l2=1.0, iters=50): self.l2 = l2; self.iters = iters
    @staticmethod
    def _sig(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))
    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), X]; w = np.zeros(A.shape[1]); R = self.l2 * np.eye(len(w)); R[0, 0] = 0
        for _ in range(self.iters):
            p = self._sig(A @ w); g = A.T @ (p - y) + R @ w
            H = A.T @ (A * (p * (1 - p))[:, None]) + R + 1e-8 * np.eye(len(w))
            step = np.linalg.solve(H, g); w -= step
            if np.abs(step).max() < 1e-8: break
        self.w = w; return self
    def predict_proba(self, X): return self._sig(np.c_[np.ones(len(X)), X] @ self.w)

# ================================== LSTM ===================================
class LSTM:
    """Single-layer LSTM + dense output, trained with Back-Propagation Through Time (BPTT),
    Adam optimiser, gradient clipping and early stopping. Gate order: input, forget, cell, output."""
    def __init__(self, n_in, n_hidden=32, n_out=2, seed=0):
        r = np.random.default_rng(seed); H = n_hidden; self.H = H
        s = 1 / np.sqrt(H)
        self.p = {"Wx": r.uniform(-s, s, (n_in, 4 * H)), "Wh": r.uniform(-s, s, (H, 4 * H)),
                  "b": np.zeros(4 * H), "Wy": r.uniform(-s, s, (H, n_out)), "by": np.zeros(n_out)}
        self.p["b"][H:2 * H] = 1.0          # forget-gate bias = 1 (standard trick: remember by default)

    @staticmethod
    def _sig(z): return 1 / (1 + np.exp(-np.clip(z, -30, 30)))

    def forward(self, X, cache=False):
        p, H = self.p, self.H; B, T, _ = X.shape
        h = np.zeros((B, H)); c = np.zeros((B, H)); steps = []
        for t in range(T):
            z = X[:, t] @ p["Wx"] + h @ p["Wh"] + p["b"]
            i = self._sig(z[:, :H]); f = self._sig(z[:, H:2 * H]); g = np.tanh(z[:, 2 * H:3 * H]); o = self._sig(z[:, 3 * H:])
            c_new = f * c + i * g; h_new = o * np.tanh(c_new)
            if cache: steps.append((X[:, t], h, c, i, f, g, o, c_new))
            h, c = h_new, c_new
        y = h @ p["Wy"] + p["by"]
        return (y, h, steps) if cache else y

    def loss_and_grads(self, X, Y):
        p, H = self.p, self.H; y, hT, steps = self.forward(X, cache=True); B = len(X)
        err = y - Y; loss = float(np.mean(err ** 2))
        dy = 2 * err / err.size
        gr = {k: np.zeros_like(v) for k, v in p.items()}
        gr["Wy"] = hT.T @ dy; gr["by"] = dy.sum(0)
        dh = dy @ p["Wy"].T; dc = np.zeros((B, H))
        for (x, h_prev, c_prev, i, f, g, o, c) in reversed(steps):
            tc = np.tanh(c); do = dh * tc; dc = dc + dh * o * (1 - tc ** 2)
            di = dc * g; dg = dc * i; df = dc * c_prev; dc = dc * f
            dz = np.hstack([di * i * (1 - i), df * f * (1 - f), dg * (1 - g ** 2), do * o * (1 - o)])
            gr["Wx"] += x.T @ dz; gr["Wh"] += h_prev.T @ dz; gr["b"] += dz.sum(0); dh = dz @ p["Wh"].T
        return loss, gr

    def fit(self, Xtr, Ytr, Xva, Yva, epochs=60, batch=64, lr=3e-3, clip=5.0, patience=8, seed=0, verbose=True):
        rng = np.random.default_rng(seed); m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(x) for k, x in self.p.items()}; step = 0
        best, best_p, bad = np.inf, None, 0; self.history = {"train": [], "val": []}
        for ep in range(epochs):
            idx = rng.permutation(len(Xtr)); tot = 0
            for s in range(0, len(idx), batch):
                b = idx[s:s + batch]; loss, gr = self.loss_and_grads(Xtr[b], Ytr[b]); tot += loss * len(b)
                norm = np.sqrt(sum((g ** 2).sum() for g in gr.values()))
                if norm > clip: gr = {k: g * clip / norm for k, g in gr.items()}
                step += 1
                for k in self.p:                                  # Adam update
                    m[k] = 0.9 * m[k] + 0.1 * gr[k]; v[k] = 0.999 * v[k] + 0.001 * gr[k] ** 2
                    self.p[k] -= lr * (m[k] / (1 - 0.9 ** step)) / (np.sqrt(v[k] / (1 - 0.999 ** step)) + 1e-8)
            tr = tot / len(Xtr); va = float(np.mean((self.forward(Xva) - Yva) ** 2))
            self.history["train"].append(tr); self.history["val"].append(va)
            if verbose: print(f"epoch {ep + 1:3d}  train MSE {tr:.4f}  val MSE {va:.4f}")
            if va < best - 1e-5: best, bad, best_p = va, 0, {k: x.copy() for k, x in self.p.items()}
            else:
                bad += 1
                if bad >= patience:
                    if verbose: print("early stopping"); 
                    break
        if best_p is not None: self.p = best_p
        return self

    def predict(self, X, batch=1024):
        return np.vstack([self.forward(X[i:i + batch]) for i in range(0, len(X), batch)])

    def save(self, path): np.savez(path, **self.p)
    def load(self, path):
        d = np.load(path); self.p = {k: d[k] for k in d.files}; self.H = self.p["Wh"].shape[0]; return self


def gradient_check(seed=1, eps=1e-5):
    """Verify analytic BPTT gradients against finite differences (relative error should be ~1e-7)."""
    r = np.random.default_rng(seed); net = LSTM(3, 5, 2, seed); X = r.normal(size=(4, 6, 3)); Y = r.normal(size=(4, 2))
    _, gr = net.loss_and_grads(X, Y); worst = 0
    for k in net.p:
        for _ in range(6):
            idx = tuple(r.integers(0, s) for s in net.p[k].shape); old = net.p[k][idx]
            net.p[k][idx] = old + eps; lp = net.loss_and_grads(X, Y)[0]
            net.p[k][idx] = old - eps; lm = net.loss_and_grads(X, Y)[0]; net.p[k][idx] = old
            num = (lp - lm) / (2 * eps); worst = max(worst, abs(num - gr[k][idx]) / (abs(num) + abs(gr[k][idx]) + 1e-12))
    return worst
