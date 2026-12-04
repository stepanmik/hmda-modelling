"""Elastic-net logistická regrese: FISTA (proximální gradient) s teplými starty podél cesty lambda.

Kritérium:  (1/n) * sum log-loss  +  lam * ( alpha*||b||_1 + (1-alpha)/2 * ||b||_2^2 )     (intercept se nepenalizuje)
Konvergence: norma "gradient mapping" G = (b - prox(b - s*grad)) / s  <  tol  (nula právě v optimu).
"""
import numpy as np


def _sigmoid(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def fit_logit_enet(X, y, lam, alpha, b0=None, tol=1e-5, max_iter=3000, sample_weight=None):
    n, p = X.shape
    w = np.ones(n) if sample_weight is None else sample_weight
    w = w / w.mean()
    L = 0.25 * np.linalg.norm(X, 2) ** 2 / n * 1.0 + lam * (1 - alpha) + 1e-12   # Lipschitz konstanta hladké části
    L = max(L, 0.25 * 1.0)  # (X je standardizované; jistota)
    step = 1.0 / L
    b = np.zeros(p) if b0 is None else b0[1:].copy()
    c = 0.0 if b0 is None else float(b0[0])
    zb, zc, t = b.copy(), c, 1.0
    def smooth_grad(b_, c_):
        pr = _sigmoid(X @ b_ + c_)
        r = w * (pr - y) / n
        return X.T @ r + lam * (1 - alpha) * b_, r.sum()
    gm = np.inf; it = 0
    for it in range(1, max_iter + 1):
        gb, gc = smooth_grad(zb, zc)
        v = zb - step * gb
        b_new = np.sign(v) * np.maximum(np.abs(v) - step * lam * alpha, 0.0)
        c_new = zc - step * gc
        t_new = 0.5 * (1 + np.sqrt(1 + 4 * t * t))
        # adaptivní restart (O'Donoghue-Candes)
        if (zb - b_new) @ (b_new - b) + (zc - c_new) * (c_new - c) > 0:
            t_new = 1.0; zb, zc = b_new.copy(), c_new
        else:
            zb = b_new + (t - 1) / t_new * (b_new - b); zc = c_new + (t - 1) / t_new * (c_new - c)
        b, c, t = b_new, c_new, t_new
        if it % 10 == 0 or it == max_iter:
            gb2, gc2 = smooth_grad(b, c)
            v2 = b - step * gb2
            bb = np.sign(v2) * np.maximum(np.abs(v2) - step * lam * alpha, 0.0)
            gm = np.sqrt(np.sum(((b - bb) / step) ** 2) + gc2 ** 2)
            if gm < tol:
                break
    return np.r_[c, b], dict(iters=it, grad_map=float(gm), converged=bool(gm < tol), nnz=int((b != 0).sum()))


def predict(X, coef):
    return _sigmoid(X @ coef[1:] + coef[0])
