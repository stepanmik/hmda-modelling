"""Logistický model s náhodným interceptem banky (Laplaceova aproximace), bez statsmodels.

Model:   logit P(y_ij = 1) = x_ij' b + u_g ,   u_g ~ N(0, s^2),   volitelně ridge penalizace  lam_j * b_j^2 / 2 .
Odhad:   pro dané s maximalizujeme společné penalizované kritérium přes (b, u) střídavě
         (IRLS pro b s offsetem u_g, skalární Newton pro každé u_g); s se volí maximalizací
         Laplaceovy aproximace marginální věrohodnosti (ohraničená 1D optimalizace).
Konvergence: norma gradientu společného kritéria (škálovaná n) a počet iterací se vrací.
"""
import numpy as np
from scipy.optimize import minimize_scalar


def _sig(z):
    return 0.5 * (1 + np.tanh(0.5 * z))


def fit_given_sigma(X, y, g, G, s, lam, b=None, u=None, tol=1e-7, max_iter=60):
    n, p = X.shape
    b = np.zeros(p) if b is None else b.copy()
    u = np.zeros(G) if u is None else u.copy()
    P = np.diag(lam)
    info = {}
    for it in range(1, max_iter + 1):
        eta = X @ b + u[g]
        mu = _sig(eta); W = mu * (1 - mu) + 1e-10
        # krok pro u (skalární Newton, vektorově)
        Hg = np.bincount(g, W, G); Sg = np.bincount(g, y - mu, G)
        u_new = u + (Sg - u / s**2) / (Hg + 1 / s**2)
        eta = X @ b + u_new[g]; mu = _sig(eta); W = mu * (1 - mu) + 1e-10
        # krok pro b (IRLS s offsetem)
        z = X @ b + (y - mu) / W          # pracovní odezva bez offsetu u
        XtW = X.T * W
        A = XtW @ X + P
        b_new = np.linalg.solve(A, XtW @ z)
        du = np.max(np.abs(b_new - b)) + np.max(np.abs(u_new - u))
        b, u = b_new, u_new
        if du < tol:
            break
    eta = X @ b + u[g]; mu = _sig(eta)
    gb = X.T @ (y - mu) - lam * b
    gu = np.bincount(g, y - mu, G) - u / s**2
    Hg = np.bincount(g, mu * (1 - mu), G)
    info = dict(iters=it, grad_norm_b=float(np.linalg.norm(gb) / len(y)), grad_norm_u=float(np.linalg.norm(gu) / len(y)))
    return b, u, Hg, info


def laplace_loglik(X, y, g, G, b, u, Hg, s, lam):
    eta = X @ b + u[g]
    ll = np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * np.sum(lam * b**2)
    ll += -0.5 * np.sum(u**2) / s**2 - G * np.log(s) - 0.5 * np.sum(np.log(1 + s**2 * Hg))
    return ll


def fit(X, y, g, lam=None, s_bounds=(0.05, 3.0), s_fixed=None):
    """X: ndarray (včetně sloupce konstant), g: celočíselné kódy bank 0..G-1."""
    X = np.asarray(X, float); y = np.asarray(y, float); g = np.asarray(g, int)
    G = int(g.max()) + 1; p = X.shape[1]
    lam = np.zeros(p) if lam is None else np.asarray(lam, float)
    state = {"b": None, "u": None}
    trace = []
    def obj(ls):
        s = np.exp(ls)
        b, u, Hg, info = fit_given_sigma(X, y, g, G, s, lam, state["b"], state["u"])
        state["b"], state["u"] = b, u
        v = -laplace_loglik(X, y, g, G, b, u, Hg, s, lam)
        trace.append((float(s), float(v)))
        return v
    if s_fixed is None:
        r = minimize_scalar(obj, bounds=(np.log(s_bounds[0]), np.log(s_bounds[1])), method="bounded", options=dict(xatol=1e-3))
        s = float(np.exp(r.x))
    else:
        s = s_fixed
    b, u, Hg, info = fit_given_sigma(X, y, g, G, s, lam, state["b"], state["u"], tol=1e-9, max_iter=200)
    info.update(sigma=s, sigma_evals=len(trace), loglik_laplace=float(laplace_loglik(X, y, g, G, b, u, Hg, s, lam)))
    # kovariance b (Schurův doplněk přes banky)
    eta = X @ b + u[g]; mu = _sig(eta); W = mu * (1 - mu)
    A = (X.T * W) @ X + np.diag(lam)
    xw = np.zeros((G, p))
    np.add.at(xw, g, X * W[:, None])
    A = A - (xw / (Hg + 1 / s**2)[:, None]).T @ xw
    cov = np.linalg.inv(A)
    return dict(b=b, u=u, s=s, cov=cov, info=info, trace=trace)


def predict(X, g_new, res, known=None):
    """Pro neznámé banky (g_new = -1) je intercept nula."""
    eta = np.asarray(X, float) @ res["b"]
    if g_new is not None:
        g_new = np.asarray(g_new, int); m = g_new >= 0
        eta = eta + np.where(m, res["u"][np.where(m, g_new, 0)], 0.0)
    return _sig(eta)
