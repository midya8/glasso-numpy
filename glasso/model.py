"""Graphical lasso: l1-penalized precision estimation by proximal gradient
(FISTA) on the precision matrix, plus nodewise lasso as a baseline and
eBIC model selection."""

import numpy as np


def objective(S, Theta, lam):
    """-log det Theta + tr(S Theta) + lam * |Theta_offdiag|_1, undirected
    edges counted once."""
    sign, logdet = np.linalg.slogdet(Theta)
    if sign <= 0:
        return np.inf
    off = np.triu(Theta, 1)
    return -logdet + np.sum(S * Theta) + lam * 2.0 * np.sum(np.abs(off))


def _cov(X):
    Xc = X - X.mean(axis=0)
    return (Xc.T @ Xc) / len(X)


def _soft_off(M, lam):
    """Prox of lam * |.|_1 on the off-diagonal: soft-threshold upper-triangle
    entries, keep the diagonal (unpenalized), mirror."""
    upper = np.triu(M, 1)
    soft = np.sign(upper) * np.maximum(np.abs(upper) - lam, 0.0)
    return np.diag(np.diag(M)) + soft + soft.T


def glasso(S, lam, max_iter=10000, tol=1e-10, Theta0=None, track=False):
    """FISTA on f(Theta) = -log det Theta + tr(S Theta); the prox
    soft-thresholds off-diagonal entries by lam and leaves the diagonal
    alone. Backtracking enforces the descent lemma, and a momentum step
    that would lose objective is dropped in favour of a plain gradient
    step, so the objective never increases. Returns Theta, and with
    track=True also the objective history."""
    p = S.shape[0]
    Theta = np.eye(p) if Theta0 is None else Theta0.copy()
    Y = Theta.copy()
    t = 1.0
    L = 1.0
    momentum = False
    hist = []
    prev_obj = np.inf
    for it in range(max_iter):
        G = S - np.linalg.inv(Y)
        obj_y = objective(S, Y, lam)
        accepted = False
        pen_y = 2.0 * lam * np.sum(np.abs(np.triu(Y, 1)))
        for _ in range(80):
            # prox of (1/L) * lam * |.|_1 at Y - grad/L: threshold lam / L
            Xn = _soft_off(Y - G / L, lam / L)
            obj_n = objective(S, Xn, lam)
            diff = Xn - Y
            pen_x = 2.0 * lam * np.sum(np.abs(np.triu(Xn, 1)))
            # quadratic model of the full objective at Xn; Xn minimizes it
            # over all z, so acceptance also bounds obj_n by obj_y
            q = (obj_y - pen_y) + np.sum(G * diff) + 0.5 * L * np.sum(diff * diff) + pen_x
            if obj_n <= q + 1e-12:
                accepted = True
                break
            L *= 2.0
        if not accepted:
            break
        if momentum and obj_n > objective(S, Theta, lam):
            # momentum overshot: drop it and retry as a plain gradient
            # step from Theta
            momentum = False
            Y = Theta.copy()
            continue
        t_next = 1.0 if not momentum else (1 + np.sqrt(1 + 4 * t * t)) / 2
        Y = Xn if t_next == 1.0 else Xn + ((t - 1) / t_next) * (Xn - Theta)
        Theta = Xn
        t = t_next
        momentum = True
        if track:
            hist.append(objective(S, Theta, lam))
        if abs(prev_obj - obj_n) < tol * max(1.0, abs(obj_n)):
            break
        prev_obj = obj_n
    Theta = (Theta + Theta.T) / 2
    return (Theta, hist) if track else Theta


def kkt_violation(S, Theta, lam):
    """Max off-diagonal KKT violation of the stationary condition
    Theta^{-1} = S + lam * sign(Theta_off)."""
    G = S - np.linalg.inv(Theta)
    G = (G + G.T) / 2
    iu = np.triu_indices(Theta.shape[0], 1)
    off_g = np.abs(G[iu])
    off_t = np.abs(Theta[iu])
    viol = np.where(off_t > 0, np.abs(off_g - lam), np.maximum(off_g - lam, 0.0))
    return float(viol.max()) if viol.size else 0.0


def ebic(S, Theta, n, gamma=1.0):
    """Extended BIC for Gaussian graphical models (Chen & Chen 2012)."""
    _, logdet = np.linalg.slogdet(Theta)
    edges = int(np.sum(np.triu(Theta, 1) != 0))
    df = Theta.shape[0] + edges
    ll = 0.5 * n * (logdet - np.sum(S * Theta))
    return -2 * ll + df * np.log(n) + gamma * df * 2 * np.log(Theta.shape[0])


def select_lambda(X, lams, gamma=1.0):
    """Fit a lambda path with warm starts, return the Theta with the
    smallest eBIC (gamma=0 is plain BIC)."""
    n, p = X.shape
    S = _cov(X)
    best, best_score, Theta_ws = None, np.inf, None
    for lam in lams:
        Theta = glasso(S, lam, Theta0=Theta_ws)
        Theta_ws = Theta
        score = ebic(S, Theta, n, gamma)
        if score < best_score:
            best_score, best = score, (Theta, lam)
    return best[0], best[1]


def nodewise_lasso(X, lam):
    """Baseline: regress each column on the rest with l1, symmetrize by the
    AND rule."""
    n, p = X.shape
    Xc = X - X.mean(axis=0)
    adj = np.zeros((p, p), dtype=bool)
    for j in range(p):
        others = [i for i in range(p) if i != j]
        y = Xc[:, j]
        Z = Xc[:, others]
        beta = _cd_nodewise(Z, y, lam, n)
        sel = np.zeros(p, dtype=bool)
        sel[others] = beta != 0
        adj[j] = sel
    return adj & adj.T


def _cd_nodewise(Z, y, lam, n, max_iter=2000, tol=1e-9):
    """Standardized lasso by cyclic coordinate descent."""
    norms = np.sqrt(np.sum(Z * Z, axis=0))
    # scale to unit variance (column norm sqrt(n)) so the threshold is on
    # the correlation scale
    scale = np.where(norms > 0, np.sqrt(n) / norms, 0.0)
    Zs = Z * scale
    b = np.zeros(Z.shape[1])
    r = y - Zs @ b
    for _ in range(max_iter):
        max_step = 0.0
        for k in range(Z.shape[1]):
            zk = Zs[:, k]
            if norms[k] <= 0:
                b[k] = 0.0
                continue
            t = zk @ (r + zk * b[k]) / n
            new = np.sign(t) * max(abs(t) - lam, 0.0)
            step = new - b[k]
            if step:
                r -= zk * step
            max_step = max(max_step, abs(step))
            b[k] = new
        if max_step < tol * max(1.0, np.max(np.abs(b))):
            break
    return b * np.sqrt(n) / np.where(norms > 0, norms, 1.0)


def make_precision(graph, rho=0.4, seed=0):
    """Precision of a Gaussian graphical model: weight rho with a random
    sign on each edge, diagonal makes it diagonally dominant."""
    rng = np.random.default_rng(seed)
    p = graph_p(graph)
    Theta = np.eye(p)
    for i, j in graph:
        w = rho * rng.choice([-1.0, 1.0])
        Theta[i, j] = w
        Theta[j, i] = w
    for i in range(p):
        Theta[i, i] = np.abs(Theta[i]).sum() + 0.1
    return Theta


def graph_p(graph):
    return max(max(i, j) for i, j in graph) + 1


def sample_gaussian(Theta, n, seed=0):
    rng = np.random.default_rng(seed)
    p = Theta.shape[0]
    return rng.multivariate_normal(np.zeros(p), np.linalg.inv(Theta), size=n)


def edge_stats(Theta, graph):
    """TPR, FPR and edge F1 of the support of Theta against the true graph."""
    p = Theta.shape[0]
    est = np.triu(Theta, 1) != 0
    true = np.zeros((p, p), dtype=bool)
    for i, j in graph:
        true[i, j] = True
    tp = int(np.sum(est & true))
    fp = int(np.sum(est & ~true))
    fn = int(np.sum(~est & true))
    tpr = tp / (tp + fn) if tp + fn else 1.0
    fpr = fp / max(1, int((~true).sum()))
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * tpr / (prec + tpr) if prec + tpr else 0.0
    return {"tpr": tpr, "fpr": fpr, "f1": f1, "fp": fp, "tp": tp}
