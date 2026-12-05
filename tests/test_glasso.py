"""Objective, optimality and recovery checks for the graphical lasso."""

import numpy as np

from glasso.model import (glasso, objective, kkt_violation, ebic,
                          select_lambda, nodewise_lasso, make_precision,
                          sample_gaussian, edge_stats, _cov)


def chain_graph(p):
    return [(i, i + 1) for i in range(p - 1)]


def test_small_problem_satisfies_kkt():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    S = _cov(X)
    Theta = glasso(S, lam=0.3)
    assert kkt_violation(S, Theta, 0.3) < 1e-4


def test_objective_decreases_every_sweep():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(150, 8))
    S = _cov(X)
    Theta, hist = glasso(S, lam=0.2, track=True)
    assert len(hist) > 1
    diffs = np.diff(hist)
    assert (diffs <= 1e-9).all(), diffs.max()


def test_solution_symmetric_and_positive_definite():
    rng = np.random.default_rng(2)
    X = rng.normal(size=(100, 10))
    S = _cov(X)
    Theta = glasso(S, lam=0.1)
    assert np.allclose(Theta, Theta.T)
    assert np.linalg.eigvalsh(Theta).min() > 0


def test_huge_lambda_gives_empty_graph():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(100, 8))
    S = _cov(X)
    Theta = glasso(S, lam=50.0)
    assert np.count_nonzero(np.triu(Theta, 1)) == 0
    # with an empty graph the diagonal solves -log t + S_ii t on its own
    assert np.allclose(np.diag(Theta), 1.0 / np.diag(S), atol=1e-3)


def test_zero_lambda_recovers_sample_precision():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(3000, 5))
    S = _cov(X)
    Theta = glasso(S, lam=1e-6)
    Sinv = np.linalg.inv(S)
    Sinv = (Sinv + Sinv.T) / 2
    assert np.max(np.abs(Theta - Sinv)) < 0.05


def test_recovers_chain_structure():
    graph = chain_graph(8)
    Theta = make_precision(graph, rho=0.4, seed=5)
    X = sample_gaussian(Theta, 2000, seed=6)
    Theta_hat, lam = select_lambda(X, np.array([0.05, 0.1, 0.2, 0.4]))
    stats = edge_stats(Theta_hat, graph)
    assert stats["tpr"] == 1.0
    assert stats["fp"] == 0


def test_ebic_prefers_the_true_model_over_dense_ones():
    graph = chain_graph(8)
    Theta = make_precision(graph, rho=0.4, seed=7)
    X = sample_gaussian(Theta, 500, seed=8)
    S = _cov(X)
    scores = []
    for lam in np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8]):
        Th = glasso(S, lam)
        scores.append((ebic(S, Th, 500), lam, int((np.triu(Th, 1) != 0).sum())))
    best = min(scores)
    assert best[1] in (0.05, 0.1)


def test_nodewise_lasso_symmetrizes_by_and():
    graph = chain_graph(6)
    Theta = make_precision(graph, rho=0.4, seed=9)
    X = sample_gaussian(Theta, 1500, seed=10)
    adj = nodewise_lasso(X, lam=0.15)
    assert adj.dtype == bool
    true = np.zeros((6, 6), dtype=bool)
    for i, j in graph:
        true[i, j] = True
    # AND rule keeps only edges found in both directions
    assert np.all(adj == adj.T)
    assert adj[0, 1] and adj[4, 5]


def test_edge_stats_sanity():
    p = 4
    Theta = np.eye(p)
    Theta[0, 1] = Theta[1, 0] = 0.3
    Theta[2, 3] = Theta[3, 2] = 0.3
    graph = [(0, 1)]
    stats = edge_stats(Theta, graph)
    assert stats["tp"] == 1 and stats["fp"] == 1
    assert stats["tpr"] == 1.0
