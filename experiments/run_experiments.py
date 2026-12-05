"""Measured behaviour of the graphical lasso on a known graph.

Structure recovery with three selectors (BIC, eBIC gamma=1, oracle lambda),
the nodewise-lasso baseline, hub over-connectivity and a runtime scaling
check. Writes assets/results.json."""

import json
import time

import numpy as np

from glasso.model import (glasso, _cov, ebic, nodewise_lasso,
                          make_precision, sample_gaussian, edge_stats)


def build_graph(p_extra=4):
    """A chain with two hubs attached, the regime where the early graphical
    lasso papers measured over-connectivity."""
    edges = [(i, i + 1) for i in range(24)]
    hubs = [(2, 26), (2, 27), (2, 28), (12, 29)]
    return edges + hubs, [2, 12]


LAMS = np.array([0.04, 0.06, 0.09, 0.13, 0.2, 0.3, 0.45, 0.7])


def main():
    graph, hub_nodes = build_graph()
    out = {"lam_path": LAMS.tolist(), "recovery": [], "oracle": [],
           "nodewise": [], "hub": [], "runtime": []}

    for n in [60, 120, 240, 480]:
        sel_runs = {"bic": [], "ebic": []}
        oracle_best, oracle_lams = -1, []
        hub_deg = {h: {"bic": [], "ebic": []} for h in hub_nodes}
        nw_runs = []
        for seed in range(4):
            Theta = make_precision(graph, rho=0.4, seed=1000 + seed)
            X = sample_gaussian(Theta, n, seed=2000 + seed)
            S = _cov(X)
            thetas, scores = {}, {"bic": np.inf, "ebic": np.inf}
            for lam in LAMS:
                Th = glasso(S, lam, tol=1e-10)
                thetas[lam] = Th
                st = edge_stats(Th, graph)
                if st["f1"] > oracle_best:
                    oracle_best = st["f1"]
                if seed == 0:
                    out["oracle"].append({"n": n, "lam": float(lam), **st})
                for name, g in (("bic", 0.0), ("ebic", 1.0)):
                    sc = ebic(S, Th, n, gamma=g)
                    if sc < scores[name]:
                        scores[name] = sc
                        sel_runs[name].append(Th)
            for name in ("bic", "ebic"):
                Th = sel_runs[name][-1]
                st = edge_stats(Th, graph)
                for h in hub_nodes:
                    hub_deg[h][name].append(
                        int(np.sum(np.triu(Th, 1)[h] != 0)))
            if n in (120, 480):
                adj = nodewise_lasso(X, lam=0.15)
                nw_runs.append(edge_stats(adj.astype(float), graph))
        row = {"n": n}
        for name in ("bic", "ebic"):
            runs = [edge_stats(Th, graph) for Th in sel_runs[name]]
            row[name] = {k: round(float(np.mean([r[k] for r in runs])), 3)
                         for k in ("tpr", "fpr", "f1")}
        row["oracle_f1"] = round(oracle_best, 3)
        out["recovery"].append(row)
        out["hub"].append({"n": n, **{f"hub{h}_{k}": float(np.mean(v))
                                      for h in hub_nodes
                                      for k, v in hub_deg[h].items()}})
        if nw_runs:
            out["nodewise"].append({"n": n, **{k: round(float(np.mean(
                [r[k] for r in nw_runs])), 3) for k in ("tpr", "fpr", "f1")}})
        print("n", n, "bic", row["bic"], "ebic", row["ebic"],
              "oracle_f1", row["oracle_f1"])

    for p in [10, 20, 40]:
        rng = np.random.default_rng(7)
        X = rng.normal(size=(4 * p, p))
        S = _cov(X)
        t0 = time.time()
        glasso(S, 0.03)
        dt = time.time() - t0
        out["runtime"].append({"p": p, "seconds": round(dt, 3)})
        print("p", p, "runtime", round(dt, 3), "s")

    with open("assets/results.json", "w") as f:
        json.dump(out, f, indent=1)
    print("results written")


if __name__ == "__main__":
    main()
