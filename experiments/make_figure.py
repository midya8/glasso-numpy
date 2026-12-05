"""Two-panel figure from assets/results.json: edge recovery against sample
size, and hub degree against sample size."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter

r = json.load(open("assets/results.json"))

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))

ns = [row["n"] for row in r["recovery"]]
ax = axes[0]
ax.plot(ns, [row["oracle_f1"] for row in r["recovery"]], "k--o",
        label="oracle lambda", ms=4)
ax.plot(ns, [row["bic"]["f1"] for row in r["recovery"]], "o-",
        label="glasso + BIC", ms=4)
ax.plot(ns, [row["ebic"]["f1"] for row in r["recovery"]], "s-",
        label="glasso + eBIC", ms=4)
nw = {row["n"]: row["f1"] for row in r["nodewise"]}
ax.plot(list(nw), list(nw.values()), "^-", label="nodewise lasso", ms=4)
ax.set_xscale("log")
for a in (ax,):
    a.xaxis.set_major_locator(FixedLocator(ns))
    a.xaxis.set_major_formatter(FixedFormatter([str(n) for n in ns]))
    a.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
ax.set_xlabel("samples n")
ax.set_ylabel("edge F1")
ax.set_title("Structure recovery, 28-edge graph, p=30")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)

ax = axes[1]
for hub, true_deg, marker in (("hub2", 4, "o"), ("hub12", 2, "s")):
    ax.plot(ns, [row[f"{hub}_bic"] for row in r["hub"]], marker + "-",
            label=f"hub {hub[3:]}, BIC (true deg {true_deg})", ms=4)
    ax.plot(ns, [row[f"{hub}_ebic"] for row in r["hub"]], marker + "--",
            label=f"hub {hub[3:]}, eBIC", ms=4, alpha=0.6)
ax.axhline(4, color="grey", lw=0.6)
ax.axhline(2, color="grey", lw=0.6)
ax.set_xscale("log")
for a in (ax,):
    a.xaxis.set_major_locator(FixedLocator(ns))
    a.xaxis.set_major_formatter(FixedFormatter([str(n) for n in ns]))
    a.tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
ax.set_xlabel("samples n")
ax.set_ylabel("recovered hub degree")
ax.set_title("Hub edges come back late")
ax.legend(fontsize=7)
ax.grid(alpha=0.3)

fig.tight_layout()
fig.savefig("assets/recovery.png", dpi=140)
print("figure saved")
