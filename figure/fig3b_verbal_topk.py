"""Fig. 3b: verbal stage boundaries from MAE t-SNE features of the top-k moras (k = 1-300).

For every infant and every k, the monthly acoustic vector is the concatenation of the mean MAE
t-SNE features (x, y) of the infant's k most frequent moras (months without a mora are 0).
Counts only select the k moras; the clustering uses acoustic features only (no count ratios).
Stages are quantified as for Fig. 3a (standardize -> Ward clustering -> order clusters by mean
age -> boundaries with minimum classification error; ties: earliest boundary set), with
4 stages for infants 1-3, 3 for infant 4 and 2 for infant 5 (Methods 6.9).

Input : stat/human_verbal_all_moras_infant{1..5}.csv  (monthly count and mean t-SNE per mora)
Output: out/fig3/fig3b_verbal_topk.{png,pdf}, out/fig3/source_data_fig3b.csv

Run from figure/:  python fig3b_verbal_topk.py   (about 3 min on a CPU)
"""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler

STAT, OUT = Path("stat"), Path("out/fig3")
OUT.mkdir(parents=True, exist_ok=True)
N_STAGES = {1: 4, 2: 4, 3: 4, 4: 3, 5: 2}
TOPK = range(1, 301)
PUBLISHED = {"b1": (1500, 8.2), "b2": (1200, 22.4), "b3": (900, 37.1)}   # n, mean month (Section 3.3)


def stage_boundaries(ages, X, n):
    lab = fcluster(linkage(StandardScaler().fit_transform(X), method="ward"), n, "maxclust")
    mean_age = {c: ages[lab == c].mean() for c in np.unique(lab)}
    order = sorted(mean_age, key=mean_age.get)                      # earliest cluster = stage 1
    stage = np.array([order.index(c) + 1 for c in lab])
    best, err = None, np.inf
    for b in combinations(np.unique(ages), n - 1):
        e = int(((1 + (ages[:, None] > np.array(b)).sum(1)) != stage).sum())
        if e < err:
            best, err = b, e
    return [int(x) for x in best], err


rows = []
for infant, n in N_STAGES.items():
    df = pd.read_csv(STAT / f"human_verbal_all_moras_infant{infant}.csv")
    counts = df.filter(regex="_count$").sum()
    moras = [c[:-len("_count")] for c in counts.sort_values(ascending=False, kind="stable").index]
    ages = df.age_months.to_numpy()
    for k in TOPK:
        X = df[[f"{m}_tsne_{a}" for m in moras[:k] for a in "xy"]].to_numpy(float)
        b, err = stage_boundaries(ages, X, n)
        rows.append(dict(infant=infant, n_stages=n, topk=k, **{f"b{j + 1}": x for j, x in enumerate(b)},
                         errors=err, n_months=len(ages)))
    print(f"infant {infant}: done")

res = pd.DataFrame(rows)
res.to_csv(OUT / "source_data_fig3b.csv", index=False)
for b, (n_pub, mu_pub) in PUBLISHED.items():
    s = res[b].dropna()
    ok = len(s) == n_pub and round(s.mean(), 1) == mu_pub
    print(f"{b}: n = {len(s)}, mean = {s.mean():.1f} months  (paper: n = {n_pub}, mean = {mu_pub})  "
          f"{'OK' if ok else 'MISMATCH'}")

fig, ax = plt.subplots(figsize=(8, 2.5))
for b, color in zip(PUBLISHED, ["#1f77b4", "#ff7f0e", "#2ca02c"]):
    s = res[b].dropna()
    ax.hist(s, bins=np.arange(0, 52) - 0.5, color=color, alpha=0.7,
            label=f"boundary {b[1]} (n = {len(s)}, mean {s.mean():.1f})")
ax.set_xlabel("Age (months)"); ax.set_ylabel("Count"); ax.set_xlim(-0.5, 50.5)
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"fig3b_verbal_topk.{ext}", dpi=300)
print(f"saved to {OUT}")
