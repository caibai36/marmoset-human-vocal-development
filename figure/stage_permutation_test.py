"""Permutation test for developmental stages (Methods "Permutation test"; Figs. 2-3).

For every infant, the daily (marmoset) or monthly (human) behavior vectors are re-assigned to
random ages 1,000 times, and the identical stage procedure is re-run on each shuffle:
standardize -> Ward clustering cut at n_stages -> order clusters by age -> minimum classification
error (MCE) over contiguous age boundaries.  p = (#{MCE_null <= MCE_obs} + 1) / (n_valid + 1).
Shuffles whose cut yields fewer than n_stages clusters are excluded (as in the original analysis).

Reads only the saved behavior vectors in stat/:
  marmoset_infant_family{A..F}.csv, human_affective_infant{1..5}.csv, human_verbal_infant{1..5}.csv
Random draws are identical to the original analysis: one generator per infant, seeded with
SeedSequence([42, infant index]).

Run from figure/:  python stage_permutation_test.py   (about 3 min on a CPU)
"""
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage, fcluster
from sklearn.preprocessing import StandardScaler

ROOT = Path(".")                        # run from figure/
STAT = ROOT / "stat"
SAVE_RESULTS = False                    # True: write null draws + summary to out/permutation_test/
COMPARE_WITH_PAPER = True               # True: print the published values next to the results
N_PERM, BASE_SEED = 1000, 42
FEATURES = r"_(ratio|tsne_x|tsne_y)$"   # count ratios + mean MAE t-SNE of each vocal type

# analysis: (file pattern, age column, {infant: n_stages}, infants ordered by stages by earliest age)
ANALYSES = {
    "marmoset": ("marmoset_infant_family{}.csv", "age_days", dict.fromkeys("ABCDEF", 3), {"D"}),
    "human affective": ("human_affective_infant{}.csv", "age_months", {1: 3, 2: 3, 3: 3, 4: 2, 5: 2}, set()),
    "human verbal": ("human_verbal_infant{}.csv", "age_months", {1: 4, 2: 4, 3: 4, 4: 3, 5: 2}, set()),
}
PUBLISHED = {  # observed MCE %, median null MCE %, p   (paper, Sections 3.1-3.3; used if COMPARE_WITH_PAPER)
    "marmoset": [(7.3, 39.6, .001), (7.6, 45.7, .001), (4.1, 33.0, .001), (10.7, 25.3, .001), (1.0, 39.6, .001), (6.1, 34.7, .001)],
    "human affective": [(9.4, 43.4, .001), (19.2, 38.5, .001), (13.0, 32.6, .001), (12.8, 30.8, .001), (0.0, 18.2, .026)],
    "human verbal": [(13.2, 56.6, .001), (7.7, 48.1, .001), (15.2, 39.1, .001), (17.9, 48.7, .001), (0.0, 18.2, .026)],
}


def stage_mce(X, ages, n_stages, by_earliest=False):
    """MCE (fraction of misclassified ages) of the stage procedure; None if the cut is degenerate."""
    labels = fcluster(linkage(StandardScaler().fit_transform(X), method="ward"), n_stages, "maxclust")
    clusters = np.unique(labels)
    if len(clusters) < n_stages:
        return None
    key = {c: (ages[labels == c].min() if by_earliest else ages[labels == c].mean()) for c in clusters}
    order = sorted(key, key=key.get)                                  # earliest cluster = stage 1
    stage = np.array([order.index(c) + 1 for c in labels])
    bounds = np.array(list(combinations(np.unique(ages), n_stages - 1)))   # all boundary sets
    predicted = 1 + (ages[None, :, None] > bounds[:, None, :]).sum(axis=2)
    return (predicted != stage).sum(axis=1).min() / len(ages)


rows, draws = [], []
for analysis, (pattern, age_col, stages, earliest) in ANALYSES.items():
    for idx, infant in enumerate(stages):
        df = pd.read_csv(STAT / pattern.format(infant))
        X, ages = df.filter(regex=FEATURES).to_numpy(float), df[age_col].to_numpy()
        n_stages, by_earliest = stages[infant], infant in earliest

        observed = stage_mce(X, ages, n_stages, by_earliest)
        rng = np.random.default_rng(int(np.random.SeedSequence([BASE_SEED, idx]).generate_state(1)[0]))
        null = np.array([stage_mce(X[rng.permutation(len(ages))], ages, n_stages, by_earliest)
                         for _ in range(N_PERM)], dtype=float)                 # None -> nan (degenerate)
        valid = null[~np.isnan(null)]
        n_le = int((valid <= observed).sum())
        rows.append(dict(analysis=analysis, infant=infant, n_stages=n_stages, n_ages=len(ages),
                         observed_mce_pct=100 * observed, median_null_mce_pct=100 * np.median(valid),
                         n_null_le_observed=n_le, n_valid=len(valid), p=(n_le + 1) / (len(valid) + 1)))
        draws.append(pd.DataFrame(dict(analysis=analysis, infant=infant, permutation=range(N_PERM),
                                       null_mce_pct=100 * null)))
        print(f"{analysis:16s} infant {infant}: done")

summary = pd.DataFrame(rows)
for analysis, s in summary.groupby("analysis", sort=False):
    cols = ["infant", "observed_mce_pct", "median_null_mce_pct", "p", "n_valid"]
    if COMPARE_WITH_PAPER:
        pub = np.array(PUBLISHED[analysis])
        s = s.assign(paper_obs=pub[:, 0], paper_median=pub[:, 1], paper_p=pub[:, 2])
        s["matches"] = (s.observed_mce_pct.round(1) == s.paper_obs) & \
                       (s.median_null_mce_pct.round(1) == s.paper_median) & (s.p.round(3) == s.paper_p)
        cols += ["paper_obs", "paper_median", "paper_p", "matches"]
    print(f"\n=== {analysis} (N = {N_PERM}) ===")
    print(s[cols].round(4).to_string(index=False))
    print(f"observed MCE {s.observed_mce_pct.min():.1f}-{s.observed_mce_pct.max():.1f}%, "
          f"median null MCE {s.median_null_mce_pct.min():.1f}-{s.median_null_mce_pct.max():.1f}%")

if SAVE_RESULTS:
    out = ROOT / "out" / "permutation_test"
    out.mkdir(exist_ok=True)
    summary.to_csv(out / "permutation_summary.csv", index=False)
    pd.concat(draws).to_csv(out / "permutation_null_draws.csv", index=False)
    print(f"\nsaved to {out}")
