#!/usr/bin/env python3
"""V2 sustainability analysis for 52 AI infrastructure repos."""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

sns.set_style("whitegrid")
os.makedirs("figures", exist_ok=True)

# ── Category / outcome colours ──────────────────────────────────────────
CAT_COLORS = {"inference": "#3498db", "training": "#e74c3c", "agents": "#2ecc71"}
OUT_COLORS = {
    "thriving": "#2C5F2D",
    "niche-active": "#84B59F",
    "at-risk": "#F9E795",
    "declining": "#E89B5A",
    "abandoned": "#990011",
}
OUTCOME_ORDER = ["thriving", "niche-active", "at-risk", "declining", "abandoned"]
CAT_ORDER = ["inference", "training", "agents"]

# ── Load data ───────────────────────────────────────────────────────────
df = pd.read_csv("data/metrics_v2.csv")

# =====================================================================
# 1. OUTCOME CLASSIFICATION
# =====================================================================
def classify_metric_m(m):
    if pd.isna(m): return "low"
    if m >= 10: return "high"
    if m >= 4:  return "medium"
    return "low"

def classify_metric_b(b):
    if pd.isna(b) or b <= 1: return "low"
    if b == 2: return "medium"
    return "high"

def classify_metric_d(d):
    if pd.isna(d): return "na"
    if d >= 1000: return "high"
    if d >= 100:  return "medium"
    return "low"

def composite_outcome(row):
    m = classify_metric_m(row["active_maintenance_months_12mo"])
    b = classify_metric_b(row["bus_factor_12mo"])
    d = classify_metric_d(row["dependent_repos"])

    # Thriving: M=High AND B in {High, Medium} AND D in {High, Medium}
    if m == "high" and b in ("high", "medium") and d in ("high", "medium"):
        return "thriving"
    # Niche-active: M=High AND (B=Low OR D=Low OR D=N/A)
    if m == "high" and (b == "low" or d == "low" or d == "na"):
        return "niche-active"
    # Declining: M=Low AND (D=High OR D=Medium), OR M=Medium AND D=Low AND B=Low
    # (check before at-risk because the second clause overlaps M=Medium)
    if m == "low" and d in ("high", "medium"):
        return "declining"
    if m == "medium" and d == "low" and b == "low":
        return "declining"
    # At-risk: M=Medium AND any B, any D
    if m == "medium":
        return "at-risk"
    # Abandoned: M=Low AND D=Low AND B=Low (or None)
    if m == "low" and d in ("low", "na") and b == "low":
        return "abandoned"
    # Fallback for M=Low, D=Low, B not low (unlikely edge)
    if m == "low":
        return "abandoned"

    return "unclassified"

df["outcome_v2"] = df.apply(composite_outcome, axis=1)
df.to_csv("data/metrics_v2_classified.csv", index=False)
print("Saved data/metrics_v2_classified.csv\n")

# =====================================================================
# 2. TABLES
# =====================================================================
print("=" * 80)
print("TABLE 1: Outcome distribution by category")
print("=" * 80)

rows = []
for cat in CAT_ORDER:
    sub = df[df.category == cat]
    n = len(sub)
    counts = sub.outcome_v2.value_counts()
    active_rate = (sub.active_maintenance_months_12mo >= 10).sum() / n * 100
    row = {"Category": cat, "n": n}
    for o in OUTCOME_ORDER:
        c = counts.get(o, 0)
        row[o] = f"{c} ({c/n*100:.0f}%)"
    row["Active rate"] = f"{active_rate:.0f}%"
    rows.append(row)

# Totals
n = len(df)
counts = df.outcome_v2.value_counts()
active_rate = (df.active_maintenance_months_12mo >= 10).sum() / n * 100
tot = {"Category": "**Total**", "n": n}
for o in OUTCOME_ORDER:
    c = counts.get(o, 0)
    tot[o] = f"{c} ({c/n*100:.0f}%)"
tot["Active rate"] = f"{active_rate:.0f}%"
rows.append(tot)

t1 = pd.DataFrame(rows)
print(t1.to_markdown(index=False))
print()

# ── Table 2 ─────────────────────────────────────────────────────────────
print("=" * 80)
print("TABLE 2: Summary statistics by category (medians)")
print("=" * 80)

metrics_t2 = ["stars", "active_maintenance_months_12mo", "bus_factor_12mo",
              "dependent_repos", "top_contributor_share_12mo", "substantive_commits_6mo"]
rows2 = []
for cat in CAT_ORDER + ["ALL"]:
    sub = df if cat == "ALL" else df[df.category == cat]
    row = {"Category": cat, "n": len(sub)}
    for m in metrics_t2:
        row[m] = sub[m].median()
    rows2.append(row)

t2 = pd.DataFrame(rows2)
# Format nicely
t2["stars"] = t2["stars"].apply(lambda x: f"{x:,.0f}")
t2["dependent_repos"] = t2["dependent_repos"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A")
t2["top_contributor_share_12mo"] = t2["top_contributor_share_12mo"].apply(lambda x: f"{x:.2f}")
t2["substantive_commits_6mo"] = t2["substantive_commits_6mo"].apply(lambda x: f"{x:,.0f}")
print(t2.to_markdown(index=False))
print()

# ── Table 3 ─────────────────────────────────────────────────────────────
print("=" * 80)
print("TABLE 3: Per-project detail (sorted by category, then stars desc)")
print("=" * 80)

cols3 = ["name", "category", "stars", "active_maintenance_months_12mo",
         "bus_factor_12mo", "dependent_repos", "outcome_v2"]
t3 = df.sort_values(["category", "stars"], ascending=[True, False])[cols3].copy()
t3["dependent_repos"] = t3["dependent_repos"].apply(lambda x: f"{x:,.0f}" if pd.notna(x) else "N/A")
print(t3.to_markdown(index=False))
print()

# =====================================================================
# 3. STATISTICAL TESTS
# =====================================================================
print("=" * 80)
print("STATISTICAL TESTS")
print("=" * 80)

# ── Spearman correlations ───────────────────────────────────────────────
print("\n--- Spearman correlations ---")
pairs = [
    ("stars", "active_maintenance_months_12mo"),
    ("stars", "bus_factor_12mo"),
    ("stars", "log10(dependent_repos+1)"),
    ("bus_factor_12mo", "active_maintenance_months_12mo"),
    ("dependent_repos", "substantive_commits_6mo"),
    ("age_years", "active_maintenance_months_12mo"),
]
for a, b in pairs:
    if "log10" in a or "log10" in b:
        raw_col = "dependent_repos"
        x = df["stars"].dropna()
        y = np.log10(df["dependent_repos"].dropna() + 1)
        mask = df["stars"].notna() & df["dependent_repos"].notna()
        x, y = df.loc[mask, "stars"], np.log10(df.loc[mask, "dependent_repos"] + 1)
    else:
        mask = df[a].notna() & df[b].notna()
        x, y = df.loc[mask, a], df.loc[mask, b]
    rho, p = stats.spearmanr(x, y)
    sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
    print(f"  {a:45s} vs {b:35s}  rho={rho:+.3f}  p={p:.4f}  {sig}  (n={len(x)})")

# ── Kruskal-Wallis ──────────────────────────────────────────────────────
print("\n--- Kruskal-Wallis across categories ---")
for m in ["active_maintenance_months_12mo", "bus_factor_12mo", "dependent_repos"]:
    groups = [g[m].dropna().values for _, g in df.groupby("category") if len(g[m].dropna()) > 0]
    if len(groups) >= 2:
        H, p = stats.kruskal(*groups)
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {m:45s}  H={H:.2f}  p={p:.4f}  {sig}")

# ── Mann-Whitney: thriving vs non-thriving ──────────────────────────────
print("\n--- Mann-Whitney: thriving vs non-thriving ---")
thriving = df[df.outcome_v2 == "thriving"]
non_thriving = df[df.outcome_v2 != "thriving"]
for m in ["active_maintenance_months_12mo", "bus_factor_12mo", "dependent_repos",
           "stars", "substantive_commits_6mo", "top_contributor_share_12mo"]:
    a = thriving[m].dropna()
    b = non_thriving[m].dropna()
    if len(a) > 0 and len(b) > 0:
        U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        print(f"  {m:45s}  U={U:.0f}  p={p:.4f}  {sig}  "
              f"(med_thr={a.median():.1f}  med_other={b.median():.1f})")

# =====================================================================
# 4. FIGURES
# =====================================================================
print("\n" + "=" * 80)
print("GENERATING FIGURES")
print("=" * 80)

# ── fig_v2_1: Outcome distribution by category (grouped bar) ───────────
fig, ax = plt.subplots(figsize=(10, 5))
cross = pd.crosstab(df.category, df.outcome_v2)
cross = cross.reindex(index=CAT_ORDER, columns=OUTCOME_ORDER, fill_value=0)
x = np.arange(len(CAT_ORDER))
w = 0.15
for i, o in enumerate(OUTCOME_ORDER):
    ax.bar(x + i * w, cross[o], w, label=o, color=OUT_COLORS[o], edgecolor="white")
ax.set_xticks(x + w * 2)
ax.set_xticklabels([c.capitalize() for c in CAT_ORDER])
ax.set_ylabel("Number of projects")
ax.set_title("Outcome distribution by category (v2)")
ax.legend(title="Outcome", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("figures/fig_v2_1_outcome_by_category.png", dpi=200, bbox_inches="tight")
plt.close()
print("  Saved figures/fig_v2_1_outcome_by_category.png")

# ── fig_v2_2: 3-metric scatter ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(10, 7))
plot_df = df.dropna(subset=["bus_factor_12mo", "dependent_repos"]).copy()
plot_df["dep_log"] = plot_df["dependent_repos"].clip(lower=1)
for cat in CAT_ORDER:
    sub = plot_df[plot_df.category == cat]
    ax.scatter(
        sub.bus_factor_12mo, sub.dep_log,
        s=sub.active_maintenance_months_12mo * 20,
        c=CAT_COLORS[cat], label=cat, alpha=0.7, edgecolors="white", linewidth=0.5,
    )
ax.set_yscale("log")
ax.set_xlabel("Bus factor (12 mo)")
ax.set_ylabel("Dependent repos (log scale)")
ax.set_title("Bus factor vs Dependents vs Maintenance activity")
ax.legend(title="Category")
# size legend
for s_val in [3, 6, 12]:
    ax.scatter([], [], s=s_val * 20, c="grey", alpha=0.5, label=f"M={s_val}")
ax.legend(title="Category / M", bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig("figures/fig_v2_2_3metric_scatter.png", dpi=200, bbox_inches="tight")
plt.close()
print("  Saved figures/fig_v2_2_3metric_scatter.png")

# ── fig_v2_3: Bus factor by category (box + strip) ─────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
order = CAT_ORDER
palette = [CAT_COLORS[c] for c in order]
sns.boxplot(data=df, x="category", y="bus_factor_12mo", order=order,
            palette=palette, ax=ax, showfliers=False, boxprops=dict(alpha=0.4))
sns.stripplot(data=df, x="category", y="bus_factor_12mo", order=order,
              palette=palette, ax=ax, jitter=0.25, alpha=0.7, size=6)
ax.set_xlabel("Category")
ax.set_ylabel("Bus factor (12 mo)")
ax.set_title("Bus factor distribution by category")
plt.tight_layout()
plt.savefig("figures/fig_v2_3_bus_factor_by_category.png", dpi=200, bbox_inches="tight")
plt.close()
print("  Saved figures/fig_v2_3_bus_factor_by_category.png")

# ── fig_v2_4: Dependent repos by category (box + strip, log) ───────────
fig, ax = plt.subplots(figsize=(8, 5))
plot_df2 = df.dropna(subset=["dependent_repos"]).copy()
plot_df2["dependent_repos_log"] = plot_df2["dependent_repos"].clip(lower=1)
sns.boxplot(data=plot_df2, x="category", y="dependent_repos_log", order=order,
            palette=palette, ax=ax, showfliers=False, boxprops=dict(alpha=0.4))
sns.stripplot(data=plot_df2, x="category", y="dependent_repos_log", order=order,
              palette=palette, ax=ax, jitter=0.25, alpha=0.7, size=6)
ax.set_yscale("log")
ax.set_xlabel("Category")
ax.set_ylabel("Dependent repos (log scale)")
ax.set_title("Downstream dependents by category")
plt.tight_layout()
plt.savefig("figures/fig_v2_4_dependents_by_category.png", dpi=200, bbox_inches="tight")
plt.close()
print("  Saved figures/fig_v2_4_dependents_by_category.png")

# =====================================================================
# 5. V1 vs V2 COMPARISON
# =====================================================================
print("\n" + "=" * 80)
print("V1 vs V2 COMPARISON")
print("=" * 80)

v1 = pd.read_csv("data/metrics.csv")[["name", "computed_outcome"]].rename(
    columns={"computed_outcome": "outcome_v1"})
comp = df[["name", "category", "outcome_v2"]].merge(v1, on="name", how="left")
changed = comp[comp.outcome_v1 != comp.outcome_v2].sort_values("category")
print(f"\nProjects with changed classification: {len(changed)} / {len(comp)}\n")
print(changed.to_markdown(index=False))
print()

# Also show summary
print("--- Change summary ---")
unchanged = comp[comp.outcome_v1 == comp.outcome_v2]
print(f"Unchanged: {len(unchanged)}")
print(f"Changed:   {len(changed)}")
print()
if len(changed) > 0:
    change_types = changed.apply(lambda r: f"{r.outcome_v1} -> {r.outcome_v2}", axis=1).value_counts()
    for ct, n in change_types.items():
        print(f"  {ct}: {n}")

print("\nDone.")
