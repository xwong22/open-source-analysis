# Sustainability of Open-Source AI Infrastructure

Reproducibility package for the OSS class project: *Sustainability of Open-Source AI Infrastructure: A Quantitative Analysis of LLM Inference, Training, and Agent Frameworks*.

## Overview

This study assesses the sustainability of 50 open-source AI infrastructure repositories across three categories (inference, training, agents) using three metrics: active maintenance months, bus factor, and downstream dependents.

## Repository Structure

```
repos.csv                          # List of 50 repositories with categories
metrics_v2.py                      # Script to compute sustainability metrics
analyze_v2.py                      # Script to classify outcomes and run statistical analysis
data/
  metrics_v2.csv                   # Computed metrics (output of metrics_v2.py)
  metrics_v2_classified.csv        # Metrics with outcome classifications (output of analyze_v2.py)
```

## Requirements

- Python 3.10+
- Python packages: `pandas`, `matplotlib`, `seaborn`, `scipy`, `python-dotenv`

Install dependencies:
```bash
pip install pandas matplotlib seaborn scipy python-dotenv
```

## Reproducing Results

### Step 1: Compute metrics

```bash
python metrics_v2.py
```

This reads `repos.csv`, collects data from the GitHub REST API and dependency graph, and outputs `data/metrics_v2.csv`. Requires network access and a GitHub token set as `GITHUB_TOKEN` in a `.env` file.

### Step 2: Classify outcomes and generate figures

```bash
python analyze_v2.py
```

This reads `data/metrics_v2.csv`, applies the threshold-based classification, runs statistical tests (Spearman correlations, Kruskal-Wallis, Mann-Whitney), generates figures in `figures/`, and outputs `data/metrics_v2_classified.csv`.

## Data Collection

The raw data was collected via the GitHub REST API in May 2026. For each repository, we collected:

- Repository metadata (stars, forks, creation date, language, license)
- Commit history over the last 2 years
- Issues and pull requests over the last 2 years
- Contributor lists and release tags
- Downstream dependent counts from GitHub's dependency graph

Bot commits and documentation-only commits were filtered using regex heuristics.

## Metrics

| Metric | Definition |
|--------|-----------|
| Active maintenance months (M) | Months (out of 12) with at least one human commit, merged PR, or closed issue |
| Bus factor (B) | Minimum contributors covering 50% of substantive commits in 12 months |
| Downstream dependents (D) | GitHub repositories declaring a dependency on this project |

## License

This project is for academic purposes.
