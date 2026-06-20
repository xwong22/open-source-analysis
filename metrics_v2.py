#!/usr/bin/env python3
"""
Compute sustainability metrics v2 for open-source AI infrastructure repos.

Three metrics:
  1. Active maintenance months (12mo): months with human activity
  2. Bus factor (12mo): min contributors covering 50% of substantive commits
  3. Downstream dependents: repos that depend on this project (scraped from GitHub)
"""

import csv
import json
import os
import re
import time
import urllib.request
import urllib.error
from datetime import datetime, timezone, timedelta
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "cache"
REPOS_CSV = BASE_DIR / "repos.csv"
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_CSV = OUTPUT_DIR / "metrics_v2.csv"

NOW = datetime.now(timezone.utc)
TWELVE_MONTHS_AGO = NOW - timedelta(days=365)
TWENTY_FOUR_MONTHS_AGO = NOW - timedelta(days=730)

BOT_PATTERN = re.compile(
    r"\[bot\]|dependabot|renovate|github-actions|pre-commit-ci",
    re.IGNORECASE,
)
DOC_PATTERN = re.compile(
    r"^(docs?:|chore\(docs\)|update\s+readme|fix\s+typo|typo\s+fix)", re.I
)

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def is_bot(login, name):
    for val in (login, name):
        if val and BOT_PATTERN.search(val):
            return True
    return False


def is_doc_only(message):
    return bool(message and DOC_PATTERN.match(message.strip()))


def is_substantive(c):
    if is_bot(c.get("author_login"), c.get("author_name")):
        return False
    if is_doc_only(c.get("message_first_line")):
        return False
    return True


def parse_dt(s):
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        return datetime.fromisoformat(s)
    except ValueError:
        return None


def load_json(path):
    if not path.exists():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# ---------------------------------------------------------------------------
# Metric 1: Active maintenance months (12mo)
# ---------------------------------------------------------------------------
def compute_active_maintenance_months(commits, issues):
    """Count distinct calendar months (out of last 12) with human activity."""
    active_months = set()

    # From human commits
    for c in commits or []:
        dt = parse_dt(c.get("date"))
        if dt and dt >= TWELVE_MONTHS_AGO and not is_bot(c.get("author_login"), c.get("author_name")):
            active_months.add((dt.year, dt.month))

    # From closed/merged PRs
    for iss in issues or []:
        if iss.get("is_pr") and iss.get("state") == "closed":
            dt = parse_dt(iss.get("closed_at"))
            if dt and dt >= TWELVE_MONTHS_AGO:
                active_months.add((dt.year, dt.month))

    # From closed issues (not PR)
    for iss in issues or []:
        if not iss.get("is_pr") and iss.get("state") == "closed":
            dt = parse_dt(iss.get("closed_at"))
            if dt and dt >= TWELVE_MONTHS_AGO:
                active_months.add((dt.year, dt.month))

    return len(active_months)


# ---------------------------------------------------------------------------
# Metric 2: Bus factor (12mo)
# ---------------------------------------------------------------------------
def compute_bus_factor(commits, days=365):
    """Min contributors covering 50% of substantive commits in window."""
    cutoff = NOW - timedelta(days=days)
    counts = {}
    for c in commits or []:
        d = parse_dt(c.get("date"))
        if not d or d < cutoff:
            continue
        if not is_substantive(c):
            continue
        login = c.get("author_login") or c.get("author_email") or "unknown"
        counts[login] = counts.get(login, 0) + 1

    if not counts:
        return None, 0, None

    total = sum(counts.values())
    sorted_counts = sorted(counts.values(), reverse=True)
    top_share = sorted_counts[0] / total if total > 0 else None

    cum = 0
    for i, n in enumerate(sorted_counts, 1):
        cum += n
        if cum >= 0.5 * total:
            return i, len(counts), top_share

    return len(sorted_counts), len(counts), top_share


# ---------------------------------------------------------------------------
# Metric 3: Downstream dependents (GitHub scraping)
# ---------------------------------------------------------------------------
def scrape_github_dependents(owner, name):
    """Scrape the GitHub dependents page for repo and package counts."""
    url = f"https://github.com/{owner}/{name}/network/dependents"
    headers = {"User-Agent": "metrics-v2-script/1.0"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"token {GITHUB_TOKEN}"

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=30) as resp:
            html = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, urllib.error.HTTPError, OSError) as e:
        print(f"    WARN: failed to fetch dependents for {owner}/{name}: {e}")
        return None, None

    # Parse: pattern is like "8,138 Repositories" and "689 Packages"
    matches = re.findall(r'([\d,]+)\s+(Repositor|Package)', html)
    dep_repos = None
    dep_packages = None
    for count_str, kind in matches:
        count = int(count_str.replace(",", ""))
        if kind.startswith("Repositor"):
            dep_repos = count
        elif kind.startswith("Package"):
            dep_packages = count

    return dep_repos, dep_packages


# ---------------------------------------------------------------------------
# Additional metrics (carried from v1 for context)
# ---------------------------------------------------------------------------
def compute_substantive_commits(commits, days=183):
    cutoff = NOW - timedelta(days=days)
    n = 0
    for c in commits or []:
        d = parse_dt(c.get("date"))
        if d and d >= cutoff and is_substantive(c):
            n += 1
    return n


def compute_issues_opened(issues, days=183):
    cutoff = NOW - timedelta(days=days)
    n = 0
    for it in issues or []:
        if it.get("is_pr"):
            continue
        opened = parse_dt(it.get("created_at"))
        if opened and opened >= cutoff:
            n += 1
    return n


# ---------------------------------------------------------------------------
# Per-repo computation
# ---------------------------------------------------------------------------
def compute_for_repo(owner, name, category, subcategory):
    cache_dir = CACHE_DIR / f"{owner}__{name}"
    row = {
        "owner": owner,
        "name": name,
        "category": category,
        "subcategory": subcategory,
        "stars": None,
        "forks": None,
        "created_at": None,
        "language": None,
        "archived": None,
        "age_years": None,
        # Metric 1
        "active_maintenance_months_12mo": None,
        # Metric 2
        "bus_factor_12mo": None,
        "bus_factor_24mo": None,
        "top_contributor_share_12mo": None,
        "total_contributors_12mo": None,
        # Metric 3
        "dependent_repos": None,
        "dependent_packages": None,
        # Context metrics (from v1, for comparison)
        "substantive_commits_6mo": None,
        "issues_opened_6mo": None,
    }

    if not cache_dir.exists():
        print(f"  SKIP {owner}/{name}: no cache dir")
        return row

    # Metadata
    meta = load_json(cache_dir / "metadata.json") or {}
    row["stars"] = meta.get("stargazers_count")
    row["forks"] = meta.get("forks_count")
    row["created_at"] = meta.get("created_at")
    row["language"] = meta.get("language")
    row["archived"] = meta.get("archived")
    created_dt = parse_dt(meta.get("created_at"))
    if created_dt:
        row["age_years"] = round((NOW - created_dt).days / 365.25, 2)

    # Load raw data
    commits = load_json(cache_dir / "commits.json") or []
    issues = load_json(cache_dir / "issues.json") or []

    # Metric 1: Active maintenance months
    row["active_maintenance_months_12mo"] = compute_active_maintenance_months(commits, issues)

    # Metric 2: Bus factor
    bf_12, n_contrib_12, top_share_12 = compute_bus_factor(commits, days=365)
    bf_24, _, _ = compute_bus_factor(commits, days=730)
    row["bus_factor_12mo"] = bf_12
    row["bus_factor_24mo"] = bf_24
    row["total_contributors_12mo"] = n_contrib_12
    row["top_contributor_share_12mo"] = round(top_share_12, 4) if top_share_12 is not None else None

    # Context metrics
    row["substantive_commits_6mo"] = compute_substantive_commits(commits, 183)
    row["issues_opened_6mo"] = compute_issues_opened(issues, 183)

    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    repos = []
    with open(REPOS_CSV) as f:
        for r in csv.DictReader(f):
            repos.append(r)

    print(f"Processing {len(repos)} repos...\n")

    # Step 1: Compute metrics from cached data
    rows = []
    for r in repos:
        owner, name = r["owner"], r["name"]
        print(f"  {owner}/{name}")
        row = compute_for_repo(owner, name, r["category"], r["subcategory"])
        rows.append(row)

    # Step 2: Scrape GitHub dependents (rate-limited)
    print(f"\nScraping GitHub dependents for {len(rows)} repos...")
    for row in rows:
        owner, name = row["owner"], row["name"]
        if row["stars"] is None:
            print(f"  SKIP {owner}/{name}: no metadata")
            continue
        print(f"  {owner}/{name}")
        dep_repos, dep_packages = scrape_github_dependents(owner, name)
        row["dependent_repos"] = dep_repos
        row["dependent_packages"] = dep_packages
        time.sleep(1.0)  # be polite to GitHub

    # Sort by category, then stars descending
    rows.sort(key=lambda r: (r["category"], -(r["stars"] or -1)))

    # Write output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "owner", "name", "category", "subcategory",
        "stars", "forks", "created_at", "language", "archived", "age_years",
        "active_maintenance_months_12mo",
        "bus_factor_12mo", "bus_factor_24mo",
        "top_contributor_share_12mo", "total_contributors_12mo",
        "dependent_repos", "dependent_packages",
        "substantive_commits_6mo", "issues_opened_6mo",
    ]
    with open(OUTPUT_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote {len(rows)} rows to {OUTPUT_CSV}")

    # Quick summary
    valid = [r for r in rows if r["active_maintenance_months_12mo"] is not None]
    print(f"\nSummary ({len(valid)} repos with data):")
    for cat in ["inference", "training", "agents"]:
        cat_rows = [r for r in valid if r["category"] == cat]
        if not cat_rows:
            continue
        maint = [r["active_maintenance_months_12mo"] for r in cat_rows]
        bf = [r["bus_factor_12mo"] for r in cat_rows if r["bus_factor_12mo"] is not None]
        deps = [r["dependent_repos"] for r in cat_rows if r["dependent_repos"] is not None]
        print(f"  {cat} ({len(cat_rows)} repos):")
        print(f"    maintenance months: median={sorted(maint)[len(maint)//2]}, range=[{min(maint)}, {max(maint)}]")
        if bf:
            print(f"    bus factor (12mo): median={sorted(bf)[len(bf)//2]}, range=[{min(bf)}, {max(bf)}]")
        if deps:
            print(f"    dependent repos: median={sorted(deps)[len(deps)//2]}, range=[{min(deps)}, {max(deps)}]")


if __name__ == "__main__":
    main()
