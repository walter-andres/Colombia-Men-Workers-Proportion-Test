"""
One-sample proportion test
===========================

Research question
-----------------
    Is the proportion of *men* among employed workers in Colombia greater
    than 50%?

Design
------
    Each employed person is a binary outcome:
        Woman worker = 0
        Man   worker = 1
    so the male share of employment is a population proportion p, and the
    question is a one-sided, one-sample test about that proportion.

        H0: p = 0.50   (men are at most half of employed workers)
        Ha: p > 0.50   (men are the majority of employed workers)

    Test statistic (large-sample normal / score z-test):

                 p_hat - p0
        z = --------------------- ,     with p0 = 0.50
             sqrt( p0(1-p0) / n )

    We reject H0 at level alpha if the one-sided p-value = P(Z >= z) < alpha.
    An exact binomial test is reported as a cross-check.

Data
----
    DANE GEIH "Total nacional" employed population by sex ("Poblacion ocupada"),
    moving-quarter series. Original source is
    'colombia_labor_market_by_sex.numbers'; the men/women employed series were
    exported to 'colombia_employed_by_sex.csv' (values in *thousands* of
    persons) so this analysis is fully reproducible without the .numbers file.
"""

from __future__ import annotations

import os
# keep matplotlib's cache inside the project (default ~/.matplotlib may not be
# writable); must be set BEFORE matplotlib is imported.
os.environ.setdefault(
    "MPLCONFIGDIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mplcache"),
)

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.proportion import proportions_ztest, proportion_confint

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


HERE = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(HERE, "colombia_employed_by_sex.csv")

P0 = 0.50          # hypothesized proportion
ALPHA = 0.05       # significance level
ALT = "larger"     # one-sided alternative: Ha: p > p0


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def load_series(path: str) -> pd.DataFrame:
    """Return the employed-by-sex series with the male share per quarter.

    Values in the CSV are in *thousands* of persons; we convert to persons.
    A synthetic quarter-end date is attached for plotting: the DANE moving
    quarters run monthly and the final row is the Feb-Apr 2026 window, so the
    quarter-end month of the last row is Apr-2026.
    """
    df = pd.read_csv(path)
    df["men"] = df["employed_men_thousands"] * 1000.0
    df["women"] = df["employed_women_thousands"] * 1000.0
    df["total"] = df["men"] + df["women"]
    df["male_share"] = df["men"] / df["total"]

    # Quarter-end month of the last row is Apr-2026; step back one month per row.
    end = pd.Timestamp("2026-04-01")
    df["date"] = pd.date_range(end=end, periods=len(df), freq="MS")
    return df


# --------------------------------------------------------------------------- #
# The test
# --------------------------------------------------------------------------- #
@dataclass
class PropTestResult:
    label: str
    n: int
    x: int
    p_hat: float
    z: float
    p_value: float
    ci_low: float
    ci_high: float
    reject: bool


def one_sample_proportion_test(x: int, n: int, label: str,
                               p0: float = P0, alpha: float = ALPHA,
                               alternative: str = ALT) -> PropTestResult:
    """One-sample z-test for a proportion (score-based standard error under H0)."""
    p_hat = x / n

    # statsmodels z-test using the H0 standard error (prop_var=p0) -> the classic
    # textbook one-sample proportion z-test.
    z, p_value = proportions_ztest(count=x, nobs=n, value=p0,
                                   alternative=alternative, prop_var=p0)

    # Two-sided Wilson interval as a companion summary of the estimate.
    ci_low, ci_high = proportion_confint(x, n, alpha=2 * alpha, method="wilson")

    return PropTestResult(
        label=label, n=int(n), x=int(x), p_hat=p_hat,
        z=float(z), p_value=float(p_value),
        ci_low=float(ci_low), ci_high=float(ci_high),
        reject=bool(p_value < alpha),
    )


def print_result(r: PropTestResult, p0: float = P0, alpha: float = ALPHA):
    exact = stats.binomtest(r.x, r.n, p=p0, alternative="greater")
    print(f"\n=== One-sample proportion test - {r.label} ===")
    print(f"  H0: p = {p0:.2f}   vs   Ha: p > {p0:.2f}   (alpha = {alpha})")
    print(f"  Men (successes)   x = {r.x:,}")
    print(f"  Workers (trials)  n = {r.n:,}")
    print(f"  Sample proportion p_hat = {r.p_hat:.4f}  ({100*r.p_hat:.2f}%)")
    print(f"  z statistic             = {r.z:,.2f}")
    print(f"  one-sided p-value       = {r.p_value:.3e}")
    print(f"  {100*(1-2*alpha):.0f}% two-sided Wilson CI = "
          f"[{r.ci_low:.4f}, {r.ci_high:.4f}]")
    print(f"  exact binomial p-value  = {exact.pvalue:.3e}")
    verdict = "REJECT H0" if r.reject else "fail to reject H0"
    print(f"  Decision: {verdict} "
          f"-> the male share {'IS' if r.reject else 'is NOT'} "
          f"significantly greater than {100*p0:.0f}%.")


# --------------------------------------------------------------------------- #
# Plot
# --------------------------------------------------------------------------- #
def make_plot(df: pd.DataFrame, out_path: str):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(df["date"], 100 * df["male_share"], color="#1f6feb", lw=2,
            label="Male share of employment")
    ax.axhline(50, color="#2c3e50", ls="--", lw=1.5, label="H0: p = 50%")
    ax.fill_between(df["date"], 50, 100 * df["male_share"],
                    where=(df["male_share"] >= 0.5),
                    color="#1f6feb", alpha=0.12)

    ax.set_title("Colombia - Male share of employed population vs 50% threshold",
                 fontsize=13, weight="bold")
    ax.set_ylabel("% of employed workers who are men")
    ax.set_xlabel("Moving-quarter end date")
    ax.set_ylim(50, 70)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    print(f"\nPlot saved to: {out_path}")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    df = load_series(CSV_PATH)

    print("#" * 70)
    print("  IS THE PROPORTION OF MEN AMONG COLOMBIAN WORKERS > 50%?")
    print("  One-sample proportion z-test")
    print("#" * 70)
    print(f"\nPeriods: {len(df)} moving quarters "
          f"({df['date'].iloc[0]:%b-%Y} .. {df['date'].iloc[-1]:%b-%Y} quarter-ends)")

    # ---- Primary test: latest available quarter -----------------------------
    last = df.iloc[-1]
    latest = one_sample_proportion_test(
        x=int(round(last["men"])), n=int(round(last["total"])),
        label=f"latest quarter (ends {last['date']:%b-%Y})")
    print_result(latest)

    # ---- Robustness: pooled over the whole period ---------------------------
    pooled = one_sample_proportion_test(
        x=int(round(df["men"].sum())), n=int(round(df["total"].sum())),
        label="pooled over all quarters")
    print_result(pooled)

    # ---- How often is the quarterly male share above 50%? -------------------
    share = df["male_share"].to_numpy()
    n_above = int((share > 0.5).sum())
    print(f"\nQuarters with male share > 50%: {n_above} / {len(share)} "
          f"(min={100*share.min():.2f}%, mean={100*share.mean():.2f}%, "
          f"max={100*share.max():.2f}%)")

    # ---- Caveat -------------------------------------------------------------
    print(
        "\nNote: these are DANE population-level estimates (millions of persons),\n"
        "so n is huge and the z-test is extremely powerful - any true departure\n"
        "from 50% is flagged as significant. The substantive finding is that men\n"
        "are consistently the majority of employed workers in Colombia."
    )

    make_plot(df, os.path.join(HERE, "male_share.png"))


if __name__ == "__main__":
    main()
