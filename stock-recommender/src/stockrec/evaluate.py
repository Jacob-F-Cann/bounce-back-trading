"""Out-of-sample metrics, the has_edge gate and the report text.

The risk and jump gates reuse the public metric and report helpers defined here.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from stockrec.config import Config

# scorer name -> column that holds its score
SCORERS = {"model": "prob", "momentum": "mom_12_1", "screen": "screen_score"}
METRICS = ["mean_ic", "ic_tstat", "auc", "top_excess", "top_excess_net"]


@dataclass(frozen=True)
class EvalReport:
    model_name: str
    n_test_dates: int
    summary: pd.DataFrame
    by_date: pd.DataFrame
    brier: float
    brier_base: float
    checks: dict[str, bool]
    scored: pd.DataFrame  # the evaluated rows: one column per scorer, and beat

    @property
    def has_edge(self) -> bool:
        return all(self.checks.values())


def _ic(score: pd.Series, excess: pd.Series) -> float:
    """Spearman correlation; 0 when undefined."""
    if score.nunique() < 2 or excess.nunique() < 2:
        return 0.0
    return float(score.rank().corr(excess.rank()))


def in_ai_era(table: pd.DataFrame, cfg: Config) -> np.ndarray:
    """True for the rows of a (date, ticker) table that only serve as a caution."""
    dates = table.index.get_level_values("date")
    if cfg.ai_era_from is None:
        return np.zeros(len(dates), dtype=bool)
    return np.asarray(dates >= cfg.ai_era_from)


def tstat(values: pd.Series) -> float:
    """t-statistic of the mean; NaN with fewer than two values or no spread."""
    std = values.std(ddof=1)
    if len(values) < 2 or not std > 1e-12:  # rounding noise counts as zero
        return np.nan
    return float(values.mean() / (std / np.sqrt(len(values))))


def flag_top(scores: pd.Series, cfg: Config) -> pd.Series:
    """True for the top `top_frac` of each date. A date with one distinct score flags nobody."""
    days = scores.groupby(level="date")
    return (days.rank(pct=True) > 1 - cfg.top_frac) & (days.transform("nunique") > 1)


def auc_by_date(data: pd.DataFrame, target: str, scorers: list[str]) -> pd.DataFrame:
    """`n_names` and `auc_<scorer>` for each date that has both classes of `target`.

    AUC comes from the rank sum of the hits (Mann-Whitney), which is much faster over hundreds
    of dates than one roc_auc_score call per date and gives the same number.
    """
    dates = data.index.get_level_values("date")
    hit = data[target].eq(1)
    hits = hit.groupby(dates).sum()
    names = hit.groupby(dates).size()
    misses = names - hits
    out = pd.DataFrame({"n_names": names.astype("int64")})
    for name in scorers:
        ranks = data[name].groupby(dates).rank()
        rank_sum = ranks.where(hit, 0.0).groupby(dates).sum()
        out[f"auc_{name}"] = (rank_sum - hits * (hits + 1) / 2) / (hits * misses).where(misses > 0)
    out.index.name = "date"
    return out[(hits > 0) & (misses > 0)].astype({f"auc_{name}": "float64" for name in scorers})


def _comparable_rows(oos, labels, features, screen, cfg: Config) -> pd.DataFrame:
    """Screened rows where every scorer and the outcome exist, on dates with enough names."""
    data = oos[["prob"]].join(labels[["excess_ret", "beat"]])
    data = data.join(features[["mom_12_1"]]).join(screen[["screen_score", "passed"]])
    data = data[data["passed"].eq(True)].dropna(subset=["excess_ret", *SCORERS.values()])
    names = data.groupby(level="date")["prob"].transform("size")
    return data[names >= cfg.min_names]


def _daily_results(data: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Per date and scorer: rank correlation, and top-group excess return before and after cost."""
    rows = []
    held = {}  # scorer -> the tickers it picked on the previous date
    for date, day in data.groupby(level="date"):
        day = day.droplevel("date")
        row = {"date": date, "n_names": len(day)}
        n_top = max(1, int(cfg.top_frac * len(day)))
        for name, column in SCORERS.items():
            top = day[column].nlargest(n_top).index
            turnover = len(top.difference(held[name])) / n_top if name in held else 1.0
            held[name] = top
            gross = day.loc[top, "excess_ret"].mean() - day["excess_ret"].mean()
            row[f"ic_{name}"] = _ic(day[column], day["excess_ret"])
            row[f"top_{name}"] = gross
            row[f"net_{name}"] = gross - 2 * cfg.cost_bps / 1e4 * turnover
        rows.append(row)
    columns = ["date", "n_names"]
    columns += [f"{kind}_{name}" for kind in ("ic", "top", "net") for name in SCORERS]
    return pd.DataFrame(rows, columns=columns).set_index("date")


def _summarise(data: pd.DataFrame, daily: pd.DataFrame) -> pd.DataFrame:
    """One row of METRICS per scorer. AUC is pooled over per-date ranks."""
    ranks = data.groupby(level="date")[list(SCORERS.values())].rank(pct=True)
    both_classes = data["beat"].nunique() == 2
    summary = pd.DataFrame(index=list(SCORERS), columns=METRICS, dtype="float64")
    for name, column in SCORERS.items():
        ic = daily[f"ic_{name}"].astype("float64")
        summary.loc[name, "mean_ic"] = ic.mean()
        summary.loc[name, "ic_tstat"] = tstat(ic)
        if both_classes:
            summary.loc[name, "auc"] = roc_auc_score(data["beat"], ranks[column])
        summary.loc[name, "top_excess"] = daily[f"top_{name}"].astype("float64").mean()
        summary.loc[name, "top_excess_net"] = daily[f"net_{name}"].astype("float64").mean()
    return summary


def _edge_checks(n_dates: int, summary: pd.DataFrame, cfg: Config) -> dict[str, bool]:
    """The has_edge gate. Comparisons with NaN are False."""
    model = summary.loc["model"]
    return {
        "enough_dates": bool(n_dates >= cfg.min_test_dates),
        "ic_significant": bool(model["ic_tstat"] >= cfg.min_tstat),
        "beats_baselines": bool(
            model["mean_ic"] > summary.loc["momentum", "mean_ic"]
            and model["mean_ic"] > summary.loc["screen", "mean_ic"]
        ),
        "positive_net": bool(model["top_excess_net"] > 0),
    }


def evaluate(
    oos: pd.DataFrame,
    labels: pd.DataFrame,
    features: pd.DataFrame,
    screen: pd.DataFrame,
    cfg: Config,
    model_name: str = "logit",
) -> EvalReport:
    """Compare model, momentum and screen on identical screened, labelled rows."""
    data = _comparable_rows(oos, labels, features, screen, cfg)
    daily = _daily_results(data, cfg)
    summary = _summarise(data, daily)

    first_test_date = oos.index.get_level_values("date").min()
    base_rate = labels.loc[labels["label_end"] < first_test_date, "beat"].mean()
    brier = float(((data["prob"] - data["beat"]) ** 2).mean())
    brier_base = float(((base_rate - data["beat"]) ** 2).mean())

    checks = _edge_checks(len(daily), summary, cfg)
    by_date = daily[["ic_model", "ic_momentum", "ic_screen", "net_model", "n_names"]]
    names = {column: name for name, column in SCORERS.items()}
    scored = data[[*names, "beat"]].rename(columns=names)
    return EvalReport(model_name, len(daily), summary, by_date, brier, brier_base, checks, scored)


def report_header(source: str, verdict: str) -> list[str]:
    """The first lines of every report; synthetic runs are marked."""
    marker = ["SYNTHETIC DATA", ""] if source == "synthetic" else []
    return [*marker, f"VERDICT: {verdict}", ""]


def check_lines(checks: dict[str, bool], details: dict[str, str]) -> list[str]:
    """One markdown bullet per gate check, with the numbers behind it."""
    return [
        f"- {name}: {'pass' if passed else 'FAIL'} ({details[name]})"
        for name, passed in checks.items()
    ]


def _markdown_table(summary: pd.DataFrame) -> list[str]:
    header = "| scorer | " + " | ".join(METRICS) + " |"
    divider = "|---" * (len(METRICS) + 1) + "|"
    rows = [
        f"| {name} | " + " | ".join(f"{value:.4f}" for value in row) + " |"
        for name, row in summary.iterrows()
    ]
    return [header, divider, *rows]


def format_report(report: EvalReport, cfg: Config, source: str, n_trials: int | None = None) -> str:
    """The report as markdown."""
    verdict = "EDGE DETECTED (historical, out of sample)" if report.has_edge else "NO EDGE"
    model = report.summary.loc["model"]
    momentum_ic = report.summary.loc["momentum", "mean_ic"]
    screen_ic = report.summary.loc["screen", "mean_ic"]
    details = {
        "enough_dates": f"{report.n_test_dates} test dates, need {cfg.min_test_dates}",
        "ic_significant": f"t = {model['ic_tstat']:.2f}, need {cfg.min_tstat:.2f}",
        "beats_baselines": (
            f"model IC {model['mean_ic']:.4f} vs momentum {momentum_ic:.4f}"
            f" and screen {screen_ic:.4f}"
        ),
        "positive_net": f"model top excess net of costs {model['top_excess_net']:.4f}",
    }
    lines = report_header(source, verdict)
    lines += [f"Model: {report.model_name}", ""]
    lines += check_lines(report.checks, details)
    lines += ["", *_markdown_table(report.summary)]
    lines += ["", f"Brier score: {report.brier:.4f} (base rate: {report.brier_base:.4f})"]
    if n_trials is not None:
        lines.append(f"Trials run so far: {n_trials}")
    if report.has_edge and not cfg.trust_return_model:
        lines += [
            "",
            "Held back: the model is not used for ranking, because its pass may only reflect"
            " survivorship bias.",
        ]
    if not report.has_edge:
        lines += [
            "",
            "Rankings will use the screen only. The screen is itself not proven predictive.",
        ]
    lines += [
        "",
        "Caveats:",
        "- Survivorship bias: the universe is today's list of names.",
        f"- Multiple testing: t >= {cfg.min_tstat:g} holds for one predeclared test only.",
        "- Trading costs are simplified.",
        "- This is not financial advice.",
    ]
    return "\n".join(lines) + "\n"
