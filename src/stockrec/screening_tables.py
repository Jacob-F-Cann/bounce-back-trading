"""Saves each day's ranked stocks, and what the viewer filtered and picked."""

import json
from pathlib import Path

import pandas as pd

from stockrec import database
from stockrec.config import Config

RANKING_COLUMNS = [
    "rank",
    "passed",
    "signal",
    "interest",
    "similar_to",
    "final_score",
    "in_watchlist",
    "prob_beat",
    "risk_prob",
    "risk_flag",
    "jump_prob",
    "jump_flag",
    "reasons",
]


def save_screen(
    path: str | Path,
    analysis,
    ranking: pd.DataFrame,
    prices: pd.DataFrame,
    watchlist: list[str],
    ai_group: list[str],
    frothy_above: float,
    cfg: Config,
    model_run_id: int | None = None,
) -> int:
    """Save one day's ranked stocks and return the run id. An identical run is not repeated.

    `analysis` is a recommend.Analysis and `ranking` the table that recommend.recommend made
    from it. `model_run_id` is what modelling_tables.save_run returned for it.
    """
    stocks = _stock_rows(analysis, ranking, prices, ai_group, frothy_above)
    settings = database.settings_text(cfg)
    # Rounded, because prices downloaded again can differ in the last digits.
    content = stocks.to_csv(float_format="%.6g")
    mark = database.fingerprint(str(analysis.asof), json.dumps(watchlist), settings, content)
    with database.connect(path) as conn:
        known = conn.execute("SELECT run_id FROM screen_runs WHERE fingerprint = ?", (mark,))
        if row := known.fetchone():
            return row[0]
        run = {
            "saved_at": database.now(),
            "asof": f"{analysis.asof:%Y-%m-%d}",
            "benchmark": cfg.benchmark,
            "watchlist": json.dumps(watchlist),
            "ranked_by": "screen" if analysis.prob is None else "model",
            "risk_flags_from": _flags_from(analysis.risk),
            "jump_flags_from": None if analysis.jump is None else _flags_from(analysis.jump),
            "settings": settings,
            "model_run_id": model_run_id,
            "fingerprint": mark,
        }
        run_id = database.insert_one(conn, "screen_runs", run)
        rows = stocks.rename_axis("ticker").reset_index()
        rows.insert(0, "run_id", run_id)
        database.insert(conn, "screened_stocks", rows)
        first = conn.execute("SELECT MIN(asof) FROM screen_runs").fetchone()[0]
        recent = prices[prices.index.get_level_values("date") >= first].reset_index()
        database.insert(conn, "prices", recent, replace=True)
    return run_id


def _flags_from(report) -> str:
    return "model" if report.reliable else "simple rule"


def _stock_rows(analysis, ranking, prices, ai_group, frothy_above: float) -> pd.DataFrame:
    """One row per ticker with the columns of `screened_stocks`, in ticker order."""
    out = ranking.reindex(columns=RANKING_COLUMNS)  # no jump columns without earnings dates
    checks = analysis.screen.drop(columns="passed")
    out = out.join(checks).join(analysis.features).sort_index()
    out["close"] = prices["close"].groupby(level="ticker").last()
    out["ai_group"] = out.index.isin(ai_group)
    out["frothy"] = out["dist_sma_200"] >= frothy_above
    return out


def save_filter(path: str | Path, run_id: int, settings: dict, tickers: list[str]) -> None:
    """Save the Screener filters in use and the names that passed them."""
    with database.connect(path) as conn:
        row = {
            "run_id": run_id,
            "saved_at": database.now(),
            "settings": json.dumps(settings),
            "n_matching": len(tickers),
        }
        filter_id = database.insert_one(conn, "filters", row)
        matches = pd.DataFrame({"filter_id": filter_id, "ticker": tickers})
        database.insert(conn, "filter_matches", matches)


def save_comparison(
    path: str | Path, run_id: int, close: pd.DataFrame, falls: pd.DataFrame, corr: pd.DataFrame
) -> None:
    """Save a comparison. `close` and `falls` are dates x tickers; `corr` is ticker x ticker."""
    with database.connect(path) as conn:
        row = {
            "run_id": run_id,
            "saved_at": database.now(),
            "first_date": f"{close.index[0]:%Y-%m-%d}",
            "last_date": f"{close.index[-1]:%Y-%m-%d}",
        }
        comparison_id = database.insert_one(conn, "comparisons", row)
        stocks = pd.DataFrame(
            {"total_return": close.iloc[-1] / close.iloc[0] - 1, "worst_fall": falls.min()}
        )
        stocks = stocks.rename_axis("ticker").reset_index()
        stocks.insert(0, "comparison_id", comparison_id)
        database.insert(conn, "compared_stocks", stocks)
        names = sorted(corr.index)
        pairs = [
            (comparison_id, first, second, corr.loc[first, second])
            for i, first in enumerate(names)
            for second in names[i + 1 :]
        ]
        columns = ["comparison_id", "ticker_a", "ticker_b", "correlation"]
        database.insert(conn, "compared_pairs", pd.DataFrame(pairs, columns=columns))


def save_selection(path: str | Path, run_id: int, tickers: list[str], how: str) -> None:
    """Save the names the viewer opened or picked."""
    rows = pd.DataFrame(
        {"run_id": run_id, "saved_at": database.now(), "ticker": tickers, "how": how}
    )
    with database.connect(path) as conn:
        database.insert(conn, "selections", rows)
