"""Saves what the models learned from, how they tested and what they say.

Every run keeps its test results, daily scores and SHAP values. The large tables
(DETAIL_TABLES) describe only the newest run, because they barely change from day to day.
"""

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from stockrec import database
from stockrec.config import JUMP_FEATURES, Config
from stockrec.explain import explain
from stockrec.features import compute_features, get_calendar, make_jump_labels, make_labels
from stockrec.jump import jump_features
from stockrec.model import final_train_dates

# recommend.Analysis key -> (name in the database, outcome column).
MODELS = {"report": ("return", "beat"), "risk": ("risk", "high_vol"), "jump": ("jump", "jump")}
DETAIL_TABLES = ["model_inputs", "training_dates", "predictions", "results_by_date"]
LIBRARIES = ["pandas", "numpy", "scikit-learn", "shap"]


def save_run(
    path: str | Path,
    analysis,
    prices: pd.DataFrame,
    earnings: pd.DataFrame | None,
    cfg: Config,
) -> int:
    """Save a recommend.Analysis with its data and return the run's id.

    The same data, settings and code are saved once.
    """
    filed = pd.DataFrame(columns=["ticker", "date"]) if earnings is None else earnings
    settings, code = database.settings_text(cfg), database.code_version()
    mark = database.fingerprint(
        database.frame_hash(prices), database.frame_hash(filed), settings, code
    )
    with database.connect(path) as conn:
        found = conn.execute(
            "SELECT model_run_id, has_details FROM model_runs WHERE fingerprint = ?", (mark,)
        ).fetchone()
        if found and found[1]:
            return found[0]
        if found:
            model_run_id = found[0]
        else:
            dates = prices.index.get_level_values("date")
            run = {
                "saved_at": database.now(),
                "asof": f"{analysis.asof:%Y-%m-%d}",
                "first_price_date": f"{dates.min():%Y-%m-%d}",
                "n_stocks": len(analysis.features),
                "n_prices": len(prices),
                "n_filings": len(filed),
                "settings": settings,
                "libraries": json.dumps({name: version(name) for name in LIBRARIES}),
                "code_version": code,
                "has_details": 0,
                "fingerprint": mark,
            }
            model_run_id = database.insert_one(conn, "model_runs", run)
            _save_results(conn, model_run_id, analysis)
            _save_today(conn, model_run_id, analysis)
        _replace_details(conn, analysis, prices, filed, cfg)
        conn.execute("UPDATE model_runs SET has_details = (model_run_id = ?)", (model_run_id,))
    return model_run_id


def _reports(analysis) -> list[tuple[str, str, str, object]]:
    """(name, outcome column, era, report) of every finished test."""
    found = []
    for key, (name, outcome) in MODELS.items():
        eras = {"history": getattr(analysis, key), "ai": analysis.ai_era.get(key)}
        found += [(name, outcome, era, report) for era, report in eras.items() if report]
    return found


def _models_in_use(analysis) -> set[str]:
    use = {
        "return": analysis.prob is not None,
        "risk": analysis.risk.reliable,
        "jump": analysis.jump is not None and analysis.jump.reliable,
    }
    return {name for name, used in use.items() if used}


def _save_results(conn, model_run_id: int, analysis) -> None:
    """The verdict, checks and metrics of every test."""
    in_use = _models_in_use(analysis)
    for name, outcome, era, report in _reports(analysis):
        key = {"model_run_id": model_run_id, "model": name, "era": era}
        dates = report.by_date.index
        test = {
            "n_dates": report.n_test_dates,
            "first_date": f"{dates.min():%Y-%m-%d}" if len(dates) else None,
            "last_date": f"{dates.max():%Y-%m-%d}" if len(dates) else None,
            "n_rows": len(report.scored),
            "base_rate": float(report.scored[outcome].mean()) if len(report.scored) else None,
            "met_every_check": int(all(report.checks.values())),
            "used_in_app": int(era == "history" and name in in_use),
        }
        database.insert_one(conn, "model_tests", key | test)
        checks = pd.DataFrame(
            {"check_name": list(report.checks), "passed": list(report.checks.values())}
        )
        database.insert(conn, "test_checks", checks.assign(**key))
        metrics = report.summary.rename_axis("scorer").reset_index()
        metrics = metrics.melt("scorer", var_name="metric", value_name="value")
        database.insert(conn, "test_metrics", metrics.assign(**key))


def _save_today(conn, model_run_id: int, analysis) -> None:
    """Each model's score for every stock today, and the SHAP values that add up to it."""
    for key, item in analysis.explainable.items():
        explanation = explain(item)
        name = MODELS[key][0]
        effects, ranks = explanation.today
        log_odds = explanation.baseline + effects.sum(axis=1)
        scores = (1 / (1 + np.exp(-log_odds))).rename("probability")
        scores = scores.rename_axis("ticker").reset_index()
        database.insert(conn, "today_scores", scores.assign(model_run_id=model_run_id, model=name))
        long = pd.DataFrame({"input_rank": ranks.stack(), "effect": effects.stack()})
        long = long.rename_axis(["ticker", "input"]).reset_index()
        database.insert(conn, "shap_values", long.assign(model_run_id=model_run_id, model=name))


def _replace_details(conn, analysis, prices, filed, cfg: Config) -> None:
    """Fill DETAIL_TABLES for this run in place of the run before it."""
    for table in DETAIL_TABLES:
        conn.execute(f"DELETE FROM {table}")
    calendar = get_calendar(prices, cfg.benchmark)
    horizons = {"return": cfg.horizon, "risk": cfg.horizon, "jump": cfg.jump_horizon}
    if analysis.jump is None:
        del horizons["jump"]
    used = pd.DatetimeIndex([])
    for name, horizon in horizons.items():
        dates = final_train_dates(calendar, horizon, cfg)
        database.insert(conn, "training_dates", pd.DataFrame({"model": name, "date": dates}))
        used = used.union(dates)

    for name, outcome, era, report in _reports(analysis):
        scored = report.scored[["model", outcome]].reset_index()
        scored = scored.rename(columns={"model": "probability", outcome: "happened"})
        scored = scored.astype({"happened": "int64"})
        database.insert(conn, "predictions", scored.assign(model=name, era=era))
        daily = report.by_date.rename_axis("date").reset_index()
        daily = daily.melt("date", var_name="measure", value_name="value")
        database.insert(conn, "results_by_date", daily.assign(model=name, era=era))
        used = used.union(pd.DatetimeIndex(scored["date"].unique()))
    database.insert(conn, "model_inputs", _input_rows(prices, filed, used, cfg))


def _input_rows(prices, filed, dates: pd.DatetimeIndex, cfg: Config) -> pd.DataFrame:
    """Raw inputs and outcomes on `dates`, for stocks with at least some history."""
    if len(filed):
        inputs = jump_features(prices, filed, cfg).drop(columns=["hand2", "hand3", "hand_max"])
    else:
        inputs = compute_features(prices, cfg.benchmark)
        inputs = inputs.reindex(columns=list(dict.fromkeys([*inputs.columns, *JUMP_FEATURES])))
    outcomes = make_labels(prices, cfg.benchmark, cfg.horizon).drop(columns="label_end")
    jumps = make_jump_labels(prices, cfg.benchmark, cfg.jump_horizon, cfg.jump_size)
    keep = inputs.index.get_level_values("date").isin(dates) & inputs["vol_21"].notna()
    return inputs[keep].join(outcomes).join(jumps).reset_index()
