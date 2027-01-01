"""Command line interface: see _parser for the commands."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from typing import NamedTuple

import pandas as pd

from stockrec import (
    candidate_test,
    data,
    earnings,
    evaluate,
    features,
    jump,
    market_states,
    model,
    model_search,
    news,
    night,
    night_runs,
    past_scores,
    quant_inputs,
    range_search,
    recommend,
    risk,
    screen,
    synthetic,
)
from stockrec.config import Config


class Inputs(NamedTuple):
    prices: pd.DataFrame
    watchlist: list[str]
    tickers: list[str]
    cfg: Config
    source: str


def _load(args) -> Inputs:
    """Prices, names and config for the run. Synthetic runs read no files."""
    if args.synthetic:
        cfg = synthetic.CONFIG
        prices = synthetic.make_prices(args.synthetic)
        stocks = sorted(set(prices.index.get_level_values("ticker")) - {cfg.benchmark})
        return Inputs(prices, stocks[:3], stocks, cfg, "synthetic")
    universe = data.read_tickers(args.universe)
    watchlist = data.read_tickers(args.watchlist)
    cfg = Config()
    # The watchlist never adds names, so that it cannot change what trains or tests a model.
    return Inputs(data.load_prices(universe, cfg), watchlist, universe, cfg, "yfinance")


def _log_trial(row: dict) -> int:
    """Add one real-data trial to artifacts/trials.csv and return the number of trials."""
    path = Path("artifacts/trials.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    log = pd.DataFrame([row])
    if path.exists():  # rewrite the whole file, because old rows may have fewer columns
        old = pd.read_csv(path, dtype=str)
        if "target" not in old:
            old["target"] = "return"
        log = pd.concat([old, log], ignore_index=True)
    log.to_csv(path, index=False)
    return len(log)


def _earnings(args, prices: pd.DataFrame) -> pd.DataFrame:
    """Filing dates for the jump warning; empty if there is no file."""
    return synthetic.make_earnings(prices) if args.synthetic else earnings.read_earnings()


def _chosen_rows(oos: pd.DataFrame, cfg: Config, args) -> pd.DataFrame:
    """The test rows for `--era`, without those before `--from`. Training is unchanged."""
    if args.era == "ai":
        oos = oos[evaluate.in_ai_era(oos, cfg)]
    elif args.target == "risk":
        oos = risk.gate_rows(oos, cfg)
    else:
        oos = oos[~evaluate.in_ai_era(oos, cfg)]
    return oos if args.start is None else oos[oos.index.get_level_values("date") >= args.start]


def _gate_result(report, rules: list[str]) -> dict:
    """The trial log columns of a risk or jump run: model AUC and its weakest gain."""
    gains = report.summary.loc[rules, "gain_tstat"]
    return {
        "auc": report.summary.loc["model", "auc"],
        "gain_tstat": gains.min(skipna=False),
        "reliable": report.reliable,
    }


def _test_returns(prices, cfg, args, filed):
    """Report and trial log columns for --target return."""
    feats = features.compute_features(prices, cfg.benchmark)
    labels = features.make_labels(prices, cfg.benchmark, cfg.horizon)
    calendar = features.get_calendar(prices, cfg.benchmark)
    oos = model.predict_oos(feats, labels, calendar, cfg, args.model)
    flags = screen.apply_screen(feats, cfg)
    oos = _chosen_rows(oos, cfg, args)
    report = evaluate.evaluate(oos, labels, feats, flags, cfg, args.model)
    result = dict(report.summary.loc["model", ["mean_ic", "ic_tstat"]])
    result["has_edge"] = report.has_edge
    return report, result


def _test_risk(prices, cfg, args, filed):
    """Report and trial log columns for --target risk."""
    feats = features.compute_features(prices, cfg.benchmark)
    labels = features.make_labels(prices, cfg.benchmark, cfg.horizon)
    calendar = features.get_calendar(prices, cfg.benchmark)
    oos = _chosen_rows(risk.predict_risk(feats, labels, calendar, cfg), cfg, args)
    report = risk.evaluate_risk(oos, labels, feats, cfg)
    return report, _gate_result(report, risk.RULES)


def _test_jumps(prices, cfg, args, filed):
    """Report and trial log columns for --target jump."""
    feats = jump.jump_features(prices, filed, cfg)
    labels = features.make_jump_labels(prices, cfg.benchmark, cfg.jump_horizon, cfg.jump_size)
    calendar = features.get_calendar(prices, cfg.benchmark)
    if args.era == "sealed":
        oos = jump.predict_sealed(feats, labels, calendar, cfg)
    else:
        oos = _chosen_rows(jump.predict_jump(feats, labels, calendar, cfg), cfg, args)
    report = jump.evaluate_jump(oos, labels, feats, cfg)
    return report, _gate_result(report, jump.RULES)


def _evaluate(args) -> None:
    only = "hgb" if args.target == "jump" else "logit"
    args.model = args.model or only
    if args.target != "return" and args.model != only:
        raise ValueError(f"--target {args.target} supports --model {only} only")
    if args.era == "sealed" and (args.target != "jump" or args.start or args.end):
        raise ValueError("--era sealed needs --target jump and takes no --from or --to")
    inputs = _load(args)
    prices, cfg = inputs.prices, inputs.cfg
    if args.era == "sealed":
        cfg = replace(cfg, min_test_dates=cfg.sealed_min_dates)
    filed = None
    if args.target == "jump":
        filed = _earnings(args, prices)  # before --to, so that fake dates match fake prices
        if filed.empty:
            raise ValueError("no earnings dates in earnings.csv: run stockrec update-earnings")
    if args.end is not None:  # cut first, so that no later price is used anywhere
        prices = prices[prices.index.get_level_values("date") <= args.end]
        if cfg.benchmark not in prices.index.get_level_values("ticker"):
            raise ValueError(f"no prices up to {args.end:%Y-%m-%d}")

    if args.target == "return":
        test, show, horizon = _test_returns, evaluate.format_report, cfg.horizon
    elif args.target == "risk":
        test, show, horizon = _test_risk, risk.format_risk, cfg.horizon
    else:
        test, show, horizon = _test_jumps, jump.format_jump, cfg.jump_horizon
    report, result = test(prices, cfg, args, filed)

    window = {"from": args.start, "to": args.end}
    window = {key: "" if date is None else str(date.date()) for key, date in window.items()}
    trials = None
    if inputs.source != "synthetic":  # log every real-data trial
        row = {"time": pd.Timestamp.now(tz="UTC"), "model": args.model, "horizon": horizon}
        trials = _log_trial(row | {"target": args.target, "era": args.era} | window | result)
    if args.era == "ai":
        print(f"AI-ERA CHECK: dates from {cfg.ai_era_from}. A caution only; it never counts.\n")
    print(show(report, cfg, inputs.source, trials), end="")
    if any(window.values()):
        print(f"\nWindow: from {window['from'] or 'start'} to {window['to'] or 'end'}")


def _headlines(args, inputs: Inputs) -> pd.DataFrame | None:
    """Headlines for `recommend`, or None. A real run also saves a snapshot."""
    if args.no_news:
        return None
    if inputs.source == "synthetic":
        last_date = inputs.prices.index.get_level_values("date").max()
        return synthetic.make_headlines(inputs.tickers, last_date)
    headlines = None
    try:
        headlines = news.fetch_headlines(inputs.tickers)
        news.save_snapshot(headlines)
    except Exception as exc:  # news is display-only and must not stop the run
        print(f"warning: news step failed: {exc}", file=sys.stderr)
    return headlines


def _print_verdicts(result: recommend.RunResult) -> None:
    if result.source == "synthetic":
        print("SYNTHETIC DATA")
    print(f"As of {result.asof:%Y-%m-%d}")
    edge = "EDGE DETECTED (historical, out of sample)" if result.report.has_edge else "NO EDGE"
    by_model = (result.recommendations["signal_source"] == "model").any()
    ranker = "model" if by_model else "screen only (unproven)"
    print(f"VERDICT: {edge}\nRanking uses the {ranker}.")
    if result.report.has_edge and not by_model:
        print("The return model is held back: its pass may only reflect survivorship bias.")
    rule = "the risk model" if result.risk.reliable else "the simple volatility rule"
    print(f"Risk flags come from {rule}. They do not affect ranking.")
    if result.jump is not None:
        if result.jump.reliable:
            rule = "the jump model"
        else:
            rule = "the simple rule (volatility and filing due)"
        print(f"Jump flags (5% day within a week) come from {rule}. They do not affect ranking.")


def _print_tables(table: pd.DataFrame, top: int) -> None:
    """The best passed names and the watchlist, each with its reasons."""
    columns = ["rank", "final_score", "prob_beat", "risk_flag"]
    if "jump_flag" in table:
        columns.append("jump_flag")
    columns += ["sentiment_label", "n_headlines"]
    best = table[table["passed"]].head(max(top, 0))
    for title, rows in ((f"Top {len(best)}", best), ("Watchlist", table[table["in_watchlist"]])):
        text = rows[columns].to_string(float_format="{:.2f}".format, na_rep="-")
        why = "".join(f"\n  {ticker}: {reason}" for ticker, reason in rows["reasons"].items())
        print(f"\n{title}:\n{text}{why}")


def _recommend(args) -> None:
    inputs = _load(args)
    headlines = _headlines(args, inputs)
    # Fake filing dates match only the fake "jump" prices.
    if args.synthetic in (None, "jump"):
        filed = _earnings(args, inputs.prices)
    else:
        filed = None
    result = recommend.run_pipeline(
        inputs.prices, inputs.watchlist, inputs.cfg, inputs.source, headlines, filed
    )
    _print_verdicts(result)
    _print_tables(result.recommendations, args.top)
    print("\nResearch output, not financial advice. This tool does not place trades.")


def _snapshot_news(args) -> None:
    """Collect headlines for every ticker. A scheduler can call it hourly with --if-due."""
    log = Path("data/collections.csv")
    now = pd.Timestamp.now(tz="UTC")
    if args.if_due and not news.collection_due(news.read_collections(log), now):
        return
    tickers = data.read_tickers(args.universe) + data.read_tickers(args.watchlist)
    headlines = news.fetch_headlines(list(dict.fromkeys(tickers)))
    if headlines.empty:
        raise ValueError("no headlines came back")
    new = news.save_snapshot(headlines)
    news.log_collection(log, len(headlines), new)
    print(f"{now:%Y-%m-%d %H:%M} UTC: fetched {len(headlines)} headlines, saved {new} new.")


def _update_earnings(args) -> None:
    table = earnings.update_earnings(data.read_tickers(args.universe))
    print(f"earnings.csv has {len(table)} filing dates, {table['ticker'].nunique()} tickers.")


def _save_scores(args) -> None:
    """Refit every past test and save its scores for the app."""
    cfg = Config()
    tickers = data.read_tickers(args.universe)
    filed = earnings.read_earnings()
    if filed.empty:
        raise ValueError("no earnings dates in earnings.csv: run stockrec update-earnings")
    tables = recommend.score_past(data.load_prices(tickers, cfg), cfg, filed)
    past_scores.save(Path(past_scores.FOLDER), tables, tickers)
    print(f"Saved {sum(map(len, tables.values())):,} past scores in {past_scores.FOLDER}/.")


def _experiment(args) -> None:
    """Score one night experiment under docs/NIGHT_RULES.md."""
    cfg = Config()
    prices = data.read_cached_prices(data.read_tickers(args.universe), cfg, args.cache)
    results, checks = night_runs.run(
        Path(args.file),
        args.period,
        args.version,
        prices,
        earnings.read_earnings(),
        cfg,
        repeat=args.repeat,
    )
    columns = ["version", "n_dates", "first", "last", *night.RESULT_COLUMNS]
    print(results[columns].to_string(index=False, float_format="{:.4f}".format))
    print(f"\nSaved in {night_runs.RESULTS}.")
    if checks is not None:
        print("".join(f"\n- {name}: {'pass' if ok else 'FAIL'}" for name, ok in checks.items()))
        verdict = "CANDIDATE for a daytime test, not proven" if all(checks.values()) else "NO GAIN"
        print(f"\nVERDICT: {verdict}")


def _search_data(args, cfg: Config) -> model_search.SearchData:
    prices = data.read_cached_prices(data.read_tickers(args.universe), cfg, args.cache)
    vix = data.read_cached_prices([quant_inputs.VIX], cfg, args.cache)["close"]
    vix = vix.xs(quant_inputs.VIX, level="ticker")
    question = model_search.QUESTIONS[args.question]
    return model_search.prepare(question, prices, earnings.read_earnings(), vix, cfg)


def _search(args) -> None:
    """Score the models of a search file on dates up to 2017, and print the leaderboard."""
    cfg = Config()
    candidates = model_search.load_candidates(Path(args.file))
    if args.only:
        candidates = [each for each in candidates if each.name in args.only]
    ready = _search_data(args, cfg)
    for row in model_search.run(candidates, ready, args.retrain, cfg, args.jobs):
        print(f"{row['name']}: {row['auc']:.4f}", flush=True)
    board = model_search.read_results(ready.question.results)
    print(board.head(args.top).to_string(float_format="{:.4f}".format))


def _search_blend(args) -> None:
    """Score the average rank of several models of the search, on dates up to 2017."""
    cfg = Config()
    ready = _search_data(args, cfg)
    row = model_search.blend(args.name, args.members, ready, args.retrain, cfg)
    print(pd.Series(row).to_string())


def _compare_ranges(args) -> None:
    """Score the models of price ranges on 2006 to 2017, and check the chosen one."""
    cfg = Config()
    own = data.read_tickers(args.universe)
    groups = range_search.read_companies()
    prices = data.read_cached_prices([*own, *groups.index, range_search.VIX], cfg, args.cache)
    results = range_search.compare(prices, earnings.read_earnings(), own, groups, cfg, args.jobs)
    results.to_csv(range_search.RESULTS, float_format="%.5g")
    print(results.to_string(float_format="{:.3f}".format))
    summaries = {horizon: results.loc[horizon, "own"] for horizon in range_search.HORIZONS}
    chosen = range_search.choose(summaries)
    print(f"\nChosen: {chosen}")
    for horizon, summary in summaries.items():
        for mark, passed in range_search.marks(summary, chosen).items():
            print(f"- {horizon} days, {mark}: {'pass' if passed else 'FAIL'}")


def _compare_markets(args) -> None:
    """Split the saved scores into calm and stormy markets, on dates up to 2017."""
    cfg = Config()
    tickers = data.read_tickers(args.universe)
    past = past_scores.load(Path(past_scores.FOLDER), tickers)
    if past is None:
        raise ValueError("no saved scores for this code and these stocks: run save-scores")
    prices = data.read_cached_prices(tickers, cfg, args.cache)
    tables = market_states.daily_measures(prices, earnings.read_earnings(), past.tables, cfg)
    means = market_states.averages(tables)
    means.to_csv(market_states.RESULTS, float_format="%.5g")
    print(means.to_string(float_format="{:.3f}".format))
    print(market_states.comparisons(tables).to_string(float_format="{:.4f}".format))


def _test_candidate(args) -> None:
    """Run the one test in docs/MARKET_VOLATILITY_TEST.md."""
    cfg = Config()
    candidate_test.check_allowed()
    if not args.run_once:
        print(
            "Ready. Nothing was scored. Add --run-once to run the test, which cannot be repeated."
        )
        return
    prices = data.read_cached_prices(data.read_tickers(args.universe), cfg, args.cache)
    print(candidate_test.run(prices, earnings.read_earnings(), cfg))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stockrec", description="Screen and rank stocks.")
    commands = parser.add_subparsers(required=True)
    plain = (
        _update_earnings,
        _save_scores,
        _experiment,
        _search,
        _search_blend,
        _compare_ranges,
        _compare_markets,
        _test_candidate,
    )  # no watchlist
    for run in (_evaluate, _recommend, _snapshot_news, *plain):
        sub = commands.add_parser(run.__name__[1:].replace("_", "-"))
        sub.set_defaults(run=run)
        sub.add_argument("--universe", default="universe.txt")
        if run not in plain:
            sub.add_argument("--watchlist", default="watchlist.txt")
        if run in (_evaluate, _recommend):
            sub.add_argument("--synthetic", choices=["noise", "signal", "risk", "jump"])
        if run is _evaluate:
            sub.add_argument("--model", choices=["logit", "hgb"])  # default depends on --target
            sub.add_argument("--target", choices=["return", "risk", "jump"], default="return")
            sub.add_argument("--era", choices=["history", "ai", "sealed"], default="history")
            sub.add_argument("--from", dest="start", type=pd.Timestamp, metavar="DATE")
            sub.add_argument("--to", dest="end", type=pd.Timestamp, metavar="DATE")
        if run is _experiment:
            sub.add_argument("file")
            sub.add_argument("--period", choices=list(night.PERIODS), required=True)
            sub.add_argument("--version", help="the version chosen for validation")
            sub.add_argument("--repeat", action="store_true", help="design again, after a fix")
        if run in (_search, _search_blend):
            sub.add_argument("--retrain", type=int, default=252, help="trading days between fits")
            sub.add_argument("--question", choices=list(model_search.QUESTIONS), default="jump")
        if run is _search_blend:
            sub.add_argument("name", help="a name for the blend")
            sub.add_argument("members", nargs="+", help="models already on the leaderboard")
        if run is _search:
            sub.add_argument("file")
            sub.add_argument("--jobs", type=int, default=1, help="models to fit at once")
            sub.add_argument("--only", nargs="*", metavar="NAME", help="score only these models")
            sub.add_argument("--top", type=int, default=15, help="leaderboard rows to print")
        if run is _compare_ranges:
            sub.add_argument("--jobs", type=int, default=1, help="years to fit at once")
        if run is _test_candidate:
            sub.add_argument(
                "--run-once", action="store_true", help="run it; it cannot be repeated"
            )
        if run in (
            _experiment,
            _search,
            _search_blend,
            _compare_ranges,
            _compare_markets,
            _test_candidate,
        ):
            sub.add_argument("--cache", default="data/cache", help="folder of saved prices")
        if run is _snapshot_news:
            sub.add_argument("--if-due", action="store_true", help="only if today's is missing")
        if run is _recommend:
            sub.add_argument("--top", type=int, default=10)
            sub.add_argument("--no-news", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        args.run(args)
    except (OSError, ValueError) as exc:  # missing file, missing benchmark
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0
