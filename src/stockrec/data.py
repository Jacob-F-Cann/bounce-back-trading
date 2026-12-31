"""Price loading from Yahoo Finance, with a per-ticker parquet cache."""

import logging
import time
from pathlib import Path

import pandas as pd
import yfinance as yf

from stockrec.config import Config

log = logging.getLogger(__name__)

COLUMNS = ["open", "high", "low", "close", "volume"]


def read_tickers(path: str | Path) -> list[str]:
    """One ticker per line; `#` starts a comment. Uppercased and deduplicated in order."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    tickers = (line.split("#", 1)[0].strip().upper() for line in lines)
    return list(dict.fromkeys(t for t in tickers if t))


def _to_panel(raw: pd.DataFrame | None, tickers: list[str]) -> dict[str, pd.DataFrame]:
    """Convert `yf.download` output to one contract panel per ticker that has data."""
    if raw is None or raw.empty:
        return {}
    today = pd.Timestamp.now(tz="America/New_York").tz_localize(None).normalize()
    panels = {}
    for ticker in tickers:
        if isinstance(raw.columns, pd.MultiIndex):
            if ticker not in raw.columns.get_level_values(0):
                continue
            frame = raw[ticker]
        elif len(tickers) == 1:  # some yfinance versions return flat columns for one ticker
            frame = raw
        else:
            raise ValueError("Unexpected yfinance output: flat columns for several tickers")
        frame = frame.rename(columns=str.lower)[COLUMNS].astype("float64")
        dates = pd.DatetimeIndex(frame.index)
        if dates.tz is not None:
            dates = dates.tz_localize(None)  # keeps the exchange's local date
        frame.index = dates.normalize().as_unit("ns")
        # Today's bar may still be incomplete, so it is never used.
        frame = frame[frame["close"].notna() & (frame.index < today)]
        if frame.empty:
            continue
        frame.index = pd.MultiIndex.from_product([frame.index, [ticker]], names=["date", "ticker"])
        frame.columns.name = None
        panels[ticker] = frame.sort_index()
    return panels


def _is_stale(path: Path, max_age_hours: float) -> bool:
    return not path.exists() or path.stat().st_mtime < time.time() - max_age_hours * 3600


def _download(tickers: list[str], cfg: Config) -> dict[str, pd.DataFrame]:
    """Fresh panels for the tickers that could be downloaded; {} if the download fails."""
    if not tickers:
        return {}
    # Redownload the full history rather than appending: adjusted prices are
    # restated after every split and dividend, so old and new rows would not match.
    try:
        raw = yf.download(
            tickers, start=cfg.start, auto_adjust=True, group_by="ticker", progress=False
        )
        return _to_panel(raw, tickers)
    except Exception as exc:  # yfinance raises many types; the caller falls back to the cache
        log.warning("Price download failed: %s", exc)
        return {}


def _cache_files(tickers: list[str], cfg: Config, cache_dir: str | Path) -> dict[str, Path]:
    folder = Path(cache_dir) / f"from_{cfg.start}"  # files with another start would be incomplete
    return {ticker: folder / f"{ticker}.parquet" for ticker in tickers}


def read_cached_prices(
    tickers: list[str], cfg: Config, cache_dir: str | Path = "data/cache"
) -> pd.DataFrame:
    """Saved prices for `tickers` plus the benchmark. Never downloads or writes anything."""
    wanted = list(dict.fromkeys(t.upper() for t in [*tickers, cfg.benchmark]))
    paths = _cache_files(wanted, cfg, cache_dir)
    missing = [ticker for ticker, path in paths.items() if not path.exists()]
    if missing:
        raise ValueError(f"no saved prices in {cache_dir} for: {', '.join(missing)}")
    return pd.concat([pd.read_parquet(path) for path in paths.values()]).sort_index()


def load_prices(
    tickers: list[str],
    cfg: Config,
    cache_dir: str | Path = "data/cache",
    max_age_hours: float = 12,
) -> pd.DataFrame:
    """Adjusted daily prices for `tickers` plus the benchmark, as a (date, ticker) panel."""
    wanted = list(dict.fromkeys(t.upper() for t in [*tickers, cfg.benchmark]))
    paths = _cache_files(wanted, cfg, cache_dir)
    paths[wanted[0]].parent.mkdir(parents=True, exist_ok=True)
    stale = [t for t, path in paths.items() if _is_stale(path, max_age_hours)]
    fresh = _download(stale, cfg)

    panels = []
    for ticker, path in paths.items():
        if ticker in fresh:
            fresh[ticker].to_parquet(path)
            panels.append(fresh[ticker])
        elif path.exists():
            if ticker in stale:
                log.warning("%s: download failed, using stale cache %s", ticker, path)
            panels.append(pd.read_parquet(path))
        else:
            log.warning("%s: no price data, skipping", ticker)

    benchmark = cfg.benchmark.upper()
    if not any(benchmark in p.index.get_level_values("ticker") for p in panels):
        raise ValueError(
            f"No price data for benchmark {benchmark}. Check the network connection and symbol."
        )
    return pd.concat(panels).sort_index()
