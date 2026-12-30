from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    benchmark: str = "SPY"
    start: str = "1993-01-29"  # the first day of SPY, the benchmark
    # Outcomes from this date on never train or test a model. They are only a caution.
    ai_era_from: str | None = "2022-11-30"  # ChatGPT's release; None: no limit
    # AI-era dates kept for one final test, first and last. Nothing scores them before that run.
    # None: no such test. See docs/JUMP_TEST_2027.md.
    sealed: tuple[str, str] | None = ("2027-01-01", "2027-12-31")
    sealed_min_dates: int = 45
    horizon: int = 21
    min_train: int = 378
    test_size: int = 63  # must be a multiple of horizon
    embargo: int = 5
    train_step: int = 5
    cost_bps: float = 10.0  # per side
    top_frac: float = 0.2
    min_names: int = 10  # test dates with fewer screened names are skipped
    min_tstat: float = 2.0
    # Whether a return model that passes may rank stocks. False: its narrow pass leans on
    # survivorship bias. See docs/LONG_HISTORY_TEST.md.
    trust_return_model: bool = False
    min_test_dates: int = 24
    min_dollar_vol: float = 1e7
    max_vol: float = 0.80
    max_drawdown: float = -0.50
    interest_weight: float = 0.3
    # The risk model was designed on these dates, so they never count in its gate.
    risk_design: tuple[str, str] | None = ("2015-01-01", "2020-12-31")
    jump_size: float = 0.05  # one-day move, either way
    jump_horizon: int = 5
    jump_min_tstat: float = 3.0
    news_lookback_days: int = 7
    min_headlines: int = 3


FEATURES: list[str] = [
    "ret_5",
    "ret_21",
    "ret_63",
    "mom_12_1",
    "vol_21",
    "vol_63",
    "dist_sma_200",
    "drawdown_252",
    "rsi_14",
    "volume_trend",
    "beta_126",
]
# Display wording for each feature, used in reasons and charts.
FEATURE_NAMES: dict[str, str] = {
    "ret_5": "5-day return",
    "ret_21": "1-month return",
    "ret_63": "3-month return",
    "mom_12_1": "past-year return",
    "vol_21": "1-month volatility",
    "vol_63": "3-month volatility",
    "dist_sma_200": "price vs 200-day average",
    "drawdown_252": "price vs 1-year high",
    "rsi_14": "RSI",
    "volume_trend": "volume trend",
    "beta_126": "beta",
}
# Display wording of the jump model's inputs, for the charts that explain it.
JUMP_FEATURE_NAMES: dict[str, str] = {
    "vol_63": "3-month volatility",
    "vol_252": "1-year volatility",
    "range_21": "daily high-low range",
    "max5": "biggest move this week",
    "esize": "usual earnings move",
    "due5": "earnings report due",
    "due5size": "size of the move due",
    "since": "days since last report",
}
RISK_FEATURES: list[str] = ["vol_21", "vol_63", "vol_252", "range_21"]
JUMP_FEATURES: list[str] = [
    "vol_63",
    "vol_252",
    "range_21",
    "max5",
    "esize",
    "due5",
    "due5size",
    "since",
]
