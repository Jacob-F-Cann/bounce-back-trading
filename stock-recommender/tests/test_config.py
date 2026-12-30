import dataclasses

import pytest

from stockrec.config import FEATURES, JUMP_FEATURES, Config


def test_features_are_unique_and_count_eleven():
    assert len(FEATURES) == 11
    assert len(set(FEATURES)) == 11


def test_test_size_is_multiple_of_horizon():
    cfg = Config()
    assert cfg.test_size % cfg.horizon == 0


def test_dates_and_settings_of_the_predeclared_test():  # docs/LONG_HISTORY_TEST.md
    cfg = Config()
    assert (cfg.start, cfg.ai_era_from) == ("1993-01-29", "2022-11-30")
    assert cfg.risk_design == ("2015-01-01", "2020-12-31")
    assert (cfg.min_train, cfg.test_size) == (378, 63)
    assert (cfg.jump_size, cfg.jump_horizon, cfg.jump_min_tstat) == (0.05, 5, 3.0)
    assert len(set(JUMP_FEATURES)) == 8


def test_settings_of_the_sealed_test():  # docs/JUMP_TEST_2027.md
    cfg = Config()
    assert cfg.sealed == ("2027-01-01", "2027-12-31") and cfg.sealed_min_dates == 45


def test_config_is_frozen():
    cfg = Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.horizon = 5  # type: ignore[misc]
