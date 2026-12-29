import dataclasses

import pytest

from stockrec.config import FEATURES, JUMP_FEATURES, Config


def test_features_are_unique_and_count_eleven():
    assert len(FEATURES) == 11
    assert len(set(FEATURES)) == 11


def test_test_size_is_multiple_of_horizon():
    cfg = Config()
    assert cfg.test_size % cfg.horizon == 0


def test_only_the_ai_era_is_used():
    cfg = Config()
    assert cfg.start == "2022-01-01" < cfg.jump_from
    assert (cfg.jump_from, cfg.jump_to) == ("2025-01-01", "2026-12-16")  # the test that was run
    assert (cfg.min_train, cfg.test_size) == (378, 63)
    assert (cfg.jump_size, cfg.jump_horizon, cfg.jump_min_tstat) == (0.05, 5, 3.0)
    assert len(set(JUMP_FEATURES)) == 8


def test_config_is_frozen():
    cfg = Config()
    with pytest.raises(dataclasses.FrozenInstanceError):
        cfg.horizon = 5  # type: ignore[misc]
