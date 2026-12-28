"""Ayrıştırma: rastgele seride döngü ya da olağan dışı gün uydurulmaz, gerçek döngü ve sıçrama kaçırılmaz.

Regresyon: STL tabanlı eski ölçü, döngüsü olmayan günlük serilerin %95'inde "döngü var" diyor, haftalık ve iki
yıllık aylık serilerde gücü her zaman 1,00 veriyor ve seri başına yaklaşık beş olağan dışı gün buluyordu.
"""

from __future__ import annotations

import numpy as np
import pytest

from core.decompose import OUTLIER_Z, decompose

SERIES = 60


def _noise(rng: np.random.Generator, length: int, correlation: float = 0.0) -> np.ndarray:
    steps = rng.normal(0, 4, length)
    values = np.zeros(length)
    for index in range(1, length):
        values[index] = correlation * values[index - 1] + steps[index]
    return 100 + values


@pytest.mark.parametrize(("period", "length"), [(7, 60), (7, 300), (12, 28), (12, 60), (52, 115), (52, 170)])
@pytest.mark.parametrize("correlation", [0.0, 0.6])
def test_random_series_has_no_cycle_and_no_unusual_periods(period: int, length: int, correlation: float) -> None:
    rng = np.random.default_rng(7)
    results = [decompose(_noise(rng, length, correlation), period) for _ in range(SERIES)]
    assert np.mean([item.is_seasonal for item in results]) <= 0.10
    assert np.mean([item.strength for item in results]) <= 0.15
    assert np.mean([(np.abs(item.residual) >= OUTLIER_Z * item.scale).sum() for item in results]) <= 0.15


@pytest.mark.parametrize(("period", "length"), [(7, 60), (7, 300), (12, 60), (52, 170)])
def test_real_cycle_is_found_and_measured(period: int, length: int) -> None:
    """Döngünün ve gürültünün varyansı eşit: gerçek güç 0,5."""
    rng = np.random.default_rng(8)
    wave = 4 * np.sqrt(2) * np.sin(2 * np.pi * np.arange(length) / period)
    results = [decompose(_noise(rng, length) + wave, period) for _ in range(SERIES)]
    assert np.mean([item.is_seasonal for item in results]) >= 0.95
    assert np.mean([item.strength for item in results]) == pytest.approx(0.5, abs=0.07)


@pytest.mark.parametrize("period", [None, 7])
def test_spike_is_isolated_without_hiding_the_cycle(period: int | None) -> None:
    rng = np.random.default_rng(9)
    effects = np.array([12, 6, 2, 0, -3, -7, -10])
    values = 100 + 0.2 * np.arange(140) + rng.normal(0, 2, 140) + (effects[np.arange(140) % 7] if period else 0)
    values[70] += 300
    result = decompose(values, period)
    assert np.flatnonzero(np.abs(result.residual) >= OUTLIER_Z * result.scale).tolist() == [70]
    assert result.residual[70] == pytest.approx(300, abs=8)
    if period:
        assert result.is_seasonal and result.strength > 0.8
        assert result.seasonal[:7] == pytest.approx(effects, abs=1.5)


def test_parts_add_up_to_the_series() -> None:
    values = _noise(np.random.default_rng(10), 90)
    result = decompose(values, 7)
    assert result.trend + result.seasonal + result.residual == pytest.approx(values)
    assert result.seasonal[:7].mean() == pytest.approx(0, abs=1e-9)


@pytest.mark.parametrize("values", [np.full(60, 5.0), np.zeros(30)])
def test_constant_series_claims_nothing(values: np.ndarray) -> None:
    result = decompose(values, 7)
    assert not result.is_seasonal and result.strength == 0
    assert result.residual == pytest.approx(np.zeros(len(values)), abs=1e-9)


def test_perfect_cycle_has_full_strength() -> None:
    result = decompose(np.tile([30.0, 28, 26, 24, 22, 12, 8], 30), 7)
    assert result.is_seasonal and result.strength == 1
