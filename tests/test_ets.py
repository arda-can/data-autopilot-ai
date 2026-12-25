"""Yerleşik ETS modeli: statsmodels sonuçlarıyla eşitlik, ölçekten bağımsızlık ve bilinen süreci geri bulma.

`REFERENCE` değerleri statsmodels 0.15.0 `ETSModel` ile aynı seriler üzerinde üretildi. statsmodels'in ETS sınıfı,
kullanmadığı derlenmiş Kalman filtresi modüllerini de yüklediği için bazı Windows makinelerinde içe aktarılamıyor;
sabit değerler karşılaştırmanın orada da yapılmasını sağlar.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.ets import fit_ets

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "sönümlü": {"trend": True, "damped": True},
    "doğrusal": {"trend": True, "damped": False},
    "trendsiz": {"trend": False},
}


def _series(name: str) -> tuple[np.ndarray, int | None]:
    rng = np.random.default_rng(7)
    if name == "aylık":
        t = np.arange(60)
        return 100 + 2 * t + 15 * np.sin(2 * np.pi * t / 12) + rng.normal(0, 4, 60), 12
    if name == "rassal":
        return 50 + np.cumsum(rng.normal(0, 3, 80)), None
    return 1000 + 30 * np.arange(14) + rng.normal(0, 20, 14), None


# (seri, model): log-olabilirlik, AICc, 12 adımlık tahmin ve %80 aralık üst sınırının ilk/son değeri
REFERENCE: dict[tuple[str, str], tuple[float, float, float, float, float, float]] = {
    ("aylık", "sönümlü"): (-155.390, 367.780, 222.937, 232.955, 227.070, 242.320),
    ("aylık", "doğrusal"): (-152.007, 356.698, 221.414, 235.651, 225.320, 239.558),
    ("aylık", "trendsiz"): (-176.949, 398.550, 215.193, 208.363, 221.113, 225.947),
    ("rassal", "sönümlü"): (-190.470, 394.092, 7.381, 5.767, 10.734, 17.143),
    ("rassal", "doğrusal"): (-191.606, 394.023, 7.126, 1.230, 10.527, 13.018),
    ("rassal", "trendsiz"): (-193.182, 392.679, 7.662, 7.662, 11.131, 19.678),
    ("kısa", "sönümlü"): (-55.891, 135.782, 1406.144, 1660.790, 1422.943, 1677.589),
    ("kısa", "doğrusal"): (-55.294, 128.089, 1418.148, 1749.625, 1434.246, 1765.724),
    ("kısa", "trendsiz"): (-68.463, 145.326, 1371.390, 1371.390, 1412.628, 1514.230),
}


@pytest.mark.parametrize(("name", "model"), list(REFERENCE))
def test_matches_statsmodels_reference(name: str, model: str) -> None:
    values, period = _series(name)
    log_likelihood, aicc, first, last, upper_first, upper_last = REFERENCE[name, model]

    fit = fit_ets(values, period=period, **MODELS[model])

    assert fit.log_likelihood == pytest.approx(log_likelihood, abs=0.02)
    assert fit.aicc == pytest.approx(aicc, abs=0.05)
    forecast, (_, upper) = fit.forecast(12), fit.interval(12, 0.8)
    tolerance = 0.01 * (upper_last - last)
    assert forecast[[0, -1]] == pytest.approx([first, last], abs=tolerance)
    assert upper[[0, -1]] == pytest.approx([upper_first, upper_last], abs=2 * tolerance)


@pytest.mark.parametrize("model", list(MODELS))
def test_matches_installed_statsmodels(model: str) -> None:
    ets = pytest.importorskip(
        "statsmodels.tsa.exponential_smoothing.ets", reason="statsmodels ETS bu makinede yüklenemiyor",
        exc_type=ImportError,
    )
    values, period = _series("aylık")
    options = MODELS[model]
    reference = ets.ETSModel(
        pd.Series(values), error="add", trend="add" if options["trend"] else None,
        damped_trend=options.get("damped", False), seasonal="add", seasonal_periods=period,
    ).fit(disp=False)

    fit = fit_ets(values, period=period, **options)

    # Bizim arama daha iyi bir çözüm bulabilir; daha kötüsünü bulmamalı.
    assert fit.log_likelihood >= reference.llf - 0.02
    assert fit.aicc <= reference.aicc + 0.05


def test_result_does_not_depend_on_the_unit_of_the_series() -> None:
    """Regresyon: milyon ölçeğindeki ciro serisinde statsmodels araması erken duruyor, aralık 3–4 kat genişliyordu."""
    values, period = _series("aylık")

    small = fit_ets(values, trend=True, period=period)
    large = fit_ets(values * 1e6 + 5e8, trend=True, period=period)

    assert large.forecast(6) == pytest.approx(small.forecast(6) * 1e6 + 5e8, rel=1e-4)
    small_width = np.subtract(*small.interval(6, 0.8)[::-1])
    large_width = np.subtract(*large.interval(6, 0.8)[::-1])
    assert large_width == pytest.approx(small_width * 1e6, rel=1e-2)


def test_seasonal_forecast_continues_the_pattern_from_the_right_phase() -> None:
    pattern = np.array([10.0, 20.0, 30.0, 40.0, 50.0, 5.0, 1.0])
    values = np.resize(pattern, 7 * 8 + 3)  # seri haftanın üçüncü gününde bitiyor

    fit = fit_ets(values, trend=False, period=7)

    assert fit.forecast(9) == pytest.approx(np.resize(np.roll(pattern, -3), 9), abs=1e-3)


def test_interval_covers_the_future_about_as_often_as_it_claims() -> None:
    rng = np.random.default_rng(11)
    inside = []
    for _ in range(60):
        level, path = 100.0, []
        for error in rng.normal(0, 5, 126):
            path.append(level + error)
            level += 0.4 * error
        lower, upper = fit_ets(np.array(path[:120]), trend=False).interval(6, 0.8)
        inside.append((np.array(path[120:]) >= lower) & (np.array(path[120:]) <= upper))
    assert 0.72 <= np.mean(inside) <= 0.88


def test_constant_series_and_short_series() -> None:
    flat = fit_ets(np.full(24, 7.0), trend=False)
    assert flat.forecast(3) == pytest.approx([7, 7, 7])
    assert np.isfinite(flat.aicc)
    with pytest.raises(ValueError, match="yetersiz"):
        fit_ets(np.arange(10.0), trend=True, period=12)
    with pytest.raises(ValueError, match="boş ya da sonsuz"):
        fit_ets(np.array([1.0, np.nan, 3.0, 4.0, 5.0, 6.0]), trend=False)


def test_forecasting_does_not_load_the_statespace_binaries() -> None:
    """Regresyon: Akıllı Uygulama Denetimi bu modüllerden birini engelleyince tarih sütunlu her veri çöküyordu."""
    code = (
        "import sys, numpy as np, pandas as pd\n"
        "from core.timeseries import TimeSeriesEngine\n"
        "days = pd.date_range('2024-01-01', periods=120)\n"
        "frame = pd.DataFrame({'tarih': np.repeat(days, 5 + days.dayofweek)})\n"
        "assert len(TimeSeriesEngine().analyze(frame).summary.forecast) > 0\n"
        "assert not [name for name in sys.modules if name.startswith('statsmodels.tsa.statespace')]\n"
    )
    outcome = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert outcome.returncode == 0, outcome.stderr[-2000:]
