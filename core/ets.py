"""Toplamsal hatalı üstel düzleştirme (ETS) modeli: yalnızca NumPy ve SciPy.

statsmodels'in `ETSModel` sınıfı, hiç kullanmadığı Kalman filtresi modüllerini de yükler. Windows Akıllı Uygulama
Denetimi bu derlenmiş modüllerden birini engellediğinde bütün zaman serisi analizi çöküyordu. Bu modül aynı
modeli (Hyndman ve ark., "Forecasting with Exponential Smoothing", 2008) aynı tanımlarla kurar:

    y_t = l_{t-1} + φ·b_{t-1} + s_{t-m} + e_t
    l_t = l_{t-1} + φ·b_{t-1} + α·e_t,   b_t = φ·b_{t-1} + β·e_t,   s_t = s_{t-m} + γ·e_t

Çözüm iki parçalıdır. Düzleştirme katsayıları verildiğinde hatalar başlangıç durumlarında (l0, b0, s) doğrusaldır;
bu yüzden başlangıç durumları en küçük kareler ile kesin çözülür ve sayısal arama yalnızca en fazla dört katsayı
üzerinde yapılır. Hatalar indirgenmiş ARMA biçimiyle (`scipy.signal.lfilter`) hesaplanır: e = A(L)/B(L)·(y − d),
d başlangıç durumlarının hatasız izlediği yoldur. Parametre sayımı ve AICc statsmodels ile aynıdır;
`tests/test_ets.py` sonuçları statsmodels ile karşılaştırır.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy import optimize, signal, stats

_EDGE = 1e-4  # katsayılar (0, 1) sınırına yapışmasın
_DAMPING = (0.80, 0.98)  # sönümleme aralığı: altında trend hemen ölür, üstünde doğrusal trendden ayırt edilmez
# Olabilirlik yüzeyinde birden çok tepe olabilir: önce kaba ızgara taranır, en iyi noktalar hassaslaştırılır.
_GRID = ((0.02, 0.1, 0.3, 0.6, 0.9), (0.005, 0.1, 0.5), (0.005, 0.1, 0.4), (0.82, 0.9, 0.97))
_REFINED_STARTS = 4


@dataclass(frozen=True)
class ETSFit:
    """Kurulmuş model. `forecast` ortalama tahmini, `interval` tahmin aralığını verir."""

    alpha: float
    beta: float
    gamma: float
    phi: float
    trend: bool
    period: int | None
    level: float
    slope: float
    season: np.ndarray  # bir sonraki dönemden başlayarak son mevsimsel durumlar
    variance: float  # hataların kareler ortalaması
    log_likelihood: float
    aic: float
    aicc: float

    def forecast(self, steps: int) -> np.ndarray:
        horizon = np.arange(1, steps + 1)
        mean = np.full(steps, self.level, dtype=float)
        if self.trend:
            mean += self.slope * np.cumsum(self.phi ** horizon)
        if self.period:
            mean += self.season[(horizon - 1) % self.period]
        return mean

    def interval(self, steps: int, coverage: float) -> tuple[np.ndarray, np.ndarray]:
        """Analitik tahmin aralığı: h adım sonrasının varyansı σ²·(1 + Σ c_j²), c_j = j adım önceki hatanın etkisi."""
        lags = np.arange(1, steps)
        effect = np.full(len(lags), self.alpha)
        if self.trend:
            effect = effect + self.beta * np.cumsum(self.phi ** lags)
        if self.period:
            effect = effect + self.gamma * (lags % self.period == 0)
        spread = np.sqrt(self.variance * (1 + np.concatenate([[0.0], np.cumsum(effect ** 2)])))
        half = float(stats.norm.ppf(0.5 + coverage / 2)) * spread
        mean = self.forecast(steps)
        return mean - half, mean + half


def _lag(power: int) -> np.ndarray:
    """1 − L^power polinomu."""
    polynomial = np.zeros(power + 1)
    polynomial[0], polynomial[-1] = 1.0, -1.0
    return polynomial


def _add(*polynomials: np.ndarray) -> np.ndarray:
    total = np.zeros(max(len(item) for item in polynomials))
    for item in polynomials:
        total[: len(item)] += item
    return total


def _error_filter(
    alpha: float, beta: float, gamma: float, phi: float, trend: bool, period: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """e = A(L)/B(L)·y filtresinin payı ve paydası."""
    damping = np.array([1.0, -phi]) if trend else np.array([1.0])
    seasonal = _lag(period) if period else np.array([1.0])
    growth = np.convolve(damping, _lag(1))
    numerator = np.convolve(growth, seasonal)
    level = alpha * damping
    if trend:
        level = _add(level, np.array([beta * phi]))
    denominator = _add(numerator, np.convolve(np.concatenate([[0.0], level]), seasonal))
    if period:
        denominator = _add(denominator, gamma * np.concatenate([np.zeros(period), growth]))
    return numerator, denominator


def _initial_paths(size: int, phi: float, trend: bool, period: int | None) -> np.ndarray:
    """Her başlangıç durumunun, hata yokken seriye katkısı (satırlar: düzey, eğim, mevsim konumları)."""
    rows = [np.ones(size)]
    if trend:
        rows.append(np.cumsum(phi ** np.arange(1, size + 1)))
    if period:
        rows.extend(np.eye(period)[np.arange(size) % period].T)
    return np.vstack(rows)


def _solve(
    values: np.ndarray, coefficients: tuple[float, float, float, float], trend: bool, period: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """(başlangıç durumları, hatalar): verilen katsayılarda en küçük kareler çözümü."""
    numerator, denominator = _error_filter(*coefficients, trend, period)
    paths = _initial_paths(len(values), coefficients[3], trend, period)
    target = signal.lfilter(numerator, denominator, values)
    design = signal.lfilter(numerator, denominator, paths, axis=1).T
    # Düzey ile mevsim toplamı ayırt edilemez; `lstsq` en küçük normlu çözümü verir, tahminler etkilenmez.
    initial = np.linalg.lstsq(design, target, rcond=None)[0]
    return initial, target - design @ initial


def fit_ets(values: np.ndarray, *, trend: bool, damped: bool = False, period: int | None = None) -> ETSFit:
    """Modeli en çok olabilirlikle kurar. Veri modele yetmiyorsa Türkçe `ValueError`."""
    y = np.asarray(values, dtype=float)
    size = len(y)
    if not np.isfinite(y).all():
        raise ValueError("Seride boş ya da sonsuz değer var; model kurulamaz.")
    # α, l0, hata varyansı; trendle β ve b0; sönümle φ; mevsimle γ ve başlangıç mevsim durumları.
    parameters = 3 + (2 if trend else 0) + int(damped) + (1 + period if period else 0)
    if size <= parameters:
        raise ValueError(f"{parameters} parametreli model için {size} dönem yetersiz.")
    scale = float(np.std(y)) or 1.0
    center = float(np.mean(y))
    scaled = (y - center) / scale

    def coefficients(point: np.ndarray) -> tuple[float, float, float, float]:
        # β ve γ, α'nın payı olarak aranır: 0 < β < α ve 0 < γ < 1 − α kısıtları kendiliğinden sağlanır.
        alpha = float(point[0])
        beta = alpha * float(point[1]) if trend else 0.0
        gamma = (1 - alpha) * float(point[2]) if period else 0.0
        phi = float(point[3]) if damped else (1.0 if trend else 0.0)
        return alpha, beta, gamma, phi

    def loss(point: np.ndarray) -> float:
        errors = _solve(scaled, coefficients(point), trend, period)[1]
        mean_square = float(np.mean(errors ** 2))
        return np.log(max(mean_square, 1e-300)) if np.isfinite(mean_square) else 1e10

    active = [True, trend, bool(period), damped]
    bounds = [(_EDGE, 1 - _EDGE)] * 3 + [_DAMPING]

    def expand(reduced: np.ndarray) -> np.ndarray:
        point = np.array([0.1, 0.1, 0.1, 0.95])
        point[active] = reduced
        return point

    grid = [np.array(point) for point in product(*(axis for axis, used in zip(_GRID, active) if used))]
    grid.sort(key=lambda reduced: loss(expand(reduced)))
    best: optimize.OptimizeResult | None = None
    for start in grid[:_REFINED_STARTS]:
        outcome = optimize.minimize(
            lambda reduced: loss(expand(reduced)), start, method="L-BFGS-B",
            bounds=[bound for bound, used in zip(bounds, active) if used],
        )
        if best is None or outcome.fun < best.fun:
            best = outcome
    if best is None or not np.isfinite(best.fun) or best.fun >= 1e10:
        raise ValueError("Model katsayıları bulunamadı.")

    alpha, beta, gamma, phi = coefficients(expand(best.x))
    initial, errors = _solve(scaled, (alpha, beta, gamma, phi), trend, period)
    level, slope = float(initial[0]), float(initial[1]) if trend else 0.0
    season = initial[2 if trend else 1:].copy() if period else np.zeros(0)
    for index, error in enumerate(errors):
        carried = phi * slope
        level, slope = level + carried + alpha * error, carried + beta * error
        if period:
            season[index % period] += gamma * error
    if period:
        season = np.roll(season, -(size % period))

    variance = float(np.mean(errors ** 2)) * scale ** 2
    # Kusursuz uyumda (ör. sabit seri) olabilirlik sonsuza gider; ölçeğe göre ihmal edilebilir bir taban kullanılır.
    floor = max(variance, (1e-12 * max(scale, abs(center), 1.0)) ** 2)
    log_likelihood = -size / 2 * (np.log(2 * np.pi * floor) + 1)
    aic = 2 * parameters - 2 * log_likelihood
    # Kalan serbestlik derecesi yoksa düzeltme tanımsızdır; karşılaştırma AIC ile yapılır.
    spare = size - parameters - 1
    aicc = aic + 2 * parameters * (parameters + 1) / spare if spare > 0 else float("inf")
    return ETSFit(
        alpha=alpha, beta=beta, gamma=gamma, phi=phi, trend=trend, period=period,
        level=level * scale + center, slope=slope * scale, season=season * scale, variance=variance,
        log_likelihood=float(log_likelihood), aic=float(aic), aicc=float(aicc),
    )
