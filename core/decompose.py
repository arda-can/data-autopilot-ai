"""Serinin eğilim + dönemsel etki + artık olarak ayrıştırılması ve dönemselliğin sınanması.

STL her dönem için ayrı bir yumuşatma öğrendiği için rastgele dalgalanmayı da "mevsimsellik" diye açıklar:
döngüsü olmayan serilerde bile güç 0,4–1,0 çıkar, artıklar yapay olarak küçülür ve olağan günler aykırı görünür.
Burada tek bir regresyon kurulur (parçalı doğrusal eğilim + dönem başına sabit etki) ve etkilerin açıkladığı pay
serbestlik derecesiyle düzeltilir; döngü yoksa beklenen değeri sıfırdır.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

OUTLIER_Z = 4.0
MIN_STRENGTH = 0.05
MAX_P_VALUE = 0.01
_TREND_SPAN = 14       # mevsimsellik ölçülmeyen seride eğilim en az bu kadar dönemde bir yön değiştirebilir
_MAX_ROUNDS = 5


@dataclass(frozen=True)
class Structure:
    trend: np.ndarray
    seasonal: np.ndarray | None   # her dönem için ortalaması sıfır olan etki
    residual: np.ndarray
    scale: float                  # olağan dışı dönemler hariç artık standart sapması
    strength: float | None        # dönemsel etkinin eğilim dışı değişimde açıkladığı pay (düzeltilmiş, 0–1)
    p_value: float | None

    @property
    def is_seasonal(self) -> bool:
        """Döngü rastgele dalgalanmadan ayırt edilebiliyor ve gözle görülür bir pay açıklıyor."""
        return (
            self.strength is not None and self.p_value is not None
            and self.p_value < MAX_P_VALUE and self.strength >= MIN_STRENGTH
        )


def _trend_basis(n: int, span: int) -> np.ndarray:
    time = np.linspace(0.0, 1.0, n)
    knots = np.linspace(0.0, 1.0, max(1, n // span) + 1)[1:-1]
    return np.column_stack([np.ones(n), time, *(np.clip(time - knot, 0.0, None) for knot in knots)])


def _coefficients(design: np.ndarray, values: np.ndarray, keep: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(design[keep], values[keep], rcond=None)[0]


def decompose(values: np.ndarray, period: int | None) -> Structure:
    """Seriyi ayrıştırır; olağan dışı dönemler (|z| ≥ 4) katsayıları ve gücü etkilemez."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    base = _trend_basis(n, 2 * period if period else _TREND_SPAN)
    dummies = np.eye(period)[np.arange(n) % period][:, 1:] if period else np.empty((n, 0))
    design = np.hstack([base, dummies])
    keep = np.ones(n, dtype=bool)
    for _ in range(_MAX_ROUNDS):
        residual = values - design @ _coefficients(design, values, keep)
        freedom = int(keep.sum()) - np.linalg.matrix_rank(design[keep])
        scale = _robust_scale(residual[keep], freedom)
        if not scale > 0:
            break
        updated = np.abs(residual) < OUTLIER_Z * scale
        too_few = updated.sum() < design.shape[1] + 3 or np.linalg.matrix_rank(design[updated]) < design.shape[1]
        if too_few or (updated == keep).all():
            break
        keep = updated

    coefficients = _coefficients(design, values, keep)
    residual = values - design @ coefficients
    freedom = int(keep.sum()) - np.linalg.matrix_rank(design[keep])
    scale = _robust_scale(residual[keep], freedom)
    trend = base @ coefficients[: base.shape[1]]
    if not period:
        return Structure(trend, None, residual, scale, None, None)

    effects = np.concatenate([[0.0], coefficients[base.shape[1]:]])
    level = float(effects.mean())
    seasonal = (effects - level)[np.arange(n) % period]
    strength, p_value = _seasonal_evidence(values, base, residual, keep, freedom, period)
    return Structure(trend + level, seasonal, residual, scale, strength, p_value)


def _robust_scale(residual: np.ndarray, freedom: int) -> float:
    """MAD tabanlı standart sapma; öğrenilen parametre sayısı kadar küçülen artıklar düzeltilir."""
    if freedom < 1:
        return 0.0
    spread = float(np.median(np.abs(residual - np.median(residual)))) * 1.4826
    return spread * float(np.sqrt(len(residual) / freedom))


def _seasonal_evidence(
    values: np.ndarray, base: np.ndarray, residual: np.ndarray, keep: np.ndarray, freedom: int, period: int,
) -> tuple[float, float]:
    """Dönem etkisi olan ve olmayan iki modelin karşılaştırması: düzeltilmiş kısmi R² ve F testi."""
    full = float((residual[keep] ** 2).sum())
    reduced = float(((values - base @ _coefficients(base, values, keep))[keep] ** 2).sum())
    slots = period - 1
    if freedom < 1 or reduced <= 1e-12 * max(1.0, float((values ** 2).sum())):
        return 0.0, 1.0
    if full <= 1e-9 * reduced:
        return 1.0, 0.0
    strength = 1 - (full / freedom) / (reduced / (freedom + slots))
    f_value = ((reduced - full) / slots) / (full / freedom)
    return float(np.clip(strength, 0.0, 1.0)), float(stats.f.sf(f_value, slots, freedom))
