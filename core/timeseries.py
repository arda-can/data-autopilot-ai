"""Zaman serisi otopilotu: tarih sütunundan trend, mevsimsellik, anomali ve güven aralıklı tahmin.

Akış:
1. Kayıtlar seçilen frekansta (günlük/haftalık/aylık) sayılır veya bir ölçü sütunu toplanır.
2. Tam kapsanmayan ve seyrek kenar dönemler analiz dışı bırakılır (ör. veri setinin başındaki
   deneme ayları); bu, okura not olarak bildirilir.
3. Eğilim ve dönemsel etki ayrıştırılır (`core/decompose.py`); döngünün rastgele dalgalanmadan ayırt edilip
   edilemediği sınanır, artıklardan olağan dışı dönemler bulunur.
4. AICc ile seçilen ETS modeli, en güçlü basit yönteme karşı birden çok pencerede geriye dönük test edilir.
5. Tüm seriyle yeniden kurulan model, %80 tahmin aralığıyla ileriye tahmin üretir.

Modül yalnızca toplulaştırılmış dönem değerleriyle çalışır; ham satır döndürmez.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from pandas.tseries.frequencies import to_offset
from pydantic import BaseModel, Field

from core.columns import has_token, is_averaged_name, is_geo_coordinate_name, is_identifier_column, vocabulary
from core.decompose import OUTLIER_Z, Structure, decompose
from core.ets import ETSFit, fit_ets
from core.formatting import decimal_tr, integer_tr, localize_figure, percent_tr, short_tr
from core.health import is_nonnegative_name

logger = logging.getLogger(__name__)

FrequencyCode = Literal["D", "W", "M"]
Aggregation = Literal["toplam", "ortalama"]

MIN_POINTS = 12
SPARSE_RATIO = 0.10
MAX_ZERO_SHARE = 0.20
EDGE_COVERAGE = 0.90
CENSOR_RATIO = 0.50
ANOMALY_Z = OUTLIER_Z
MAX_ANOMALIES = 5
BACKTEST_FOLDS = 3
SKILL_THRESHOLD = 0.05
INTERVAL = 0.80
_MIN_TRAIN_NON_SEASONAL = 10
_MIN_CYCLES = 3
# Dönem başına kayıt sayısı bundan az oynuyorsa kayıtlar düzenli tutuluyor demektir (sensör, aylık özet tablo).
REGULAR_VARIATION = 0.05
_MAIN_MEASURES = vocabulary(
    "tutar", "tutarı", "ciro", "gelir", "geliri", "satış", "satışlar", "satışı", "revenue", "sales", "amount", "total",
    "toplam", "harcama", "tüketim", "tüketimi", "consumption", "üretim", "production", "talep", "demand",
)

MONTHS_TR = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
             "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")
WEEKDAYS_TR = ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar")


@dataclass(frozen=True)
class _Spec:
    code: FrequencyCode
    pandas_freq: str
    season: int
    horizon: int
    level_window: int
    label: str        # "günlük"
    unit: str         # "gün"
    genitive: str     # "günün"
    locative: str     # "günde"
    min_dead_run: int  # bu kadar ardışık seyrek dönem, seriyi ayrı bölümlere ayırır
    max_censored: int  # sondan en fazla kaç dönem veri kesimi sayılabilir
    reference_window: int
    cycle: str        # "Haftalık"
    slot: str         # profil biriminin adı: "gün" / "ay"
    slots: str        # "günler" / "aylar"
    baseline: str


_SPECS: dict[str, _Spec] = {
    "M": _Spec("M", "MS", 12, 3, 3, "aylık", "ay", "ayın", "ayda", 2, 1, 6, "Yıllık", "ay", "aylar",
               "mevsimsel naif (geçen yılın aynı ayı)"),
    "W": _Spec("W", "W-MON", 52, 8, 8, "haftalık", "hafta", "haftanın", "haftada", 3, 2, 8, "Yıllık", "ay", "aylar",
               "mevsimsel naif (geçen yılın aynı haftası)"),
    "D": _Spec("D", "D", 7, 28, 28, "günlük", "gün", "günün", "günde", 14, 7, 28, "Haftalık", "gün", "günler",
               "mevsimsel naif (geçen haftanın aynı günü)"),
}
_AUTO_ORDER: tuple[FrequencyCode, ...] = ("M", "W", "D")
_NAIVE = "naif (son dönemin değeri)"


# --- Şemalar ---------------------------------------------------------------------------------


class TimeSeriesAnomaly(BaseModel):
    date: str
    label: str
    observed: float
    expected: float
    z: float
    direction: Literal["yüksek", "düşük"]


class ForecastPoint(BaseModel):
    date: str
    mean: float
    lower: float
    upper: float


class TimeSeriesSummary(BaseModel):
    """JSON'a çevrilebilir özet: rapor, arayüz ve ileride API aynı nesneyi kullanır."""

    date_column: str
    value_column: str | None = None
    aggregation: Aggregation | None = None  # None: kayıt sayısı
    value_label: str
    frequency: FrequencyCode
    frequency_label: str
    period_unit: str
    start: str
    end: str
    periods: int
    seasonal_period: int | None = None
    seasonality_strength: float | None = None
    level_change: float | None = None
    model_name: str
    baseline_name: str
    horizon: int
    backtest_folds: int
    model_mae: float | None = None
    baseline_mae: float | None = None
    skill: float | None = None
    beats_baseline: bool = False
    forecast_total: float
    trend_text: str
    seasonality_text: str
    verdict: str
    forecast_text: str
    notes: list[str] = Field(default_factory=list)
    anomalies: list[TimeSeriesAnomaly] = Field(default_factory=list)
    forecast: list[ForecastPoint] = Field(default_factory=list)


@dataclass
class TimeSeriesResult:
    summary: TimeSeriesSummary
    forecast_figure: Any
    seasonal_figure: Any | None = None


@dataclass
class _Built:
    series: pd.Series
    leading_removed: int
    trailing_removed: int
    censored: int
    gaps: int
    zero_share: float


# --- Yardımcılar -----------------------------------------------------------------------------


def format_period(value: pd.Timestamp | str, frequency: str) -> str:
    """Dönemi Türkçe yazar: günlük `24.11.2017`, haftalık `20.11.2017 haftası`, aylık `Kasım 2017`."""
    stamp = pd.Timestamp(value)
    if frequency == "M":
        return f"{MONTHS_TR[stamp.month - 1]} {stamp.year}"
    text = stamp.strftime("%d.%m.%Y")
    return f"{text} haftası" if frequency == "W" else text


def _amount(value: float) -> str:
    """Küçük ölçüler (indirim oranı 0,08) tek ondalıkla "0,1" görünmesin."""
    return decimal_tr(value) if abs(value) >= 10 else short_tr(value)


def _signed(value: float) -> str:
    return f"{'+' if value >= 0 else '−'}{_amount(abs(value))}"


def date_columns(frame: pd.DataFrame) -> list[str]:
    """Tarih sütunları, en uygun olan önce: en az eksik, eşitlikte en erken olay (sipariş < teslimat)."""
    columns = [
        str(column) for column in frame.columns
        if pd.api.types.is_datetime64_any_dtype(frame[column]) and frame[column].notna().sum() >= MIN_POINTS
    ]

    def key(column: str) -> tuple[float, pd.Timestamp]:
        series = frame[column]
        return float(series.isna().mean()), series.dropna().median()

    return sorted(columns, key=key)


def value_columns(frame: pd.DataFrame) -> list[str]:
    """Dönem toplamı alınabilecek sayısal ölçüler (kimlik, koordinat ve sabit sütunlar hariç)."""
    return [
        str(column) for column in frame.select_dtypes(include="number").columns
        if not is_identifier_column(frame[column], column)
        and not is_geo_coordinate_name(column)
        and frame[column].nunique(dropna=True) > 1
    ]


def default_aggregation(column: str) -> Aggregation:
    """Puan, oran, sıcaklık ya da bakiye dönem içinde toplanmaz; ortalaması alınır."""
    return "ortalama" if is_averaged_name(column) else "toplam"


def measure_options(frame: pd.DataFrame) -> list[tuple[str, Aggregation]]:
    """Arayüzde sunulan ölçüler: önce ölçünün doğal özeti; toplanabilen ölçülerde ortalama da seçilebilir."""
    options: list[tuple[str, Aggregation]] = []
    for column in value_columns(frame):
        natural = default_aggregation(column)
        options.append((column, natural))
        if natural == "toplam":
            options.append((column, "ortalama"))
    return options


def measure_label(column: str | None, aggregation: Aggregation | None = None) -> str:
    if column is None:
        return "Kayıt sayısı"
    return f"{column} {'ortalaması' if (aggregation or default_aggregation(column)) == 'ortalama' else 'toplamı'}"


def _main_measure(frame: pd.DataFrame) -> str | None:
    columns = value_columns(frame)
    return next((column for column in columns if has_token(column, _MAIN_MEASURES)), columns[0] if columns else None)


def _is_regular(series: pd.Series) -> bool:
    """Her dönemde neredeyse aynı sayıda kayıt var mı? (kenar dönemler hariç)"""
    inner = series.iloc[1:-1]
    return bool(len(inner) and inner.mean() > 0 and inner.std(ddof=0) / inner.mean() < REGULAR_VARIATION)


def _period_start(dates: pd.Series, spec: _Spec) -> pd.Series:
    if spec.code == "D":
        return dates.dt.floor("D")
    period = "W-SUN" if spec.code == "W" else "M"
    return dates.dt.to_period(period).dt.start_time


def _active_segments(active: np.ndarray, min_dead_run: int) -> list[tuple[int, int]]:
    """Etkin dönemlerin, en az `min_dead_run` uzunlukta ölü aralıklarla ayrılan bölümleri [başlangıç, bitiş).

    Daha kısa ölü aralıklar bölümün içinde kalır (0 olarak sayılır); bölümler etkin dönemle başlar ve biter.
    """
    segments: list[tuple[int, int]] = []
    start: int | None = None
    last_active = -1
    dead = 0
    for index, is_active in enumerate(active):
        if is_active:
            if start is None:
                start = index
            last_active = index
            dead = 0
            continue
        if start is None:
            continue
        dead += 1
        if dead >= min_dead_run:
            segments.append((start, last_active + 1))
            start, dead = None, 0
    if start is not None:
        segments.append((start, last_active + 1))
    return segments


def _pick_segment(segments: list[tuple[int, int]], min_length: int) -> tuple[int, int]:
    """Tahmin güncel veriye dayanmalı: en az `min_length` dönemlik en son bölüm; yoksa en uzunu."""
    if not segments:
        return (0, 0)
    for segment in reversed(segments):
        if segment[1] - segment[0] >= min_length:
            return segment
    return max(segments, key=lambda segment: segment[1] - segment[0])


# --- Motor -----------------------------------------------------------------------------------


class TimeSeriesEngine:
    """Deterministik zaman serisi analizi; LLM kullanmaz."""

    def analyze(
        self,
        frame: pd.DataFrame,
        date_column: str | None = None,
        value_column: str | None = None,
        frequency: FrequencyCode | Literal["auto"] = "auto",
        aggregation: Aggregation | None = None,
        auto_measure: bool = False,
    ) -> TimeSeriesResult:
        """`value_column` verilmezse kayıt sayısı incelenir.

        `auto_measure`: kayıtlar düzenli aralıklarla tutulmuşsa (sensör ölçümü, aylık özet tablo) kayıt sayısı
        hiçbir şey anlatmaz; bu durumda tablodaki ana ölçü incelenir ve gerekçesi not edilir.
        """
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("Zaman serisi analizi için boş olmayan bir pandas DataFrame gereklidir.")
        if date_column is None:
            candidates = date_columns(frame)
            if not candidates:
                raise ValueError("Zaman serisi analizi için tarih sütunu bulunamadı.")
            date_column = candidates[0]
        if date_column not in frame.columns or not pd.api.types.is_datetime64_any_dtype(frame[date_column]):
            raise ValueError(f"'{date_column}' bir tarih sütunu değil.")
        if value_column is not None and (
            value_column not in frame.columns or not pd.api.types.is_numeric_dtype(frame[value_column])
        ):
            raise ValueError(f"'{value_column}' sayısal bir ölçü sütunu değil.")
        aggregation = None if value_column is None else aggregation or default_aggregation(value_column)
        if frequency != "auto" and frequency not in _SPECS:
            raise ValueError(f"Desteklenmeyen frekans: {frequency}")

        events = pd.DataFrame({"date": frame[date_column]})
        if value_column is not None:
            events["value"] = frame[value_column]
        events = events.dropna(subset=["date"])
        notes: list[str] = []
        if value_column is not None:
            missing = int(events["value"].isna().sum())
            if missing:
                notes.append(
                    f"'{value_column}' değeri boş olan {integer_tr(missing)} kayıt "
                    f"{'ortalamaya' if aggregation == 'ortalama' else 'toplama'} katılmadı."
                )

        codes = _AUTO_ORDER if frequency == "auto" else (frequency,)
        built = {code: self._build(events, _SPECS[code], aggregation) for code in codes}
        chosen, seasonal = self._choose(built)
        spec, data = _SPECS[chosen], built[chosen]
        if auto_measure and value_column is None and _is_regular(data.series):
            measure = _main_measure(frame)
            if measure is not None:
                result = self.analyze(frame, date_column, measure, frequency)
                result.summary.notes.insert(0, (
                    f"Kayıtlar düzenli aralıklarla tutulduğu için ({spec.locative} yaklaşık "
                    f"{decimal_tr(float(data.series.mean()), 0)} kayıt) kayıt sayısı bilgi taşımıyor; onun yerine "
                    f"“{result.summary.value_label}” incelendi. Başka bir ölçü Zaman Serisi sayfasında seçilebilir."
                ))
                return result
        if data.zero_share > MAX_ZERO_SHARE:
            notes.append(
                f"Seri seyrek: {spec.unit} dönemlerinin %{decimal_tr(data.zero_share * 100)} kadarında hiç kayıt yok; "
                "daha kaba bir frekans daha güvenilir sonuç verir."
            )
        return self._analyze_series(data, spec, seasonal, date_column, value_column, aggregation, notes)

    # -- Seri kurulumu --

    @staticmethod
    def _build(events: pd.DataFrame, spec: _Spec, aggregation: Aggregation | None = None) -> _Built:
        averaged = aggregation == "ortalama"
        if averaged:
            events = events.dropna(subset=["value"])
        keys = _period_start(events["date"], spec)
        # Ortalamada kapsam (seyrek, eksik kenar) değerin büyüklüğünden değil kayıt sayısından okunur.
        grouped = (
            keys.value_counts() if "value" not in events or averaged
            else events["value"].groupby(keys).sum(min_count=1).dropna()
        ).sort_index()
        if grouped.empty:
            raise ValueError("Zaman serisi için kullanılabilir tarih bulunamadı.")
        index = pd.date_range(grouped.index.min(), grouped.index.max(), freq=spec.pandas_freq)
        series = grouped.reindex(index, fill_value=0).astype(float)
        series.index.name = None

        start, end = 0, len(series)
        # Dönem başına tek tarih yazılmışsa (aylık özet tabloda her ayın 1'i) tarih dönemin etiketidir; kapsam ölçülmez.
        labelled = events["date"].dt.normalize().groupby(keys).nunique().median() <= 1
        if spec.code != "D" and len(series) > 2 and not labelled:
            # Her dönem kendi sınırlarıyla ölçülür: Şubat 28 gün, Ocak 31 gün.
            first, last = events["date"].min(), events["date"].max()
            step = to_offset(spec.pandas_freq)
            first_end, last_end = index[0] + step, index[-1] + step
            if (first_end - first) / (first_end - index[0]) < EDGE_COVERAGE:
                start += 1
            if (last - index[-1]) / (last_end - index[-1]) < EDGE_COVERAGE:
                end -= 1
        window = series.iloc[start:end]
        if window.min() >= 0 and (window > 0).any():
            threshold = SPARSE_RATIO * float(window[window > 0].median())
            segments = _active_segments((window >= threshold).to_numpy(), spec.min_dead_run)
            run_start, run_end = _pick_segment(segments, MIN_POINTS)
            start, end = start + run_start, start + run_end
        # Sağdan kesilme: veri dışa aktarımı dönemin ortasında yapıldıysa son dönemler eksik kayıtlıdır ve
        # sahte bir çöküş gibi görünür. Önceki dönemlerin medyanının yarısının altına düşen son birkaç dönem
        # (en fazla `max_censored`) veri kesimi sayılır; bu, okura ayrıca bildirilir.
        # Kıyas aynı mevsimsel fazla yapılır (cumartesi önceki cumartesilerle); böylece olağan hafta sonu
        # düşüşü kesim sanılmaz. Yeterli döngü yoksa yakın dönemlerin medyanı kullanılır.
        censored = 0
        if series.iloc[start:end].min() >= 0:
            while censored < spec.max_censored and end - start - 1 > spec.reference_window:
                position = end - 1
                same_phase = [
                    position - cycle * spec.season for cycle in range(1, 5) if position - cycle * spec.season >= start
                ]
                if len(same_phase) >= 2:
                    reference = float(series.iloc[same_phase].median())
                else:
                    reference = float(series.iloc[max(start, position - spec.reference_window):position].median())
                if not (reference > 0 and series.iloc[position] < CENSOR_RATIO * reference):
                    break
                end -= 1
                censored += 1
        final = series.iloc[start:end]
        gaps = int((~final.index.isin(grouped.index)).sum())
        empty_share = float((final == 0).mean()) if len(final) else 1.0
        if averaged:
            # Kaydı olmayan dönemin ortalaması 0 değildir; komşu dönemlerden doğrusal ara değer alınır.
            final = events["value"].groupby(keys).mean().reindex(final.index).astype(float).interpolate()
        return _Built(
            series=final,
            leading_removed=start,
            trailing_removed=len(series) - end - censored,
            censored=censored,
            gaps=gaps,
            zero_share=empty_share,
        )

    @staticmethod
    def _choose(built: dict[str, _Built]) -> tuple[FrequencyCode, bool]:
        """En kaba frekanstan başlar: önce mevsimsellik ölçülebilen yoğun seri, sonra yoğun, sonra herhangi biri."""
        def dense(code: str) -> bool:
            return built[code].zero_share <= MAX_ZERO_SHARE

        for code, data in built.items():
            if dense(code) and len(data.series) - _SPECS[code].horizon >= 2 * _SPECS[code].season:
                return code, True  # type: ignore[return-value]
        for require_dense in (True, False):
            for code, data in built.items():
                if (dense(code) or not require_dense) and len(data.series) >= MIN_POINTS:
                    return code, False  # type: ignore[return-value]
        longest = max(len(data.series) for data in built.values())
        raise ValueError(
            f"Zaman serisi analizi için en az {MIN_POINTS} dönem gerekir; seçilen frekansta yalnızca {longest} dönem var."
        )

    # -- Analiz --

    def _analyze_series(
        self, data: _Built, spec: _Spec, seasonal: bool, date_column: str,
        value_column: str | None, aggregation: Aggregation | None, notes: list[str],
    ) -> TimeSeriesResult:
        y = data.series
        n = len(y)
        period = spec.season if seasonal else None
        averaged = aggregation == "ortalama"
        value_label = measure_label(value_column, aggregation)

        if data.leading_removed or data.trailing_removed:
            notes.insert(0, (
                f"Analiz {format_period(y.index[0], spec.code)} – {format_period(y.index[-1], spec.code)} aralığını kapsıyor; "
                f"başta {data.leading_removed}, sonda {data.trailing_removed} {spec.unit} tam kapsanmadığı, seyrek olduğu "
                f"(tipik değerin %{decimal_tr(SPARSE_RATIO * 100, 0)}'undan az) veya güncel bölümden uzun bir kayıt "
                "boşluğuyla ayrıldığı için dışarıda bırakıldı."
            ))
        if data.censored:
            notes.append(
                f"Son {data.censored} {spec.unit}, önceki dönemlerin medyanının yarısının altına düştüğü için veri kesimi "
                "(dışa aktarım anında eksik kayıt) olarak değerlendirildi ve analiz dışı bırakıldı. Bu düşüş gerçekse "
                "tahmin iyimser kalır; kaynağı doğrulanmalı."
            )
        if data.gaps:
            notes.append(
                f"Hiç kaydı olmayan {data.gaps} {spec.unit} "
                + ("komşu dönemlerin arasına düşen değerle dolduruldu." if averaged else "0 olarak sayıldı.")
            )

        structure = decompose(y.to_numpy(), period)
        trend = pd.Series(structure.trend, index=y.index)
        seasonal_component = pd.Series(structure.seasonal, index=y.index) if structure.is_seasonal else None
        anomalies = self._anomalies(y, structure, spec, counts=value_column is None)

        horizon = spec.horizon
        min_train = 2 * period if period else _MIN_TRAIN_NON_SEASONAL
        folds = max(0, min(BACKTEST_FOLDS, (n - min_train) // horizon))
        model_errors: list[np.ndarray] = []
        baseline_errors: dict[str, list[np.ndarray]] = {}
        model_name = ""
        for fold in range(folds):
            cut = n - (folds - fold) * horizon
            train, test = y.iloc[:cut].to_numpy(), y.iloc[cut:cut + horizon].to_numpy()
            fitted, model_name = self._fit(train, period)
            model_errors.append(np.abs(fitted.forecast(horizon) - test))
            for name, values in self._baselines(train, period, horizon, spec).items():
                baseline_errors.setdefault(name, []).append(np.abs(values - test))

        final_fit, model_name = self._fit(y.to_numpy(), period)
        forecast_index = pd.date_range(y.index[-1], periods=horizon + 1, freq=spec.pandas_freq)[1:]
        mean = final_fit.forecast(horizon)
        lower, upper = final_fit.interval(horizon, INTERVAL)
        bounded = y.min() >= 0 and (not averaged or is_nonnegative_name(value_column))  # sıcaklık sıfırın altına inebilir
        if bounded and ((mean < 0).any() or (lower < 0).any()):
            mean, lower, upper = np.clip(mean, 0, None), np.clip(lower, 0, None), np.clip(upper, 0, None)
            notes.append("Negatif olamayan seride tahmin ve alt aralık sıfırda kesildi.")

        model_mae = float(np.concatenate(model_errors).mean()) if model_errors else None
        # Model, basit yöntemlerin en iyisiyle karşılaştırılır; zayıf bir rakibi geçmek başarı sayılmaz.
        averages = {name: float(np.concatenate(errors).mean()) for name, errors in baseline_errors.items()}
        baseline_name = min(averages, key=averages.__getitem__) if averages else (spec.baseline if period else _NAIVE)
        baseline_mae = averages.get(baseline_name)
        skill = None
        if model_mae is not None and baseline_mae is not None:
            skill = 1 - model_mae / baseline_mae if baseline_mae > 0 else (0.0 if model_mae == 0 else -1.0)
        beats = skill is not None and skill >= SKILL_THRESHOLD

        window = min(spec.level_window, max(1, n // 4))
        first_level, last_level = float(y.iloc[:window].mean()), float(y.iloc[-window:].mean())
        level_change = (last_level - first_level) / first_level if first_level > 0 else None

        summary = TimeSeriesSummary(
            date_column=date_column,
            value_column=value_column,
            aggregation=aggregation,
            value_label=value_label,
            frequency=spec.code,
            frequency_label=spec.label,
            period_unit=spec.unit,
            start=y.index[0].date().isoformat(),
            end=y.index[-1].date().isoformat(),
            periods=n,
            seasonal_period=period,
            seasonality_strength=None if structure.strength is None else round(structure.strength, 4),
            level_change=None if level_change is None else round(level_change, 4),
            model_name=model_name,
            baseline_name=baseline_name,
            horizon=horizon,
            backtest_folds=folds,
            model_mae=model_mae,
            baseline_mae=baseline_mae,
            skill=None if skill is None else round(skill, 4),
            beats_baseline=beats,
            forecast_total=float(mean.sum()),
            trend_text=self._trend_text(value_label, spec, window, first_level, last_level, level_change, averaged),
            seasonality_text=self._seasonality_text(spec, n, period, structure.strength, seasonal_component),
            verdict=self._verdict(spec, folds, horizon, baseline_name, model_mae, baseline_mae, skill, beats),
            forecast_text=(
                f"Önümüzdeki {horizon} {spec.unit} için beklenen "
                + (f"ortalama değer {_amount(float(mean.mean()))}" if averaged else
                   f"toplam {_amount(float(mean.sum()))} ({spec.locative} ortalama {_amount(float(mean.mean()))})")
                + f"; her {spec.unit} için "
                f"%{decimal_tr(INTERVAL * 100, 0)} tahmin aralığı grafikte gölgeli alanla gösterildi."
            ),
            notes=notes,
            anomalies=anomalies,
            forecast=[
                ForecastPoint(date=stamp.date().isoformat(), mean=round(m, 4), lower=round(lo, 4), upper=round(hi, 4))
                for stamp, m, lo, hi in zip(forecast_index, mean, lower, upper)
            ],
        )
        figure = self._forecast_figure(y, trend, forecast_index, mean, lower, upper, anomalies, spec, value_label)
        seasonal_figure = (
            self._seasonal_figure(seasonal_component, spec) if seasonal_component is not None else None
        )
        return TimeSeriesResult(summary=summary, forecast_figure=figure, seasonal_figure=seasonal_figure)

    @staticmethod
    def _anomalies(y: pd.Series, structure: Structure, spec: _Spec, counts: bool) -> list[TimeSeriesAnomaly]:
        if not structure.scale > 0:
            return []
        z = pd.Series(structure.residual / structure.scale, index=y.index)
        expected = pd.Series(y.to_numpy() - structure.residual, index=y.index)
        unusual = z.abs() >= ANOMALY_Z
        if counts:
            # Küçük sayımlar sağa çarpıktır: günde ortalama 5 kayıt varken 15 kayıt rastlantıyla da görülür. Karekök
            # ölçeğinde (Anscombe) sayımın standart sapması yaklaşık 1'dir; sapma orada da büyük olmalı.
            distance = 2 * (np.sqrt(y + 0.375) - np.sqrt(expected.clip(lower=0) + 0.375))
            unusual &= distance.abs() >= ANOMALY_Z
        flagged = z[unusual].abs().sort_values(ascending=False).head(MAX_ANOMALIES)
        return [
            TimeSeriesAnomaly(
                date=stamp.date().isoformat(),
                label=format_period(stamp, spec.code),
                observed=float(y[stamp]),
                expected=float(expected[stamp]),
                z=round(float(z[stamp]), 2),
                direction="yüksek" if z[stamp] > 0 else "düşük",
            )
            for stamp in flagged.index
        ]

    @staticmethod
    def _fit(values: np.ndarray, period: int | None) -> tuple[ETSFit, str]:
        """Aday ETS modellerinden AICc'si en düşük olanı seçer (yalnızca verilen eğitim verisiyle).

        Adaylar: sönümlü trend, doğrusal trend, trendsiz. Eğitim verisinde döngü rastgele dalgalanmadan ayırt
        edilemiyorsa mevsimsel bileşen kurulmaz. Kurulamayan aday loglanır ve atlanır; seçimin geriye dönük
        test penceresine bakmaması, değerlendirmeyi iyimser yapmaz.
        """
        if period and not decompose(values, period).is_seasonal:
            period = None
        season_text = f", {period} dönemlik mevsimsellik" if period else ""
        candidates = (
            ({"trend": True, "damped": True}, f"ETS (toplamsal, sönümlü trend{season_text})"),
            ({"trend": True, "damped": False}, f"ETS (toplamsal, doğrusal trend{season_text})"),
            ({"trend": False}, f"ETS (toplamsal, trendsiz{season_text})"),
        )
        best: tuple[float, ETSFit, str] | None = None
        last_error: Exception | None = None
        for options, name in candidates:
            try:
                fitted = fit_ets(values, period=period, **options)
            except (ValueError, np.linalg.LinAlgError) as exc:
                logger.warning("%s kurulamadı (%s: %s); bu aday atlandı.", name, type(exc).__name__, exc)
                last_error = exc
                continue
            score = fitted.aicc if np.isfinite(fitted.aicc) else fitted.aic
            if best is None or score < best[0]:
                best = (score, fitted, name)
        if best is None:
            raise ValueError(f"Zaman serisi modeli kurulamadı: {last_error}")
        return best[1], best[2]

    @staticmethod
    def _baselines(train: np.ndarray, period: int | None, horizon: int, spec: _Spec) -> dict[str, np.ndarray]:
        """Modelin geçmesi gereken basit tahminler; mevsimsel naif, döngüsü zayıf seride tek başına kolay rakiptir."""
        window = min(spec.level_window, len(train))
        simple = {
            _NAIVE: np.full(horizon, train[-1], dtype=float),
            f"son {window} {spec.genitive} ortalaması": np.full(horizon, train[-window:].mean(), dtype=float),
        }
        return {spec.baseline: np.resize(train[-period:], horizon), **simple} if period else simple

    # -- Metinler --

    @staticmethod
    def _trend_text(
        label: str, spec: _Spec, window: int, first: float, last: float, change: float | None, averaged: bool,
    ) -> str:
        base = (
            f"{label}, ilk {window} {spec.genitive} ortalamasında "
            f"{'' if averaged else spec.locative + ' '}{_amount(first)} iken "
            f"son {window} {spec.genitive} ortalamasında {_amount(last)}"
        )
        if change is None:
            return base + "."
        if abs(change) < 0.05:
            return f"{base}; seviye yatay seyretti ({percent_tr(change)} değişim)."
        return f"{base}; %{decimal_tr(abs(change) * 100)} {'arttı' if change > 0 else 'azaldı'}."

    @staticmethod
    def _seasonality_text(
        spec: _Spec, n: int, period: int | None, strength: float | None, seasonal: pd.Series | None
    ) -> str:
        if not period or strength is None:
            needed = 2 * spec.season + spec.horizon
            return (
                f"{spec.cycle} döngüyü ölçmek için en az {needed} {spec.unit} gerekir; seride {n} {spec.unit} var, "
                "mevsimsellik incelenmedi."
            )
        if seasonal is None:
            return (
                f"Belirgin bir {spec.cycle.lower()} döngü yok: {spec.slots} arasındaki fark rastgele dalgalanmadan "
                f"ayırt edilemiyor (mevsimsellik gücü {decimal_tr(strength, 2)})."
            )
        profile = TimeSeriesEngine._profile(seasonal, spec)
        word = "güçlü" if strength >= 0.6 else "orta düzeyde" if strength >= 0.3 else "zayıf ama rastgele değil"
        caution = (
            f" Yalnızca {decimal_tr(n / period)} döngü gözlendi; kalıcı olduğu yeni verilerle doğrulanmalı."
            if n / period < _MIN_CYCLES else ""
        )
        return (
            f"{spec.cycle} döngü {word} (mevsimsellik gücü {decimal_tr(strength, 2)}): en yoğun {spec.slot} "
            f"{profile.idxmax()} (ortalamadan {_signed(float(profile.max()))}), en sakin {spec.slot} "
            f"{profile.idxmin()} ({_signed(float(profile.min()))})." + caution
        )

    @staticmethod
    def _verdict(
        spec: _Spec, folds: int, horizon: int, baseline: str,
        model_mae: float | None, baseline_mae: float | None, skill: float | None, beats: bool,
    ) -> str:
        if not folds or model_mae is None or baseline_mae is None or skill is None:
            return "Geriye dönük test için dönem sayısı yetersiz; tahmin yalnızca kaba bir yön göstergesidir."
        test = f"{folds} × {horizon} {spec.label} geriye dönük testte"
        errors = f"ortalama mutlak hata: basit yöntem {_amount(baseline_mae)}, model {_amount(model_mae)}"
        rival = f"en iyi basit yöntemi, “{baseline}” tahminini,"
        if beats:
            return f"Model, {test} {rival} %{decimal_tr(skill * 100)} geçti ({errors})."
        return (
            f"Model, {test} {rival} anlamlı biçimde geçemedi ({errors}). "
            "Tahminler planlamada yalnızca kaba bir yön göstergesi olarak kullanılmalı."
        )

    # -- Grafikler --

    @staticmethod
    def _profile(seasonal: pd.Series, spec: _Spec) -> pd.Series:
        if spec.code == "D":
            keys = seasonal.index.dayofweek
            names = WEEKDAYS_TR
        else:
            keys = seasonal.index.month - 1
            names = MONTHS_TR
        profile = seasonal.groupby(keys).mean()
        profile.index = [names[int(key)] for key in profile.index]
        return profile

    @staticmethod
    def _forecast_figure(
        y: pd.Series, trend: pd.Series, forecast_index: pd.DatetimeIndex,
        mean: np.ndarray, lower: np.ndarray, upper: np.ndarray,
        anomalies: list[TimeSeriesAnomaly], spec: _Spec, value_label: str,
    ) -> go.Figure:
        figure = go.Figure()
        figure.add_trace(go.Scatter(x=y.index, y=y.to_numpy(), mode="lines", name="Gözlenen",
                                    line={"color": "#94a3b8", "width": 1}))
        figure.add_trace(go.Scatter(x=trend.index, y=trend.to_numpy(), mode="lines", name="Eğilim",
                                    line={"color": "#1d5fd1", "width": 2.5}))
        figure.add_trace(go.Scatter(x=forecast_index, y=lower, mode="lines", name="Alt sınır",
                                    line={"color": "#d97706", "width": 0}, showlegend=False, hoverinfo="skip"))
        figure.add_trace(go.Scatter(x=forecast_index, y=upper, mode="lines",
                                    name=f"%{decimal_tr(INTERVAL * 100, 0)} tahmin aralığı",
                                    line={"color": "#d97706", "width": 0}, fill="tonexty",
                                    fillcolor="rgba(217,119,6,0.22)"))
        figure.add_trace(go.Scatter(x=forecast_index, y=mean, mode="lines", name="Tahmin",
                                    line={"color": "#d97706", "width": 2.5, "dash": "dash"}))
        if anomalies:
            figure.add_trace(go.Scatter(
                x=[pd.Timestamp(item.date) for item in anomalies], y=[item.observed for item in anomalies],
                mode="markers", name="Olağan dışı", marker={"color": "#dc2626", "size": 9},
            ))
        figure.update_layout(
            title=f"{value_label}: {spec.label} seri ve {spec.horizon} {spec.unit} tahmin",
            xaxis_title="Tarih", yaxis_title=value_label, hovermode="x unified",
            legend={"orientation": "h", "y": -0.2},
        )
        # Plotly'nin varsayılan tarih etiketleri İngilizce ay adı basar ("Apr 2017"); sayısal Türkçe biçim kullanılır.
        figure.update_xaxes(tickformat="%m.%Y", hoverformat="%d.%m.%Y")
        return localize_figure(figure)

    @staticmethod
    def _seasonal_figure(seasonal: pd.Series, spec: _Spec) -> go.Figure:
        profile = TimeSeriesEngine._profile(seasonal, spec)
        title = "Haftanın günlerine göre ortalama etki" if spec.code == "D" else "Aylara göre ortalama etki"
        figure = go.Figure(go.Bar(
            x=list(profile.index), y=profile.to_numpy(), name="Mevsimsel etki",
            marker={"color": ["#1d5fd1" if value >= 0 else "#d97706" for value in profile.to_numpy()]},
        ))
        figure.update_layout(title=title, xaxis_title=spec.slot.capitalize(), yaxis_title="Ortalamadan sapma")
        return localize_figure(figure)
