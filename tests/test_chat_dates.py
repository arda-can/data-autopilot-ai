"""Sohbette tarih hesapları: süre, hafta sonu/içi, haftanın günleri ve dönem başına ortalama.

Beklenen değerler sorudan bağımsız olarak pandas ile hesaplanır.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from core.chat import DataChatEngine, QueryFilter, StructuredDataQuery


@pytest.fixture(scope="module")
def deliveries() -> pd.DataFrame:
    """Bilinçli tuzaklar: kayıtsız günler, mükerrer sipariş numarası, son aylarda boş teslim tarihi, tek ters tarih."""
    rng = np.random.default_rng(8)
    rows = 400
    ordered = pd.Timestamp("2025-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 300, rows)), unit="D")
    frame = pd.DataFrame({
        "sipariş_no": [f"SP-{index:05d}" for index in range(rows)],
        "müşteri_no": [f"MUS-{value:04d}" for value in rng.integers(1, 90, rows)],
        "sipariş_tarihi": ordered,
        "tahmini_teslim_tarihi": ordered + pd.to_timedelta(rng.integers(3, 6, rows), unit="D"),
        "teslim_tarihi": ordered + pd.to_timedelta(rng.integers(1, 9, rows), unit="D") + pd.Timedelta(hours=5),
        "şehir": rng.choice(["Ankara", "İzmir", "Bursa"], rows),
        "tutar": np.round(rng.gamma(2.0, 300, rows), 2),
        "değerlendirme_puanı": rng.integers(1, 6, rows),
        "iade_edildi": rng.choice(["Evet", "Hayır"], rows, p=[0.2, 0.8]),
    })
    frame.loc[frame.index[1], "sipariş_no"] = frame.loc[frame.index[0], "sipariş_no"]
    # Son siparişler teslim edilmemiş: teslim tarihinin ortancası sipariş tarihininkinden küçük kalır.
    frame.loc[frame.index[150:], "teslim_tarihi"] = pd.NaT
    frame.loc[frame.index[5], "teslim_tarihi"] = frame.loc[frame.index[5], "sipariş_tarihi"] - pd.Timedelta(days=2)
    return frame


def _ask(frame: pd.DataFrame, question: str) -> tuple[pd.DataFrame, str, StructuredDataQuery]:
    table, summary, _, query = DataChatEngine().answer(frame, question)
    return table, summary, query


def _value(frame: pd.DataFrame, question: str) -> float:
    table, _, query = _ask(frame, question)
    assert query.group_col is None and len(table) == 1
    return table["Değer"].iloc[0]


def _days(frame: pd.DataFrame, end: str = "teslim_tarihi", start: str = "sipariş_tarihi") -> pd.Series:
    return (frame[end].dt.normalize() - frame[start].dt.normalize()).dt.days


# --- Süre -----------------------------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "ortalama teslim süresi", "ortalama teslim süresi kaç gün", "siparişler ortalama kaç günde teslim ediliyor",
    "teslimat ortalama kaç gün", "teslimat kaç gün sürüyor",
])
def test_delivery_time_is_the_mean_day_difference(deliveries: pd.DataFrame, question: str) -> None:
    assert deliveries["teslim_tarihi"].median() < deliveries["sipariş_tarihi"].median()  # sıra ortancadan okunamaz
    assert _value(deliveries, question) == pytest.approx(_days(deliveries).mean())


def test_the_two_dates_and_reversed_records_are_declared(deliveries: pd.DataFrame) -> None:
    _, summary, query = _ask(deliveries, "ortalama teslim süresi")
    assert (query.since_col, query.target_col) == ("sipariş_tarihi", "teslim_tarihi")
    assert "“sipariş_tarihi” tarihinden “teslim_tarihi” tarihine" in summary and " gün." in summary
    assert f"{int((_days(deliveries) < 0).sum())} kayıtta “teslim_tarihi” daha erken" in summary


@pytest.mark.parametrize(("question", "expected"), [
    ("en uzun teslim süresi", lambda d: _days(d).max()), ("en kısa teslim süresi", lambda d: _days(d).min()),
    ("medyan teslim süresi", lambda d: _days(d).median()),
    ("tahmini teslim süresi ortalama kaç gün", lambda d: _days(d, "tahmini_teslim_tarihi").mean()),
    ("Ankara'da ortalama teslim süresi", lambda d: _days(d[d["şehir"] == "Ankara"]).mean()),
    ("iade edilen siparişlerde ortalama teslim süresi", lambda d: _days(d[d["iade_edildi"] == "Evet"]).mean()),
])
def test_other_durations(deliveries: pd.DataFrame, question: str, expected) -> None:
    assert _value(deliveries, question) == pytest.approx(expected(deliveries))


def test_duration_by_group_and_by_month(deliveries: pd.DataFrame) -> None:
    table, summary, _ = _ask(deliveries, "teslim süresi en uzun 2 şehir")
    expected = _days(deliveries).groupby(deliveries["şehir"]).mean().sort_values(ascending=False).head(2)
    assert dict(zip(table["şehir"], table["Süre (gün)"])) == pytest.approx(expected.to_dict())
    assert "Ölçü belirtilmediği" not in summary
    table, _, _ = _ask(deliveries, "aylara göre ortalama teslim süresi")
    monthly = _days(deliveries).groupby(deliveries["sipariş_tarihi"].dt.to_period("M")).mean()
    assert table["Süre (gün)"].tolist() == pytest.approx(monthly.tolist(), nan_ok=True)


def test_birth_date_is_never_the_silent_start() -> None:
    frame = pd.DataFrame({
        "doğum_tarihi": pd.date_range("1960-01-01", periods=60, freq="200D"),
        "yatış_tarihi": pd.date_range("2025-01-01", periods=60, freq="D"),
        "taburcu_tarihi": pd.date_range("2025-01-01", periods=60, freq="D") + pd.to_timedelta(np.arange(60) % 7, unit="D"),
    })
    _, _, query = _ask(frame, "taburcu süresi ortalama kaç gün")
    assert (query.since_col, query.target_col) == ("yatış_tarihi", "taburcu_tarihi")


def test_english_date_columns_are_found_from_turkish_questions() -> None:
    ordered = pd.Series(pd.date_range("2025-01-01", periods=50, freq="D"))
    frame = pd.DataFrame({
        "order_purchase_timestamp": ordered, "order_approved_at": ordered + pd.Timedelta(days=1),
        "order_delivered_customer_date": ordered + pd.Timedelta(days=9), "price": np.arange(50.0),
    })
    assert _value(frame, "order_purchase_timestamp ile order_delivered_customer_date arasında ortalama kaç gün var") == 9


@pytest.mark.parametrize(("question", "message"), [
    ("ortalama gecikme süresi", "hangi iki tarihin"), ("siparişler kaç iş gününde teslim ediliyor", "İş günü hesabı desteklenmiyor"),
    ("kaç saatte teslim ediliyor", "yalnızca gün olarak"), ("kaç gün teslimat yapıldı", "hesaplanamadı"),
    ("kaç günde bir teslimat yapılıyor", "hesaplanamadı"), ("teslim süresi dağılımı", "bu hesap desteklenmiyor"),
    ("şehirlere göre aylık teslim süresi", "birlikte gösterilemiyor"),
])
def test_unclear_durations_are_refused(deliveries: pd.DataFrame, question: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _ask(deliveries, question)


def test_duration_needs_two_dates(deliveries: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="iki tarih sütunu gerekir, veride 1 tane var"):
        _ask(deliveries.drop(columns=["teslim_tarihi", "tahmini_teslim_tarihi"]), "ortalama teslim süresi")


# --- Hafta sonu, hafta içi, haftanın günleri --------------------------------------------------------

@pytest.mark.parametrize(("question", "expected"), [
    ("hafta sonu verilen sipariş sayısı", lambda d, w: d.loc[w, "sipariş_no"].nunique()),
    ("hafta içi ciro", lambda d, w: d.loc[~w, "tutar"].sum()),
    ("hafta sonu hariç toplam tutar", lambda d, w: d.loc[~w, "tutar"].sum()),
    ("Ankara'da hafta sonu ortalama tutar", lambda d, w: d.loc[w & (d["şehir"] == "Ankara"), "tutar"].mean()),
])
def test_weekend_and_workday_filters(deliveries: pd.DataFrame, question: str, expected) -> None:
    weekend = deliveries["sipariş_tarihi"].dt.day_name().isin(["Saturday", "Sunday"])
    assert _value(deliveries, question) == pytest.approx(expected(deliveries, weekend))


def test_weekend_and_workday_together_are_not_mixed(deliveries: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="haftanın günlerine göre"):
        _ask(deliveries, "hafta sonu ve hafta içi toplam tutar")
    with pytest.raises(ValueError, match="veride tarih sütunu yok"):
        _ask(deliveries[["şehir", "tutar"]], "hafta sonu toplam tutar")


def test_days_of_the_week_are_in_calendar_order(deliveries: pd.DataFrame) -> None:
    table, summary, query = _ask(deliveries, "haftanın günlerine göre toplam tutar")
    totals = deliveries.groupby(deliveries["sipariş_tarihi"].dt.dayofweek)["tutar"].sum()
    assert query.time_grain == "weekday"
    assert table["Dönem"].tolist() == ["Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar"]
    assert table["Değer"].tolist() == pytest.approx(totals.tolist())
    assert f"En yüksek: {table['Dönem'][int(totals.idxmax())]}" in summary


# --- Dönem başına ortalama ---------------------------------------------------------------------------

@pytest.mark.parametrize("question", ["günlük ortalama sipariş sayısı", "günde ortalama kaç sipariş"])
def test_daily_average_counts_days_without_orders(deliveries: pd.DataFrame, question: str) -> None:
    dates = deliveries["sipariş_tarihi"]
    calendar = pd.date_range(dates.min(), dates.max())
    daily = deliveries.groupby("sipariş_tarihi")["sipariş_no"].nunique().reindex(calendar, fill_value=0)
    assert (daily == 0).any()
    assert _value(deliveries, question) == pytest.approx(daily.mean())
    assert "kaydı olmayanlar dahil" in _ask(deliveries, question)[1]


def test_average_customers_per_month_counts_each_month_separately(deliveries: pd.DataFrame) -> None:
    monthly = deliveries.groupby(deliveries["sipariş_tarihi"].dt.to_period("M"))["müşteri_no"].nunique()
    assert _value(deliveries, "aylık ortalama müşteri sayısı") == pytest.approx(monthly.mean())
    assert monthly.mean() != pytest.approx(deliveries["müşteri_no"].nunique() / len(monthly))


@pytest.mark.parametrize("question", ["günlük ortalama ciro", "günde ortalama ciro"])
def test_average_revenue_per_day_is_not_the_average_order(deliveries: pd.DataFrame, question: str) -> None:
    dates = deliveries["sipariş_tarihi"]
    days = (dates.max() - dates.min()).days + 1
    assert _value(deliveries, question) == pytest.approx(deliveries["tutar"].sum() / days)


def test_period_average_with_conditions(deliveries: pd.DataFrame) -> None:
    dates = deliveries["sipariş_tarihi"]
    calendar = pd.Series(pd.date_range(dates.min(), dates.max()))
    # Şehir koşulu gün sayısını azaltmaz; hafta sonu koşulu yalnızca hafta sonu günlerine böler.
    ankara = deliveries[deliveries["şehir"] == "Ankara"]
    assert _value(deliveries, "Ankara'da günlük ortalama sipariş sayısı") == pytest.approx(
        ankara.groupby("sipariş_tarihi")["sipariş_no"].nunique().sum() / len(calendar))
    weekend = deliveries[dates.dt.dayofweek >= 5]
    span = pd.Series(pd.date_range(weekend["sipariş_tarihi"].min(), weekend["sipariş_tarihi"].max()))
    assert _value(deliveries, "hafta sonu günde ortalama kaç sipariş") == pytest.approx(
        weekend.groupby("sipariş_tarihi")["sipariş_no"].nunique().sum() / int((span.dt.dayofweek >= 5).sum()))


def test_records_without_a_date_are_left_out_and_reported(deliveries: pd.DataFrame) -> None:
    frame = deliveries.drop(columns="sipariş_no")
    frame.loc[frame.index[10:20], "sipariş_tarihi"] = pd.NaT
    dates = frame["sipariş_tarihi"].dropna()
    table, summary, _ = _ask(frame, "günlük ortalama kayıt sayısı")
    assert table["Değer"].iloc[0] == pytest.approx(len(dates) / ((dates.max() - dates.min()).days + 1))
    assert "tarihi boş 10 kayıt hesaba girmedi" in summary


@pytest.mark.parametrize("question", [
    "şehirlere göre günlük ortalama sipariş sayısı", "günde ortalama değerlendirme puanı", "günde ortalama teslim süresi",
])
def test_unsupported_period_averages_are_refused(deliveries: pd.DataFrame, question: str) -> None:
    with pytest.raises(ValueError):
        _ask(deliveries, question)


# --- Ciro ve oran --------------------------------------------------------------------------------------

def test_revenue_alone_is_a_total(deliveries: pd.DataFrame) -> None:
    assert _value(deliveries, "Ankara cirosu") == pytest.approx(
        deliveries.loc[deliveries["şehir"] == "Ankara", "tutar"].sum())


@pytest.mark.parametrize("question", [
    "siparişlerin yüzde kaçı iade edildi", "iade edilen siparişlerin oranı", "iade edilen siparişlerin yüzdesi",
])
def test_share_of_orders(deliveries: pd.DataFrame, question: str) -> None:
    assert _value(deliveries, question) == pytest.approx((deliveries["iade_edildi"] == "Evet").mean() * 100)


def test_share_of_orders_with_a_condition(deliveries: pd.DataFrame) -> None:
    ankara = deliveries[deliveries["şehir"] == "Ankara"]
    assert _value(deliveries, "Ankara'da siparişlerin yüzde kaçı iade edildi") == pytest.approx(
        (ankara["iade_edildi"] == "Evet").mean() * 100)
    assert _value(deliveries, "siparişlerin yüzde kaçı Ankara'dan") == pytest.approx(len(ankara) / len(deliveries) * 100)
    with pytest.raises(ValueError, match="müşterilerin yüzde"):  # kayıt oranı, müşteri oranı diye sunulmaz
        _ask(deliveries, "müşterilerin yüzde kaçı iade etti")


# --- Gösterilen kod ve LLM planı doğrulaması ------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "ortalama teslim süresi", "medyan teslim süresi", "şehirlere göre ortalama teslim süresi", "aylara göre ortalama teslim süresi",
    "hafta sonu toplam tutar", "haftanın günlerine göre toplam tutar", "günlük ortalama sipariş sayısı",
    "hafta içi günlük ortalama ciro", "haftanın günlerine göre kayıt sayısı", "Ankara'da aylık ortalama müşteri sayısı",
])
def test_shown_pandas_gives_the_same_answer(deliveries: pd.DataFrame, question: str) -> None:
    engine = DataChatEngine()
    table, _, _, query = engine.answer(deliveries, question)
    scope: dict = {"veri": deliveries, "pd": pd}
    exec(engine.explain(deliveries, query).pandas, scope)  # yalnızca testte: gösterilen kodun doğruluğu
    shown = scope["sonuc"]
    values = shown.tolist() if isinstance(shown, pd.Series) else [shown]
    assert values == pytest.approx(table.iloc[:, -1].tolist(), nan_ok=True)


def test_shown_sql_has_the_date_expressions(deliveries: pd.DataFrame) -> None:
    def sql(question: str) -> str:
        engine = DataChatEngine()
        return engine.explain(deliveries, engine.answer(deliveries, question)[3]).sql

    assert 'AVG(CAST("teslim_tarihi" AS DATE) - CAST("sipariş_tarihi" AS DATE))' in sql("ortalama teslim süresi")
    assert 'EXTRACT(ISODOW FROM "sipariş_tarihi") >= 6' in sql("hafta sonu toplam tutar")
    assert 'GROUP BY donem' in sql("haftanın günlerine göre toplam tutar")
    assert "GENERATE_SERIES" in sql("günlük ortalama sipariş sayısı")


@pytest.mark.parametrize("fields", [
    {"operation": "groupby_agg", "target_col": "teslim_tarihi", "since_col": "tutar"},
    {"operation": "groupby_agg", "target_col": "teslim_tarihi", "since_col": "teslim_tarihi"},
    {"operation": "groupby_agg", "target_col": "teslim_tarihi", "since_col": "sipariş_tarihi", "agg_func": "nunique"},
    {"operation": "groupby_agg", "agg_func": "count", "per_grain": "day"},
    {"operation": "groupby_agg", "agg_func": "mean", "target_col": "tutar", "time_col": "sipariş_tarihi", "per_grain": "day"},
    {"operation": "groupby_agg", "agg_func": "count", "filters": [QueryFilter(column="tutar", operator="weekend")]},
])
def test_invalid_plans_from_the_llm_are_refused(deliveries: pd.DataFrame, fields: dict) -> None:
    query = StructuredDataQuery(explanation="x", **fields)
    with pytest.raises(ValueError, match=re.compile("tarih|sayım|Süre yalnızca")):
        DataChatEngine()._validate_columns(query, deliveries)
