"""Yerel sohbet ayrıştırıcısı: her soru için beklenen plan ve pandas ile bağımsız hesaplanan sonuç."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.chat import DataChatEngine, StructuredDataQuery
from core.demo_data import DEMO_FILENAME
from core.drift import prepare_for_comparison
from core.ingestion import read_local_csv
from tests.test_chat_sql_equivalence import _sql_rows


@pytest.fixture(scope="module")
def orders() -> pd.DataFrame:
    rng = np.random.default_rng(5)
    rows = 900
    frame = pd.DataFrame({
        "sipariş_no": [f"SP-{index:05d}" for index in range(rows)],
        "müşteri_no": rng.integers(17000, 17150, rows),
        "sipariş_tarihi": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, rows), unit="D"),
        "şehir": rng.choice(["İstanbul", "Ankara", "İzmir", "Van"], rows, p=[0.5, 0.25, 0.2, 0.05]),
        "kanal": rng.choice(["Mobil Uygulama", "Web", "Mağaza"], rows),
        "sipariş_durumu": rng.choice(["Teslim edildi", "İptal"], rows, p=[0.9, 0.1]),
        "adet": rng.integers(1, 7, rows),
        "tutar": np.round(rng.gamma(2.0, 600, rows), 2),
        "değerlendirme_puanı": rng.integers(1, 6, rows),
        "iade_edildi": rng.choice(["Evet", "Hayır", None], rows, p=[0.1, 0.8, 0.1]),
    })
    return frame


def _ask(frame: pd.DataFrame, question: str) -> tuple[pd.DataFrame, str, StructuredDataQuery]:
    table, summary, _, query = DataChatEngine().answer(frame, question)
    return table, summary, query


def _value(frame: pd.DataFrame, question: str) -> float:
    table, _, query = _ask(frame, question)
    assert query.group_col is None and len(table) == 1
    return table["Değer"].iloc[0]


# --- Koşullar: her biri önceden sessizce yok sayılıyor ya da ters uygulanıyordu --------------------

@pytest.mark.parametrize(("question", "keep"), [
    ("İstanbul hariç ortalama tutar", lambda f: f["şehir"] != "İstanbul"),
    ("İstanbul dışında ortalama tutar", lambda f: f["şehir"] != "İstanbul"),
    ("İstanbul ve Ankara hariç ortalama tutar", lambda f: ~f["şehir"].isin(["İstanbul", "Ankara"])),
    ("istanbul icin ortalama tutar", lambda f: f["şehir"] == "İstanbul"),
    ("Van için ortalama tutar", lambda f: f["şehir"] == "Van"),
    ("2025'ten önce ortalama tutar", lambda f: f["sipariş_tarihi"] < "2025-01-01"),
    ("2025 öncesi ortalama tutar", lambda f: f["sipariş_tarihi"] < "2025-01-01"),
    ("2024'ten sonra ortalama tutar", lambda f: f["sipariş_tarihi"] >= "2025-01-01"),
    ("2024 yılından sonra ortalama tutar", lambda f: f["sipariş_tarihi"] >= "2025-01-01"),
    ("Mart 2025'ten itibaren ortalama tutar", lambda f: f["sipariş_tarihi"] >= "2025-03-01"),
    ("15.03.2025 sonrası ortalama tutar", lambda f: f["sipariş_tarihi"] >= "2025-03-16"),
    ("Kasım 2024 ile Ocak 2025 arasında ortalama tutar",
     lambda f: f["sipariş_tarihi"].between("2024-11-01", "2025-01-31")),
    ("1000 TL üzeri siparişlerin ortalama tutarı", lambda f: f["tutar"] > 1000),
    ("2000 TL üzeri siparişlerin ortalama tutarı", lambda f: f["tutar"] > 2000),  # 2000 yıl sanılmaz
    ("1.500,50 TL ve altı siparişlerin ortalama tutarı", lambda f: f["tutar"] <= 1500.5),
    ("tutarı 500 ile 1000 arasında olanların ortalama tutarı", lambda f: f["tutar"].between(500, 1000)),
    ("3 adetten fazla siparişlerin ortalama tutarı", lambda f: f["adet"] > 3),
    ("puanı 3'ten düşük siparişlerin ortalama tutarı", lambda f: f["değerlendirme_puanı"] < 3),
    ("adedi 3 olan siparişlerin ortalama tutarı", lambda f: f["adet"] == 3),
    ("iade edilen siparişlerin ortalama tutarı", lambda f: f["iade_edildi"] == "Evet"),
    ("iade edilmeyen siparişlerin ortalama tutarı", lambda f: f["iade_edildi"] == "Hayır"),
    ("İstanbul'da 2025'te 3 adetten fazla siparişlerin ortalama tutarı",
     lambda f: (f["şehir"] == "İstanbul") & (f["sipariş_tarihi"].dt.year == 2025) & (f["adet"] > 3)),
])
def test_conditions_select_the_right_rows(orders: pd.DataFrame, question: str, keep) -> None:
    assert _value(orders, question) == pytest.approx(orders.loc[keep(orders), "tutar"].mean())


def test_last_months_are_relative_to_the_data(orders: pd.DataFrame) -> None:
    last = orders["sipariş_tarihi"].max()
    start = last + pd.Timedelta(days=1) - pd.DateOffset(months=3)
    assert _value(orders, "son 3 ay toplam tutar") == pytest.approx(
        orders.loc[orders["sipariş_tarihi"] >= start, "tutar"].sum()
    )


def test_listed_values_are_all_compared_even_short_ones(orders: pd.DataFrame) -> None:
    table, _, _ = _ask(orders, "mobil uygulama ve web için ortalama tutar")
    expected = orders[orders["kanal"] != "Mağaza"].groupby("kanal")["tutar"].mean()
    assert dict(zip(table["kanal"], table["Değer"])) == pytest.approx(expected.to_dict())


def test_spelling_variants_of_one_value_give_one_answer(orders: pd.DataFrame) -> None:
    frame = orders.assign(şehir=orders["şehir"].where(orders.index % 9 != 0, orders["şehir"].str.replace("İ", "i").str.lower()))
    assert _value(frame, "İstanbul için ortalama tutar") == pytest.approx(
        orders.loc[orders["şehir"] == "İstanbul", "tutar"].mean()
    )


# --- Ölçü, grup ve sıralama ----------------------------------------------------------------------

@pytest.mark.parametrize("question", [
    "En çok ciro yapan 3 şehir", "Toplam tutara göre en yüksek 3 şehir", "en yüksek toplam tutar hangi 3 şehirde",
])
def test_top_groups_are_totals_not_single_rows(orders: pd.DataFrame, question: str) -> None:
    table, _, query = _ask(orders, question)
    expected = orders.groupby("şehir")["tutar"].sum().sort_values(ascending=False).head(3)
    assert query.limit == 3 and table["şehir"].tolist() == expected.index.tolist()
    assert table["Değer"].tolist() == pytest.approx(expected.tolist())


def test_lowest_average_is_sorted_ascending(orders: pd.DataFrame) -> None:
    table, _, query = _ask(orders, "En düşük ortalama tutar hangi kanalda?")
    expected = orders.groupby("kanal")["tutar"].mean().sort_values()
    assert query.ascending and table["kanal"].tolist() == expected.index.tolist()


def test_top_customers_use_spending(orders: pd.DataFrame) -> None:
    table, summary, _ = _ask(orders, "en çok harcayan 5 müşteri")
    expected = orders.groupby("müşteri_no")["tutar"].sum().nlargest(5)
    assert table["müşteri_no"].tolist() == expected.index.tolist()
    assert "150 grubun ilk 5 tanesi" in summary  # kesilen liste söylenir


def test_highest_rating_uses_the_mean(orders: pd.DataFrame) -> None:
    _, summary, query = _ask(orders, "en yüksek puanlı şehir hangisi")
    assert (query.agg_func, query.target_col) == ("mean", "değerlendirme_puanı") and "ortalama" in summary


def test_numeric_column_can_be_the_group(orders: pd.DataFrame) -> None:
    table, _, _ = _ask(orders, "adede göre ortalama tutar")
    assert dict(zip(table["adet"], table["Değer"])) == pytest.approx(orders.groupby("adet")["tutar"].mean().to_dict())


@pytest.mark.parametrize(("question", "column"), [
    ("Kaç müşteri var?", "müşteri_no"), ("müşteri sayısı nedir", "müşteri_no"), ("kaç farklı şehir var", "şehir"),
])
def test_counts_distinct_entities(orders: pd.DataFrame, question: str, column: str) -> None:
    assert _value(orders, question) == orders[column].nunique()


def test_order_count_and_missing_key_note(orders: pd.DataFrame) -> None:
    assert _value(orders, "kaç sipariş var") == len(orders)
    _, summary, _ = _ask(orders.drop(columns="müşteri_no"), "kaç müşteri var")
    assert "numarası taşıyan bir sütun olmadığı için kayıtlar sayıldı" in summary


@pytest.mark.parametrize(("question", "column", "value"), [
    ("Şehirlere göre iade oranı", "iade_edildi", "Evet"), ("şehirlere göre iptal oranı", "sipariş_durumu", "İptal"),
])
def test_rates_by_group(orders: pd.DataFrame, question: str, column: str, value: str) -> None:
    table, summary, query = _ask(orders, question)
    known = orders.dropna(subset=[column])
    expected = (known[column] == value).groupby(known["şehir"]).mean() * 100
    assert query.agg_func == "share" and f"“{column} = {value}” oranı" in summary
    assert dict(zip(table["şehir"], table["Oran (%)"])) == pytest.approx(expected.to_dict())


def test_named_rate_column_is_a_plain_measure() -> None:
    frame = pd.DataFrame({"kanal": ["a kanalı", "b kanalı"] * 10, "indirim_oranı": [0.1, 0.3] * 10, "tutar": range(20)})
    assert _value(frame, "ortalama indirim oranı") == pytest.approx(0.2)


def test_measure_distribution_is_a_histogram(orders: pd.DataFrame) -> None:
    _, _, query = _ask(orders, "tutar dağılımı")
    assert (query.operation, query.target_col) == ("histogram", "tutar")


# --- Anlaşılmayan soru yanlış cevap yerine açıklama alır --------------------------------------------

@pytest.mark.parametrize(("question", "message"), [
    ("Hava durumu nasıl olacak?", "bulunamadı. Sorabileceğiniz sütunlar"),
    ("ortalamanın üzerindeki tutarlar", "koşulu anlaşılamadı"),
    ("geçen yıl toplam tutar", "belirsiz"),
    ("Kasım ayında toplam tutar", "yılı da yazın"),
    ("memnuniyet oranı nedir", "hesaplanamadı"),
    ("en yüksek ortalama tutar", "Hangi gruplar"),
])
def test_unclear_questions_are_refused(orders: pd.DataFrame, question: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _ask(orders, question)


def test_number_condition_without_column_is_refused() -> None:
    frame = pd.DataFrame({"boy": range(30), "kilo": range(30)})
    with pytest.raises(ValueError, match="hangi sütuna ait"):
        _ask(frame, "20'den büyük kaç kayıt var")
    with pytest.raises(ValueError, match="tarih sütunu yok"):
        _ask(frame, "2024'te ortalama boy")


def test_guessed_measure_is_declared(orders: pd.DataFrame) -> None:
    _, summary, query = _ask(orders, "şehirlere göre ortalama")
    assert query.target_col == "tutar" and "Ölçü belirtilmediği için “tutar” kullanıldı" in summary


def test_upper_case_turkish_headers_are_found() -> None:
    frame = pd.DataFrame({"ŞEHİR": ["Aydın", "Iğdır"] * 5, "AĞIRLIK": range(10)})
    table, _, query = _ask(frame, "şehirlere göre ortalama ağırlık")
    assert (query.group_col, query.target_col) == ("ŞEHİR", "AĞIRLIK") and len(table) == 2


def test_short_column_name_is_not_found_inside_words() -> None:
    frame = pd.DataFrame({"il": ["Ankara", "İzmir"] * 5, "satış": range(10)})
    _, _, query = _ask(frame, "ilk 3 satış ile ilgili en yüksek satış")
    assert query.operation == "top_n" and query.target_col == "satış"


@pytest.mark.parametrize("question", [
    "Şehirlere göre iade oranı", "Şehirlere göre müşteri sayısı", "iade oranı", "Kaç müşteri var?",
    "En düşük ortalama tutar hangi kanalda?", "En çok ciro yapan 3 şehir", "İstanbul hariç en düşük 5 tutar", "kaç kayıt var",
])
def test_shown_sql_gives_the_same_answer(orders: pd.DataFrame, question: str) -> None:
    engine = DataChatEngine()
    table, _, _, query = engine.answer(orders, question)
    rows = _sql_rows(orders.assign(sipariş_tarihi=orders["sipariş_tarihi"].astype(str)), engine.explain(orders, query).sql)
    values = table.iloc[:, -1].tolist()
    assert [row[-1] for row in rows] == pytest.approx(values)
    if query.group_col:
        assert [row[0] for row in rows] == table.iloc[:, 0].tolist()


def test_shown_pandas_gives_the_same_answer(orders: pd.DataFrame) -> None:
    engine = DataChatEngine()
    for question in ("Şehirlere göre iade oranı", "2025'te aylık müşteri sayısı", "İstanbul hariç aylık iade oranı",
                     "kaç kayıt var", "en çok sipariş veren 2 şehir"):
        table, _, _, query = engine.answer(orders, question)
        scope = {"veri": orders, "pd": pd}
        exec(engine.explain(orders, query).pandas, scope)  # yalnızca testte: gösterilen kodun doğruluğu
        shown = scope["sonuc"]
        assert (shown.tolist() if hasattr(shown, "tolist") else [shown]) == pytest.approx(table.iloc[:, -1].tolist())


def test_question_does_not_change_the_frame(orders: pd.DataFrame) -> None:
    before = orders.copy(deep=True)
    _ask(orders, "Şehirlere göre iade oranı")
    pd.testing.assert_frame_equal(orders, before)


def test_example_questions_on_screen_work_on_the_demo_data() -> None:
    """Regresyon: ekrandaki "2018'de aylık sipariş sayısı" örneği demo veride (2024–2025) hata veriyordu."""
    root = Path(__file__).resolve().parent.parent
    page = (root / "views" / "genel_bakis.py").read_text(encoding="utf-8")
    hint = page.split("Koşul ve zaman kırılımı da sorulabilir", 1)[1].split("\n)", 1)[0]
    questions = re.findall("“([^”]+)”", hint)
    assert len(questions) >= 3
    demo = prepare_for_comparison(read_local_csv(root / "data" / DEMO_FILENAME))
    for question in questions:
        table, *_ = DataChatEngine("").answer(demo, question)
        assert not table.empty, question
