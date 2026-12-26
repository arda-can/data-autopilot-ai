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


# --- İkinci inceleme turu: bu soruların hepsi yanlış ama inandırıcı bir sayı veriyordu ---------------

@pytest.fixture(scope="module")
def sales() -> pd.DataFrame:
    """Boş puanlı, indirimli, deney gruplu ve adaş müşterili sipariş tablosu."""
    rng = np.random.default_rng(11)
    rows = 800
    customer = rng.integers(0, 120, rows)
    score = rng.integers(1, 6, rows).astype(float)
    score[rng.random(rows) < 0.25] = np.nan
    return pd.DataFrame({
        "sipariş_no": [f"SP-{index:05d}" for index in range(rows)],
        "müşteri_no": [f"MUS-{number:04d}" for number in customer],
        "müşteri_adı": [f"{'Ayşe' if number % 2 else 'Mehmet'} {'Yılmaz Kaya Demir Çelik'.split()[number % 4]}" + chr(97 + number % 26) * 2
                        for number in customer],
        "eposta": [f"kisi{number}@ornek.com" for number in customer],
        "sipariş_tarihi": pd.Timestamp("2024-01-01") + pd.to_timedelta(rng.integers(0, 730, rows), unit="D"),
        "şehir": rng.choice(["İstanbul", "Ankara", "İzmir"], rows, p=[0.5, 0.3, 0.2]),
        "kanal": rng.choice(["Mobil Uygulama", "Web", "Mağaza"], rows),
        "ödeme_tipi": rng.choice(["Kredi Kartı", "Havale/EFT"], rows),
        "kategori": rng.choice(["Kitap", "Elektronik", "Giyim"], rows),
        "sipariş_durumu": rng.choice(["Teslim edildi", "İptal", "Kargoda"], rows, p=[0.8, 0.1, 0.1]),
        "adet": rng.integers(1, 7, rows),
        "birim_fiyat": np.round(rng.gamma(2.0, 200, rows), 2),
        "indirim_oranı": rng.choice([0.0, 0.05, 0.15, 0.3], rows, p=[0.5, 0.2, 0.2, 0.1]),
        "tutar": np.round(rng.gamma(2.0, 600, rows), 2),
        "değerlendirme_puanı": score,
        "iade_edildi": rng.choice(["Evet", "Hayır"], rows, p=[0.15, 0.85]),
        "deney_grubu": rng.choice(["A", "B"], rows),
    })


@pytest.mark.parametrize(("question", "keep"), [
    # Olumsuz çekim: önceden tam tersini, iptal edilenleri hesaplıyordu.
    ("iptal edilmeyen siparişlerin ortalama tutarı", lambda f: f["sipariş_durumu"] != "İptal"),
    ("teslim edilmeyen siparişlerin ortalama tutarı", lambda f: f["sipariş_durumu"] != "Teslim edildi"),
    ("teslim edilen siparişlerin ortalama tutarı", lambda f: f["sipariş_durumu"] == "Teslim edildi"),
    ("iade olmayan siparişlerin ortalama tutarı", lambda f: f["iade_edildi"] == "Hayır"),
    # Boş ve dolu alanlar
    ("puanı olmayan siparişlerin ortalama tutarı", lambda f: f["değerlendirme_puanı"].isna()),
    ("değerlendirme puanı boş olan siparişlerin ortalama tutarı", lambda f: f["değerlendirme_puanı"].isna()),
    ("puanı dolu siparişlerin ortalama tutarı", lambda f: f["değerlendirme_puanı"].notna()),
    ("puansız siparişlerin ortalama tutarı", lambda f: f["değerlendirme_puanı"].isna()),
    ("indirimsiz siparişlerin ortalama tutarı", lambda f: f["indirim_oranı"] == 0),
    ("indirimli siparişlerin ortalama tutarı", lambda f: f["indirim_oranı"] > 0),
    # Sayılar
    ("yüzde 10'dan fazla indirimli siparişlerin ortalama tutarı", lambda f: f["indirim_oranı"] > 0.1),
    ("%10'dan fazla indirimli siparişlerin ortalama tutarı", lambda f: f["indirim_oranı"] > 0.1),
    ("puanı 5 olan siparişlerin ortalama tutarı", lambda f: f["değerlendirme_puanı"] == 5),
    ("3 adetli siparişlerin ortalama tutarı", lambda f: f["adet"] == 3),
    ("500 TL'den ucuz siparişlerin ortalama tutarı", lambda f: f["tutar"] < 500),
    # Çeyrek ve yarıyıl: önceden bütün yıl hesaplanıyordu.
    ("2025 ikinci çeyrekte ortalama tutar", lambda f: f["sipariş_tarihi"].between("2025-04-01", "2025-06-30")),
    ("2025'in 2. çeyreğinde ortalama tutar", lambda f: f["sipariş_tarihi"].between("2025-04-01", "2025-06-30")),
    ("2025 Q2 ortalama tutar", lambda f: f["sipariş_tarihi"].between("2025-04-01", "2025-06-30")),
    ("Q4 2024 ortalama tutar", lambda f: f["sipariş_tarihi"].between("2024-10-01", "2024-12-31")),
    ("2024 son çeyrekte ortalama tutar", lambda f: f["sipariş_tarihi"].between("2024-10-01", "2024-12-31")),
    ("2024 ilk yarısında ortalama tutar", lambda f: f["sipariş_tarihi"].between("2024-01-01", "2024-06-30")),
    ("2025 yılı ikinci yarısında ortalama tutar", lambda f: f["sipariş_tarihi"] >= "2025-07-01"),
    ("Mart ile Haziran 2025 arasında ortalama tutar", lambda f: f["sipariş_tarihi"].between("2025-03-01", "2025-06-30")),
    ("2025 ikinci çeyrekten önce ortalama tutar", lambda f: f["sipariş_tarihi"] < "2025-04-01"),
    # Tek bir değerin yazılışları
    ("B grubunda ortalama tutar", lambda f: f["deney_grubu"] == "B"),
    ("deney grubu A için ortalama tutar", lambda f: f["deney_grubu"] == "A"),
    ("Kitap kategorisinde ortalama tutar", lambda f: f["kategori"] == "Kitap"),
    ("havale ile ödenen siparişlerin ortalama tutarı", lambda f: f["ödeme_tipi"] == "Havale/EFT"),
    ("MUS-0042 numaralı müşterinin ortalama tutarı", lambda f: f["müşteri_no"] == "MUS-0042"),
])
def test_everyday_conditions_select_the_right_rows(sales: pd.DataFrame, question: str, keep) -> None:
    assert _value(sales, question) == pytest.approx(sales.loc[keep(sales), "tutar"].mean())


@pytest.mark.parametrize(("question", "word"), [
    ("İzmit'te kaç sipariş var?", "İzmit"), ("Eskişehir'in toplam cirosu ne kadar?", "Eskişehir"),
    ("Trendyol kanalında kaç sipariş var?", "Trendyol"),  # "trend" sanılıp aylık seri çiziliyordu
    ("ayakkabı kategorisinde ortalama tutar", "ayakkabı"), ("premium müşterilerin ortalama harcaması", "premium"),
    ("hafta sonu verilen sipariş sayısı", "hafta sonu"), ("geç teslim edilen siparişler kaç tane?", "geç"),
    ("iki veya daha fazla adet alan sipariş sayısı", "Sayıları rakamla yazın"),
    ("en az 2 sipariş veren müşteriler", "desteklenmiyor"), ("birden fazla sipariş veren müşteri sayısı", "birden fazla"),
    ("son 5 sipariş", "son"), ("harcamayan müşteri sayısı", "harcamayan"),
    ("şehirlere göre ortalama ağırlık", "ağırlık"), ("puanı 4 ve üzeri olan siparişlerin oranı", "hesaplanamadı"),
    ("Ankara'ya göre toplam ciro", "kırılımı anlaşılamadı"), ("şehirlere ve kanala göre toplam ciro", "ikiye bölün"),
    ("şehirlere göre aylık ciro", "birlikte gösterilemiyor"), ("teslimat ortalama kaç gün", "kaç gün"),
    ("2024'e göre 2025'te ciro ne kadar arttı?", "Neden Değişti"), ("günlük ortalama sipariş sayısı", "tek adımda"),
])
def test_unknown_words_stop_the_calculation(sales: pd.DataFrame, question: str, word: str) -> None:
    with pytest.raises(ValueError, match=re.escape(word)):
        _ask(sales, question)


def test_misspelled_value_is_suggested(sales: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Şunu mu demek istediniz: “İstanbul”"):
        _ask(sales, "Istnbul'da ortalama tutar")


@pytest.mark.parametrize("question", [
    "Şehirlere göre toplam tutar", "İstanbul hariç ortalama tutar", "2025'te aylık sipariş sayısı", "en çok harcayan 5 müşteri",
    "puansız siparişlerin sayısı", "iade oranı", "Kaç müşteri var?", "tutar dağılımı", "en yüksek 5 tutar",
])
@pytest.mark.parametrize("position", ["baş", "son"])
def test_one_meaningless_word_is_enough_to_refuse(sales: pd.DataFrame, question: str, position: str) -> None:
    """Genel güvence: cevap verilen her soruda, karşılığı olmayan tek bir kelime hesabı durdurur."""
    _ask(sales, question)
    with pytest.raises(ValueError):
        _ask(sales, f"zımbırtılı {question}" if position == "baş" else f"{question} zımbırtılı")


@pytest.mark.parametrize("question", [
    "hangi müşteri en çok harcamış", "en iyi müşteri kim?", "en büyük 5 müşteri", "en çok kazandıran müşteri kim",
])
def test_best_customer_is_ranked_by_spending(sales: pd.DataFrame, question: str) -> None:
    table, _, _ = _ask(sales, question)
    assert table["müşteri_no"].iloc[0] == sales.groupby("müşteri_no")["tutar"].sum().idxmax()


def test_most_expensive_order_and_cheapest_category(sales: pd.DataFrame) -> None:
    table, summary, _ = _ask(sales, "en pahalı 5 sipariş")
    assert table["sipariş_no"].tolist() == sales.nlargest(5, "tutar")["sipariş_no"].tolist() and "“tutar” kullanıldı" in summary
    table, _, _ = _ask(sales, "en ucuz kategori hangisi")
    assert table["kategori"].iloc[0] == sales.groupby("kategori")["birim_fiyat"].mean().idxmin()


def test_direction_comes_from_the_adjective_not_from_first(sales: pd.DataFrame) -> None:
    table, _, _ = _ask(sales, "ilk 5 en düşük tutar")
    assert table["tutar"].tolist() == sales["tutar"].nsmallest(5).tolist()


def test_namesakes_are_reported(sales: pd.DataFrame) -> None:
    name = sales.groupby("müşteri_adı")["müşteri_no"].nunique().idxmax()
    rows = sales[sales["müşteri_adı"] == name]
    table, summary, _ = _ask(sales, f"{name} kaç sipariş verdi?")
    assert table["Değer"].iloc[0] == len(rows)
    assert f"{rows['müşteri_no'].nunique()} farklı müşteri_no" in summary


@pytest.mark.parametrize(("question", "leaves"), [
    ("{ad} kaç sipariş verdi?", False), ("{ilk}'in toplam harcaması", False), ("MUS-0042 numaralı müşterinin harcaması", False),
    ("{eposta} kaç sipariş verdi", False), ("Şehirlere göre ortalama tutar", True), ("En çok harcayan 5 müşteri", True),
])
def test_questions_about_a_person_are_not_sent_to_the_llm(
    sales: pd.DataFrame, monkeypatch: pytest.MonkeyPatch, question: str, leaves: bool,
) -> None:
    """Regresyon: desen maskesi kişi adını tanımadığı için ad-soyad olduğu gibi Gemini'ye gidiyordu."""
    sent: list[str] = []

    def fake(api_key, model, prompt, schema):
        sent.append(prompt)
        return StructuredDataQuery(operation="groupby_agg", agg_func="count", explanation="x")

    monkeypatch.setattr("core.chat.request_structured", fake)
    name = sales["müşteri_adı"].iloc[0]
    text = question.format(ad=name, ilk=name.split()[0], eposta=sales["eposta"].iloc[0])
    engine = DataChatEngine("sahte-anahtar")
    try:
        engine.answer(sales, text)
    except ValueError:
        pass  # yerel ayrıştırıcı soruyu reddedebilir; burada yalnızca gönderim denetlenir
    assert bool(sent) is leaves
    assert leaves or "gönderilmedi" in engine.origin.reason


def test_contact_details_are_not_listed(sales: pd.DataFrame) -> None:
    for query in (
        {"operation": "value_counts", "group_col": "eposta", "explanation": "x"},
        {"operation": "groupby_agg", "group_col": "eposta", "target_col": "tutar", "explanation": "x"},
    ):
        with pytest.raises(ValueError, match="kişisel veri"):
            DataChatEngine().apply_filters(sales, StructuredDataQuery(**query))
    with pytest.raises(ValueError, match="kişisel veri"):
        _ask(sales, "epostaya göre toplam tutar")


def test_summary_of_one_column(sales: pd.DataFrame) -> None:
    table, _, _ = _ask(sales, "tutar istatistikleri")
    assert table["Sütun"].tolist() == ["tutar"] and table["Ortalama"].iloc[0] == pytest.approx(sales["tutar"].mean())


@pytest.mark.parametrize("question", ["puanı olmayan sipariş sayısı", "puanı dolu siparişlerin toplam tutarı"])
def test_empty_filters_are_the_same_in_sql_and_pandas(sales: pd.DataFrame, question: str) -> None:
    engine = DataChatEngine()
    table, _, _, query = engine.answer(sales, question)
    code = engine.explain(sales, query)
    rows = _sql_rows(sales.assign(sipariş_tarihi=sales["sipariş_tarihi"].astype(str)), code.sql)
    scope = {"veri": sales, "pd": pd}
    exec(code.pandas, scope)  # yalnızca testte: gösterilen kodun doğruluğu
    assert rows[0][0] == pytest.approx(table["Değer"].iloc[0]) and scope["sonuc"] == pytest.approx(table["Değer"].iloc[0])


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
