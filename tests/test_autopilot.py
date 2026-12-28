from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.autopilot import AutopilotEngine, AutopilotResult
from core.planner import AnalysisPlan, ColumnPlan, GeminiPlanner
from tests.conftest import ISO_FORMAT


def test_sample_dataset_hygiene(dirty_raw: pd.DataFrame, dirty_result: AutopilotResult) -> None:
    cleaned = dirty_result.cleaned_frame
    assert list(cleaned.columns) == ["Müşteri Adı", "Şehir", "Yaş", "Harcama"]
    assert len(cleaned) == len(dirty_raw) - 6
    assert pd.api.types.is_numeric_dtype(cleaned["Harcama"])
    assert not cleaned["Müşteri Adı"].str.startswith(" ").any()
    assert dirty_result.after_report.kalite_skoru > dirty_result.before_report.kalite_skoru
    assert len(dirty_result.audit_logs) >= 6


def test_identifier_columns_survive_cleaning(orders_raw: pd.DataFrame, orders_result: AutopilotResult) -> None:
    cleaned = orders_result.cleaned_frame
    assert cleaned["order_id"].tolist() == orders_raw["order_id"].tolist()
    assert cleaned["customer_id"].tolist() == orders_raw["customer_id"].tolist()


def test_target_values_are_not_altered(orders_raw: pd.DataFrame, orders_result: AutopilotResult) -> None:
    cleaned = orders_result.cleaned_frame
    assert cleaned["review_score"].tolist() == orders_raw["review_score"].tolist()
    assert cleaned["price"].tolist() == orders_raw["price"].tolist()


def test_missing_values_are_not_fabricated(orders_raw: pd.DataFrame, orders_result: AutopilotResult) -> None:
    cleaned = orders_result.cleaned_frame
    for column in ("review_comment_message", "order_delivered_customer_date"):
        assert int(cleaned[column].isna().sum()) == int(orders_raw[column].isna().sum())


def test_dates_are_parsed_correctly(orders_raw: pd.DataFrame, orders_result: AutopilotResult) -> None:
    cleaned = orders_result.cleaned_frame
    for column in ("order_purchase_timestamp", "order_delivered_customer_date"):
        assert pd.api.types.is_datetime64_any_dtype(cleaned[column])
        expected = pd.to_datetime(orders_raw[column], format=ISO_FORMAT)
        assert cleaned[column].equals(expected.astype(cleaned[column].dtype))


def test_integer_score_target_is_classification(orders_result: AutopilotResult) -> None:
    assert orders_result.suggested_target == "review_score"
    assert orders_result.automl_result is not None
    assert orders_result.automl_result.problem_type == "Classification"


def test_outliers_are_reported_but_not_clipped(dirty_raw: pd.DataFrame, dirty_result: AutopilotResult) -> None:
    assert dirty_result.cleaned_frame["Yaş"].max() == dirty_raw["Yaş"].max() == 999
    finding = {item.column: item for item in dirty_result.outliers}["Yaş"]
    assert finding.count >= 1 and finding.max == 999


def test_statistical_plan_actions_are_not_executed(monkeypatch: pytest.MonkeyPatch, orders: pd.DataFrame) -> None:
    plan = AnalysisPlan(domain="test", problem_type="test", actions=[
        ColumnPlan(column="review_comment_message", action="impute_mode", reason="x"),
        ColumnPlan(column="freight_value", action="impute_median", reason="x"),
        ColumnPlan(column="price", action="cap_outliers_iqr", reason="x"),
    ])
    monkeypatch.setattr(GeminiPlanner, "create_plan", lambda self, frame, metadata=None: plan)
    result = AutopilotEngine().run_full_autopilot(orders)
    cleaned = result.cleaned_frame
    assert int(cleaned["review_comment_message"].isna().sum()) == int(orders["review_comment_message"].isna().sum())
    assert cleaned["price"].tolist() == orders["price"].tolist()
    logged = {log.action for log in result.audit_logs}
    assert not logged & {"Eksikleri mod ile doldur", "Eksikleri medyan ile doldur", "Aykırı değerleri sınırla"}


def test_charts_are_produced(orders_result: AutopilotResult, dirty_result: AutopilotResult) -> None:
    assert orders_result.charts and dirty_result.charts


def test_cluster_count_is_measured_not_assumed() -> None:
    import numpy as np

    rng = np.random.default_rng(0)
    centers = np.array([[0, 0, 0], [8, 8, 8], [-8, 8, 0], [8, -8, 4]])
    points = np.vstack([center + rng.normal(0, 0.6, (150, 3)) for center in centers])
    frame = pd.DataFrame(points, columns=["a_ölçü", "b_ölçü", "c_ölçü"])
    charts = AutopilotEngine()._select_charts(frame)[0]
    insight = next(chart.insight for chart in charts if chart.title == "Yapay Zeka Kümeleme Haritası")
    assert insight.startswith("Küme sayısı 4, 2–6 arası denenen değerler içinde en yüksek silüet skoruyla seçildi")
    assert "ayrışmıyor" not in insight and "zayıf ayrışıyor" not in insight

    noise = pd.DataFrame(rng.normal(size=(400, 3)), columns=["a_ölçü", "b_ölçü", "c_ölçü"])
    insight = next(chart.insight for chart in AutopilotEngine()._select_charts(noise)[0]
                   if chart.title == "Yapay Zeka Kümeleme Haritası")
    assert ("belirgin biçimde ayrışmıyor" in insight or "zayıf ayrışıyor" in insight)
    assert "Üç küme bulundu" not in insight


def test_charts_never_show_personal_data() -> None:
    """Regresyon: güneş patlaması grafiği e-posta ve telefon sütunlarından çiziliyor, rapora da giriyordu."""
    rows = 120
    frame = pd.DataFrame({
        "eposta": [f"kisi{index % 40}@ornek.com" for index in range(rows)],
        "Müşteri": [["Ayşe Yılmaz", "Ali Kaya", "Can Demir"][index % 3] for index in range(rows)],
        "kanal": ["web", "mağaza"] * 60, "bölge": ["Ege", "Marmara", "Akdeniz"] * 40,
        "tutar": range(rows), "adet": [1, 2, 3, 4] * 30, "puan": [5, 4, 3] * 40,
    })
    charts, _ = AutopilotEngine()._select_charts(frame)
    content = " ".join(chart.figure.to_json() for chart in charts)
    assert "@ornek.com" not in content and "Ayşe" not in content and "Ay\\u015fe" not in content
    assert any("kanal" in chart.insight for chart in charts)


def test_cluster_map_is_sampled_for_large_data() -> None:
    rng = np.random.default_rng(4)
    frame = pd.DataFrame(rng.normal(size=(6_000, 3)), columns=["boy", "kilo", "nabız"])
    charts, _ = AutopilotEngine()._select_charts(frame)
    cluster = next(chart for chart in charts if chart.title == "Yapay Zeka Kümeleme Haritası")
    assert cluster.sample_size == sum(len(trace.x) for trace in cluster.figure.data) == 2_500


def test_padding_does_not_hide_duplicates_or_empty_columns() -> None:
    frame = pd.DataFrame({"Unnamed: 0": range(40), "şehir": ["Ankara", "Ankara "] * 20, "not": ["  "] * 40,
                          "gün": [index // 2 for index in range(40)]})
    result = AutopilotEngine().run_full_autopilot(frame, api_key="")
    assert list(result.cleaned_frame.columns) == ["gün"] or "not" not in result.cleaned_frame
    assert "Unnamed: 0" not in result.cleaned_frame and len(result.cleaned_frame) == 20


def test_small_cluster_stays_visible_in_the_sampled_map() -> None:
    """Regresyon: 3 kayıtlık küme nokta örnekleminde kayboluyor, grafikte 6 yerine 5 küme görünüyordu."""
    labels = pd.Series([0] * 9_000 + [1] * 990 + [2] * 3)
    positions = AutopilotEngine._cluster_sample(labels, 2_500)
    assert len(positions) == len(set(positions)) == 2_500
    chosen = labels.iloc[positions].value_counts()
    assert chosen[2] == 3 and 150 < chosen[1] < 350


def test_chart_findings_state_measured_results() -> None:
    """Regresyon: "ilişkiler birlikte incelendi" gibi bulgu içermeyen cümleler rapora bulgu diye giriyordu."""
    rng = np.random.default_rng(8)
    boy = rng.normal(170, 10, 600)
    frame = pd.DataFrame({
        "boy": boy, "kilo": boy * 0.9 - 80 + rng.normal(0, 3, 600), "nabız": rng.normal(70, 8, 600),
        "uyku": rng.normal(7, 1, 600), "bölge": ["Ege"] * 400 + ["Marmara"] * 200, "cinsiyet": ["K", "K", "E"] * 200,
    })
    frame.loc[0, "nabız"] = 400.0
    charts, _ = AutopilotEngine()._select_charts(frame)
    found = {chart.title: chart.insight for chart in charts}
    expected = frame["boy"].corr(frame["kilo"])
    assert f"boy ile kilo arasında: r = {expected:.2f}".replace(".", ",") in found["Korelasyon Isı Haritası"]
    assert "(güçlü, aynı yönde)" in found["Korelasyon Isı Haritası"]
    assert "en çok birlikte değişen metrik kilo" in found["Paralel Koordinatlar"]
    assert "“Ege – K”: 267 kayıt (%44,5)" in found["Hiyerarşik Güneş Patlaması"]
    assert "standart sapma" in found["3 Boyutlu Metrik Uzayı"]
    assert not any(text.endswith(("incelendi.", "gösterildi.", "görülebilir.", "görülüyor.")) for text in found.values())
    heatmap = next(chart.figure for chart in charts if chart.title == "Korelasyon Isı Haritası")
    assert (heatmap.layout.coloraxis.cmin, heatmap.layout.coloraxis.cmax) == (-1, 1)


def test_weak_correlations_are_not_presented_as_findings() -> None:
    noise = pd.DataFrame(np.random.default_rng(3).normal(size=(800, 3)), columns=["a_ölçü", "b_ölçü", "c_ölçü"])
    noise["sabit"] = 1.0
    charts, _ = AutopilotEngine()._select_charts(noise)
    insight = next(chart.insight for chart in charts if chart.title == "Korelasyon Isı Haritası")
    assert insight.startswith("Metrikler arasında belirgin bir doğrusal ilişki yok")


def test_category_only_table_reports_the_top_value() -> None:
    frame = pd.DataFrame({"renk": ["mavi"] * 6 + ["kırmızı"] * 3 + [None]})
    charts, _ = AutopilotEngine()._select_charts(frame)
    assert "en sık değer “mavi”: 6 kayıt (%66,7)" in charts[0].insight


def test_infinite_values_do_not_stop_the_analysis() -> None:
    """Regresyon: tek bir "inf" hücresi (sıfıra bölme kalıntısı) otopilotu İngilizce bir hatayla durduruyordu."""
    rng = np.random.default_rng(6)
    frame = pd.DataFrame(rng.normal(size=(80, 3)), columns=["boy", "kilo", "nabız"])
    frame.loc[3, "boy"], frame.loc[5, "boy"] = np.inf, -np.inf
    result = AutopilotEngine().run_full_autopilot(frame, api_key="")
    assert result.charts and result.cleaned_frame["boy"].isna().sum() == 2 and np.isinf(frame.loc[3, "boy"])
    log = next(item for item in result.audit_logs if item.action == "Sonsuz değerleri boş bırak")
    assert log.column == "boy" and log.affected_count == 2


@pytest.mark.parametrize("columns", [["Küme", "Sayı", "Kayıt Sayısı", "PC1"], [0, 1, 2, 3]])
def test_column_names_used_by_the_charts_are_allowed(columns: list) -> None:
    """Regresyon: "Küme" adlı bir ölçü ya da sayı adlı sütunlar grafik seçimini çökertiyordu."""
    frame = pd.DataFrame(np.random.default_rng(2).normal(size=(60, 4)), columns=columns)
    assert len(AutopilotEngine().run_full_autopilot(frame, api_key="").charts) == 6
    labels = pd.DataFrame({"Sayı": ["bir", "iki"] * 20, "Kayıt Sayısı": ["az", "çok", "az", "orta"] * 10})
    assert len(AutopilotEngine()._select_charts(labels)[0]) == 3


def test_two_rows_do_not_produce_findings() -> None:
    """Regresyon: iki kayıttan "r = -1,00, güçlü ilişki" ve "çarpıklık nan" bulguları çıkıyordu."""
    frame = pd.DataFrame(np.random.default_rng(1).normal(size=(2, 4)), columns=list("abcd"))
    charts, insights = AutopilotEngine()._select_charts(frame)
    assert charts == [] and insights == []


# --- Hedef önerisi ve grafiklerde 0/1 sütunları --------------------------------------------------


@pytest.mark.parametrize(("columns", "expected"), [
    ({"JobSatisfaction": [1, 2, 3, 4], "MonthlySalary": [3000.5, 4100.0, 5200.0, 6100.0],
      "Attrition": ["Yes", "No", "No", "Yes"]}, "Attrition"),
    ({"Pregnancies": [0, 3, 5, 2], "Glucose": [90.0, 120.5, 140.0, 99.0], "Outcome": [0, 1, 1, 0]}, "Outcome"),
    ({"credit_score": [500, 610, 700, 655], "amount": [10.5, 20.0, 30.0, 25.0], "default": [1, 0, 0, 1]}, "default"),
    # Adı tanınmayan sonuç sütunu: sondaki evet/hayır sütunu, rastgele bir ölçüden önce gelir.
    ({"glikoz": [90.5, 120.0, 140.0, 99.0], "sigara": ["Evet", "Hayır", "Evet", "Hayır"],
      "kalp_hastalığı": [0, 1, 1, 0]}, "kalp_hastalığı"),
    # İki değerli ama evet/hayır olmayan sütun (cinsiyet) kendiliğinden hedef olmaz.
    ({"boy": [170.5, 181.0, 165.0, 174.0], "cinsiyet": ["Kadın", "Erkek", "Kadın", "Erkek"]}, "boy"),
])
def test_outcome_column_is_suggested_as_target(columns: dict, expected: str) -> None:
    """Regresyon: İK verisinde "Attrition" yerine "JobSatisfaction", hastane verisinde "Pregnancies" öneriliyordu."""
    frame = pd.concat([pd.DataFrame(columns)] * 10, ignore_index=True)
    assert AutopilotEngine()._suggest_target(frame) == expected


def test_binary_flag_is_not_used_as_a_measure_axis() -> None:
    """Regresyon: 0/1 sonuç sütunu radar ve yoğunluk grafiğinde ölçü sayılıyor, "kümeler en çok Outcome'da ayrışıyor" deniyordu."""
    rng = np.random.default_rng(4)
    glucose = rng.normal(120, 30, 300)
    frame = pd.DataFrame({
        "Glucose": glucose, "BMI": rng.normal(29, 6, 300), "Age": rng.normal(45, 12, 300),
        "Outcome": (glucose + rng.normal(0, 10, 300) > 125).astype(int),
    })
    charts, _ = AutopilotEngine()._select_charts(frame)
    by_title = {chart.title: chart.insight for chart in charts}
    assert "Outcome" in by_title["Korelasyon Isı Haritası"]
    for title in ("Radar / Örümcek Ağı", "3 Boyutlu Metrik Uzayı", "2B Yoğunluk Kontur Haritası"):
        assert "Outcome" not in by_title[title]
