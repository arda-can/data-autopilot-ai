from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.automl import AutoMLEngine


def test_identifier_cannot_be_target(orders: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        AutoMLEngine().run(orders, "order_id")


def test_measurement_columns_are_kept_as_features(orders: pd.DataFrame) -> None:
    features = AutoMLEngine._feature_columns(orders.drop(columns=["price"]), "price")
    assert "product_width_cm" in features
    assert "product_category_name" in features
    assert "order_id" not in features and "customer_id" not in features


def test_column_containing_id_substring_can_be_target() -> None:
    rng = np.random.default_rng(0)
    temperature = rng.normal(20, 5, 200)
    frame = pd.DataFrame({"temperature": temperature, "humidity": 80 - 1.5 * temperature + rng.normal(0, 1, 200)})
    result = AutoMLEngine().run(frame, "humidity")
    assert result.problem_type == "Regression"
    assert result.leaderboard["R2 Score"].max() > 0.8


def test_regression_learns_known_signal(orders: pd.DataFrame) -> None:
    result = AutoMLEngine().run(orders, "price")
    assert result.problem_type == "Regression"
    assert result.leaderboard["R2 Score"].max() > 0.8
    assert "product_width_cm" in result.feature_importance["Feature"].tolist()


def test_baseline_is_reported_and_beaten_when_signal_exists(orders: pd.DataFrame) -> None:
    result = AutoMLEngine().run(orders, "price")
    assert result.baseline_model in result.leaderboard["Model"].tolist()
    assert result.best_model != result.baseline_model
    assert result.beats_baseline and result.best_score > result.baseline_score
    assert "geçti" in result.verdict


def test_no_signal_is_reported_honestly() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300), "hedef_deger": rng.normal(size=300)})
    result = AutoMLEngine().run(frame, "hedef_deger")
    assert not result.beats_baseline
    assert "geçemedi" in result.verdict


def test_classification_baseline_is_majority_class(orders: pd.DataFrame) -> None:
    result = AutoMLEngine().run(orders, "order_status")
    assert result.problem_type == "Classification"
    majority_share = orders["order_status"].value_counts(normalize=True).iloc[0]
    baseline_row = result.leaderboard[result.leaderboard["Model"] == result.baseline_model].iloc[0]
    assert baseline_row["Accuracy"] == pytest.approx(majority_share, abs=0.05)


def test_missing_values_in_features_are_handled_inside_pipeline(orders: pd.DataFrame) -> None:
    frame = orders.copy()
    frame.loc[frame.index[::7], "product_width_cm"] = np.nan
    frame.loc[frame.index[::5], "product_category_name"] = None
    result = AutoMLEngine().run(frame, "price")
    assert not result.leaderboard.empty


# --- Hedef sızıntısı uyarısı -----------------------------------------------------------------------


def test_post_outcome_column_is_flagged_as_leakage(orders: pd.DataFrame) -> None:
    """Teslim tarihi yalnızca teslim edilen siparişlerde dolu: sipariş durumunu ele verir."""
    from core.executor import ActionExecutor

    frame = ActionExecutor().parse_datetime_columns(orders)
    result = AutoMLEngine().run(frame, "order_status")
    assert result.beats_baseline
    assert result.leakage_suspects == ["order_delivered_customer_date"]
    warning = result.leakage_warnings[0]
    assert warning.startswith("Olası hedef sızıntısı: “order_delivered_customer_date”")
    assert "dolu olduğu kayıtların %100 kadarında hedef “delivered”" in warning


def test_legitimate_strong_predictors_are_not_flagged(orders: pd.DataFrame) -> None:
    result = AutoMLEngine().run(orders, "price")
    assert result.beats_baseline and result.leakage_suspects == [] and result.leakage_warnings == []


def test_transformed_copy_of_target_is_flagged() -> None:
    rng = np.random.default_rng(2)
    target = rng.normal(100, 20, 400)
    frame = pd.DataFrame({
        "tutar": target,
        "kdv_dahil_tutar": target * 1.2,
        "a": rng.normal(size=400),
        "b": rng.normal(size=400),
    })
    result = AutoMLEngine().run(frame, "tutar")
    assert "kdv_dahil_tutar" in result.leakage_suspects
    assert "“kdv_dahil_tutar” sütunu modelin" in result.leakage_warnings[0]


def test_no_leakage_check_when_model_does_not_beat_baseline() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame({"a": rng.normal(size=300), "b": rng.normal(size=300), "hedef_deger": rng.normal(size=300)})
    result = AutoMLEngine().run(frame, "hedef_deger")
    assert not result.beats_baseline and result.leakage_warnings == []


def test_date_difference_features() -> None:
    """Gecikme (teslim − tahmini teslim) puanı belirliyorsa model bunu gün farkı özelliğinden öğrenir."""
    rng = np.random.default_rng(5)
    rows = 600
    purchase = pd.Timestamp("2018-01-01") + pd.to_timedelta(rng.integers(0, 300, rows), unit="D")
    estimated = purchase + pd.Timedelta(days=20)
    delay = rng.integers(-10, 15, rows)
    delivered = estimated + pd.to_timedelta(delay, unit="D")
    frame = pd.DataFrame({
        "satin_alma": purchase, "tahmini_teslim": estimated, "teslim": delivered,
        "puan": np.clip(4.5 - 0.25 * np.clip(delay, 0, None) + rng.normal(0, 0.3, rows), 1, 5),
    })
    prepared = AutoMLEngine._prepare_features(frame.drop(columns=["puan"]))
    assert "teslim − tahmini_teslim (gün)" in prepared.columns
    assert prepared["teslim − tahmini_teslim (gün)"].tolist() == pytest.approx(delay.astype(float).tolist())
    result = AutoMLEngine().run(frame, "puan")
    assert result.beats_baseline and result.best_score > 0.7
    assert result.feature_importance["Feature"].iloc[0] in (
        "teslim − tahmini_teslim (gün)", "teslim − satin_alma (gün)",
    )


# --- Değerlendirme: çapraz doğrulamayla seçim, ayrı test, zaman bölmesi ve tahmin anı -------------


def test_model_is_selected_by_cross_validation_not_test(orders: pd.DataFrame) -> None:
    result = AutoMLEngine().run(orders, "price")
    cv_column = "CV R2 Score (ort.)"
    assert {cv_column, "CV std", "R2 Score", "MAE", "RMSE"} <= set(result.leaderboard.columns)
    non_baseline = result.leaderboard[result.leaderboard["Model"] != result.baseline_model]
    assert result.best_model == non_baseline.sort_values(cv_column, ascending=False)["Model"].iloc[0]
    assert result.leaderboard[cv_column].is_monotonic_decreasing
    assert result.train_rows + result.test_rows == len(orders) and result.test_rows == 60
    assert result.cv_folds == 5 and result.split_method.startswith("rastgele")
    assert "5 katlı çapraz doğrulamayla seçildi" in result.verdict
    assert result.cv_score == pytest.approx(non_baseline[cv_column].max())
    # Regresyon testi: hüküm metni ve grafik eksenleri İngilizce metrik adı gösteriyordu.
    assert "test R²" in result.verdict and "R2 Score" not in result.verdict
    assert result.figure.layout.xaxis.title.text == "Önem"
    assert result.figure.layout.yaxis.title.text == "Özellik"


def test_time_split_tests_on_the_latest_period() -> None:
    rng = np.random.default_rng(6)
    rows = 400
    dates = pd.date_range("2022-01-01", periods=rows, freq="D")
    frame = pd.DataFrame({"tarih": dates[rng.permutation(rows)], "x": rng.normal(size=rows)})
    frame["y"] = 3 * frame["x"] + rng.normal(0, 0.3, rows)
    result = AutoMLEngine().run(frame, "y", time_column="tarih")
    assert result.split_method.startswith("zamana göre (tarih") and result.time_column == "tarih"
    assert result.test_rows == 80 and result.beats_baseline
    test_months = set(result.background["tarih (ay)"])
    latest = frame.sort_values("tarih").iloc[-80:]
    assert test_months <= set(latest["tarih"].dt.month)
    with pytest.raises(ValueError, match="tarih sütunu olmalı"):
        AutoMLEngine().run(frame, "y", time_column="x")


def test_excluded_columns_are_not_used(orders: pd.DataFrame) -> None:
    result = AutoMLEngine().run(orders, "price", exclude_columns=["product_width_cm"])
    assert result.excluded_columns == ["product_width_cm"]
    assert "product_width_cm" not in set(result.feature_importance["Feature"])


def test_known_columns_suppress_leakage_warning_but_are_recorded(orders: pd.DataFrame) -> None:
    from core.executor import ActionExecutor

    frame = ActionExecutor().parse_datetime_columns(orders)
    result = AutoMLEngine().run(frame, "order_status", known_columns=["order_delivered_customer_date"])
    assert result.leakage_warnings == [] and result.leakage_suspects == []
    assert result.acknowledged_columns == ["order_delivered_customer_date"]


@pytest.mark.parametrize("name", ["is_late", "late_delivery", "platform", "high_value", "current_member"])
def test_two_valued_target_is_always_classification(name: str) -> None:
    """Regresyon: "late" içindeki "lat" ya da "value" kelimesi 0/1 hedefi regresyona çeviriyordu."""
    assert AutoMLEngine._problem_type(pd.Series([0, 1] * 50), name) == "Classification"


def test_problem_type_does_not_depend_on_missing_cells() -> None:
    whole = pd.Series([1, 2, 3, 4, 5] * 40)
    assert AutoMLEngine._problem_type(whole, "sınıf") == AutoMLEngine._problem_type(whole.astype(float), "sınıf")
    assert AutoMLEngine._problem_type(pd.Series([10.5, 20.0, 30.25] * 40), "tutar") == "Regression"
    assert AutoMLEngine._problem_type(whole, "TUTARI") == "Regression"


def test_boolean_features_do_not_break_training() -> None:
    """Regresyon: mantıksal sütun içeren veride bütün modeller "All the 5 fits failed" ile düşüyordu."""
    rng = np.random.default_rng(2)
    member = rng.random(300) < 0.5
    frame = pd.DataFrame({"üye": member, "yaş": rng.integers(18, 70, 300),
                          "sonuç": np.where(member ^ (rng.random(300) < 0.1), "evet", "hayır")})
    result = AutoMLEngine().run(frame, "sonuç")
    assert result.beats_baseline and result.feature_importance["Feature"].iloc[0] == "üye"
    assert set(result.background["üye"].unique()) == {"True", "False"}


def test_day_difference_is_named_in_its_natural_direction() -> None:
    order = pd.Series(pd.date_range("2024-01-01", periods=100, freq="7D"))
    delivery = (order + pd.Timedelta(days=3)).where(order < "2024-06-01")  # yeni siparişler teslim edilmedi
    features = AutoMLEngine._prepare_features(pd.DataFrame({"sipariş": order, "teslim": delivery}))
    assert features["teslim − sipariş (gün)"].dropna().eq(3).all()


# --- Dengesiz sınıflar ve sınıf bazında başarı ---------------------------------------------------


def _sensor(rows: int = 1200, alarms: int = 40) -> pd.DataFrame:
    rng = np.random.default_rng(6)
    temperature = rng.normal(20, 3, rows)
    temperature[:alarms] = rng.normal(80, 3, alarms)
    return pd.DataFrame({
        "sıcaklık": temperature, "nem": rng.normal(50, 5, rows), "durum": np.where(temperature > 50, "ALARM", "OK"),
    })


def test_rare_class_is_not_hidden_by_a_weighted_average() -> None:
    """Regresyon: %0,1'lik ALARM sınıfı kusursuz bulunduğu halde "bu hedef tahmin edilemiyor" deniyordu."""
    result = AutoMLEngine().run(_sensor(), "durum")
    assert result.metric == "F1-Score (Macro)" and result.beats_baseline
    assert result.baseline_score == pytest.approx(0.5, abs=0.02) and result.best_score > 0.95
    assert "makro F1" in result.verdict and "“ALARM”: testteki 8 kaydın" in result.verdict
    assert "kararsızdır" in result.verdict  # 10'dan az örnek


def test_unpredictable_rare_class_is_reported_as_missed() -> None:
    frame = _sensor().assign(durum=np.random.default_rng(1).permutation(np.repeat(["OK", "ALARM"], [1140, 60])))
    result = AutoMLEngine().run(frame, "durum")
    assert not result.beats_baseline and result.leakage_warnings == []
    assert "geçemedi" in result.verdict and "“ALARM”: testteki 12 kaydın" in result.verdict


def test_class_report_matches_hand_count() -> None:
    truth = pd.Series(["a"] * 6 + ["b"] * 3 + ["c"])
    predicted = ["a", "a", "a", "a", "b", "b", "b", "b", "a", "a"]
    report, text = AutoMLEngine._class_report(truth, predicted, truth, imbalanced=False)
    rows = report.set_index("Sınıf")
    assert rows.loc["a", "Duyarlılık"] == pytest.approx(4 / 6) and rows.loc["a", "Kesinlik"] == pytest.approx(4 / 6)
    assert rows.loc["b", "Duyarlılık"] == pytest.approx(2 / 3) and rows.loc["b", "Kesinlik"] == pytest.approx(2 / 4)
    assert rows.loc["c", "Duyarlılık"] == 0 and rows.loc["c", "En çok karıştığı sınıf"] == "a"
    assert text == ""  # üç dengeli sınıfta tek cümle yanıltıcı olur; tablo gösterilir


def test_strongest_feature_of_a_modest_model_is_not_called_leakage() -> None:
    """Regresyon: vasat bir modelde tek işe yarar özellik (Glucose) "olası hedef sızıntısı" sayılıyordu."""
    rng = np.random.default_rng(12)
    glucose = rng.normal(120, 30, 1500)
    frame = pd.DataFrame({"glikoz": glucose, "tansiyon": rng.normal(70, 10, 1500),
                          "hasta": (glucose + rng.normal(0, 45, 1500) > 125).astype(int)})
    result = AutoMLEngine().run(frame, "hasta")
    assert result.beats_baseline and result.best_score < 0.85
    assert result.leakage_warnings == []


def test_ordinary_gaps_are_not_leakage_when_a_class_is_rare() -> None:
    """Eksiklik imzası ağırlıklı F1 ile de ölçülür; hedefle ilgisi olmayan boşluklar yine uyarı vermemeli."""
    for seed in range(4):
        rng = np.random.default_rng(seed)
        level = rng.normal(size=1500)
        frame = pd.DataFrame({
            "seviye": level, "yedek": rng.normal(size=1500), "not_puanı": rng.normal(size=1500),
            "durum": np.select([level > 1.9, level < -1.9], ["YÜKSEK", "DÜŞÜK"], "NORMAL"),
        })
        frame.loc[rng.random(1500) < 0.3, "yedek"] = np.nan
        frame.loc[rng.random(1500) < 0.02, "not_puanı"] = np.nan
        result = AutoMLEngine().run(frame, "durum")
        assert result.beats_baseline and not {"yedek", "not_puanı"} & set(result.leakage_suspects)


def test_copy_of_the_target_is_still_called_leakage() -> None:
    rng = np.random.default_rng(13)
    grade = rng.normal(55, 15, 800)
    frame = pd.DataFrame({"ortalama_notu": grade, "sınıf_mevcudu": rng.normal(30, 5, 800),
                          "sonuç": np.where(grade >= 50, "Geçti", "Kaldı")})
    result = AutoMLEngine().run(frame, "sonuç")
    assert result.leakage_suspects == ["ortalama_notu"]
    assert "%100 kadarını tek başına açıklıyor" in result.leakage_warnings[0]
