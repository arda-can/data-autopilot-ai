from __future__ import annotations

import pandas as pd
import pytest

from core.executor import ActionExecutor
from tests.conftest import ISO_FORMAT


def test_methods_do_not_mutate_input(dirty: pd.DataFrame) -> None:
    snapshot = dirty.copy(deep=True)
    executor = ActionExecutor()
    executor.drop_constant_columns(dirty)
    executor.drop_high_null_columns(dirty)
    executor.remove_duplicates(dirty)
    executor.strip_whitespace(dirty)
    executor.clean_currency_and_numeric_strings(dirty)
    executor.parse_datetime_columns(dirty)
    executor.impute_median(dirty, "Yaş")
    executor.impute_mode(dirty, "Neredeyse Boş")
    executor.cap_outliers_iqr(dirty)
    pd.testing.assert_frame_equal(dirty, snapshot)


def test_every_change_is_logged(dirty: pd.DataFrame) -> None:
    executor = ActionExecutor()
    executor.strip_whitespace(dirty)
    assert [log.column for log in executor.audit_logs] == ["Müşteri Adı"]
    log = executor.audit_logs[0]
    assert log.affected_count > 0 and log.action and log.reason


def test_unknown_action_raises(dirty: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        ActionExecutor().execute_plan(dirty, [{"column": "Yaş", "action": "run_python"}])


def test_turkish_currency_is_parsed(dirty: pd.DataFrame) -> None:
    cleaned = ActionExecutor().clean_currency_and_numeric_strings(dirty)
    assert pd.api.types.is_numeric_dtype(cleaned["Harcama"])
    row = dirty.index[dirty["Harcama"] == "1.250,50 TL"][0]
    assert cleaned.loc[row, "Harcama"] == pytest.approx(1250.50)


def test_hash_ids_stay_text(orders: pd.DataFrame) -> None:
    executor = ActionExecutor()
    cleaned = executor.clean_currency_and_numeric_strings(orders)
    assert cleaned["order_id"].tolist() == orders["order_id"].tolist()
    assert cleaned["customer_id"].tolist() == orders["customer_id"].tolist()
    assert executor.audit_logs == []


def test_text_containing_digits_is_not_converted() -> None:
    frame = pd.DataFrame({
        "adres": ["Cadde 12 No 5", "Sokak 7 Daire 3", "Bulvar 44"],
        "tarih": ["02/10/2017", "24/07/2018", "08/08/2018"],
        "posta_kutusu": ["01037", "04530", "09790"],
    })
    cleaned = ActionExecutor().clean_currency_and_numeric_strings(frame)
    pd.testing.assert_frame_equal(cleaned, frame)


def test_us_and_plain_decimal_formats() -> None:
    frame = pd.DataFrame({
        "us": ["1,250.50", "99.90", "2,000.00"],
        "ondalik": ["58.90", "13.29", "7.5"],
    })
    cleaned = ActionExecutor().clean_currency_and_numeric_strings(frame)
    assert cleaned["us"].tolist() == pytest.approx([1250.50, 99.90, 2000.00])
    assert cleaned["ondalik"].tolist() == pytest.approx([58.90, 13.29, 7.5])


def test_iso_dates_are_not_day_month_swapped(orders: pd.DataFrame) -> None:
    cleaned = ActionExecutor().parse_datetime_columns(orders)
    column = "order_purchase_timestamp"
    assert pd.api.types.is_datetime64_any_dtype(cleaned[column])
    expected = pd.to_datetime(orders[column], format=ISO_FORMAT)
    assert (cleaned[column] == expected).all()


def test_day_first_dates_are_parsed() -> None:
    frame = pd.DataFrame({"tarih": ["02.10.2017", "24.07.2018", "13.01.2019"]})
    cleaned = ActionExecutor().parse_datetime_columns(frame)
    assert cleaned["tarih"].tolist() == [
        pd.Timestamp(2017, 10, 2), pd.Timestamp(2018, 7, 24), pd.Timestamp(2019, 1, 13),
    ]


def test_plain_text_is_not_parsed_as_date(orders: pd.DataFrame) -> None:
    cleaned = ActionExecutor().parse_datetime_columns(orders)
    for column in ("order_id", "order_status", "product_category_name"):
        assert not pd.api.types.is_datetime64_any_dtype(cleaned[column])


# --- Plan önerilerine veri koruma kontrolü ---------------------------------------------------------


def test_plan_cannot_drop_a_filled_informative_column(dirty: pd.DataFrame) -> None:
    executor = ActionExecutor()
    result = executor.execute_plan(dirty, [{"column": "Şehir", "action": "drop_column", "reason": "Gereksiz görünüyor."}])
    assert "Şehir" in result.columns and executor.audit_logs == []
    rejected = executor.rejected_actions[0]
    assert (rejected.column, rejected.action, rejected.plan_reason) == ("Şehir", "drop_column", "Gereksiz görünüyor.")
    assert "%100,0 kadarı dolu" in rejected.rejection


def test_plan_can_drop_empty_or_constant_columns(dirty: pd.DataFrame) -> None:
    executor = ActionExecutor()
    result = executor.execute_plan(dirty, [
        {"column": "Notlar", "action": "drop_column", "reason": "Boş."},
        {"column": "Sabit Sütun", "action": "drop_column", "reason": "Sabit."},
    ])
    assert "Notlar" not in result.columns and "Sabit Sütun" not in result.columns
    assert executor.rejected_actions == []
    assert "Plan gerekçesi: Sabit." in executor.audit_logs[1].reason


def test_plan_currency_parse_that_would_blank_values_is_rejected() -> None:
    frame = pd.DataFrame({"tutar": ["10 TL", "20 TL", "30 TL", "yok", "bilinmiyor"] * 10})
    executor = ActionExecutor()
    result = executor.execute_plan(frame, [{"column": "tutar", "action": "parse_currency"}])
    pd.testing.assert_frame_equal(result, frame)
    assert executor.rejected_actions[0].action == "parse_currency"
    assert "20 değeri boşaltırdı" in executor.rejected_actions[0].rejection


def test_autopilot_surfaces_rejected_plan_actions(monkeypatch, dirty: pd.DataFrame) -> None:
    from core.autopilot import AutopilotEngine
    from core.planner import AnalysisPlan, ColumnPlan, GeminiPlanner

    plan = AnalysisPlan(domain="x", problem_type="x", actions=[ColumnPlan(column="Harcama", action="drop_column", reason="LLM önerisi")])
    monkeypatch.setattr(GeminiPlanner, "create_plan", lambda self, frame, metadata=None: plan)
    result = AutopilotEngine().run_full_autopilot(dirty)
    assert "Harcama" in result.cleaned_frame.columns
    assert [item.column for item in result.rejected_actions] == ["Harcama"]


# --- Audit kanıtı: örnekler değişen satırlardan ---------------------------------------------------


def test_audit_samples_show_actual_changes(dirty: pd.DataFrame) -> None:
    executor = ActionExecutor()
    executor.strip_whitespace(dirty)
    log = executor.audit_logs[0]
    assert len(log.before_sample) == 5 and all(old != new for old, new in zip(log.before_sample, log.after_sample))
    assert all(dirty.loc[row, "Müşteri Adı"] == old for row, old in zip(log.sample_rows, log.before_sample))


def test_audit_samples_for_imputation_and_clipping() -> None:
    frame = pd.DataFrame({"x": [1.0, 2.0, None, 3.0, None, 4.0, 2.5, 3.5, 100.0, 2.0]})
    executor = ActionExecutor()
    filled = executor.impute_median(frame, "x")
    impute_log = executor.audit_logs[0]
    assert impute_log.sample_rows == [2, 4] and all(pd.isna(value) for value in impute_log.before_sample)
    executor.cap_outliers_iqr(filled, column="x")
    clip_log = executor.audit_logs[1]
    assert clip_log.sample_rows == [8] and clip_log.before_sample == [100.0]


def test_audit_samples_for_dropped_mostly_empty_column(dirty: pd.DataFrame) -> None:
    executor = ActionExecutor()
    executor.drop_high_null_columns(dirty)
    sparse = next(log for log in executor.audit_logs if log.column == "Neredeyse Boş")
    assert sparse.before_sample == ["var"] * 5 and sparse.sample_rows[0] >= 190


def test_unreadable_dates_are_logged_separately() -> None:
    """Regresyon: okunamayan tarihler boşalıyor ama audit kaydı bundan söz etmiyordu."""
    frame = pd.DataFrame({"tarih": ["2024-01-05"] * 85 + ["bilinmiyor"] * 15})
    executor = ActionExecutor()
    cleaned = executor.parse_datetime_columns(frame)
    converted, lost = executor.audit_logs
    assert (converted.affected_count, lost.affected_count) == (85, 15)
    assert lost.action == "Okunamayan tarihleri boş bırak" and set(lost.before_sample) == {"bilinmiyor"}
    assert "bilinmiyor" not in lost.reason  # gerekçe rapora girer, ham değer girmez
    assert int(cleaned["tarih"].isna().sum()) == 15


def test_whitespace_only_cells_become_missing() -> None:
    executor = ActionExecutor()
    cleaned = executor.strip_whitespace(pd.DataFrame({"şehir": ["Ankara", "   ", " İzmir ", None]}))
    assert cleaned["şehir"].isna().tolist() == [False, True, False, True]
    assert executor.audit_logs[0].affected_count == 2 and "1 hücre eksik değer sayıldı" in executor.audit_logs[0].reason


def test_saved_row_index_is_dropped_only_when_it_is_one() -> None:
    frame = pd.DataFrame({"Unnamed: 0": range(5), "Unnamed: 1": [3, 1, 4, 1, 5], "sıra": range(5)})
    executor = ActionExecutor()
    assert list(executor.drop_saved_index(frame).columns) == ["Unnamed: 1", "sıra"]
    assert [log.action for log in executor.audit_logs] == ["Satır numarasını kaldır"]
