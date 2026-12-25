"""Sunum katmanı: sayı biçimi, tablo görünümü ve markdown kaçışı."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from core.formatting import (
    decimal_tr, display_frame, display_table, escape_markdown, metric_label, percent_tr, short_tr,
)


def test_rounded_negative_zero_has_no_sign() -> None:
    """Regresyon: korelasyon ısı haritasında -0,004 değeri "-0,00" yazılıyordu."""
    assert decimal_tr(-0.004, 2) == "0,00" and decimal_tr(-0.006, 2) == "-0,01"
    assert decimal_tr(np.float64(-1234.5)) == "-1.234,5" and decimal_tr(7) == "7,0"


@pytest.mark.parametrize(("value", "expected"), [
    (1043.27, "1.043"), (12.50, "12,5"), (3.0, "3"), (0.25, "0,25"), (100, "100"), (-0.001, "-0,001"), (0.0012345, "0,00123"),
    (0, "0"), (1_200_000, "1.200.000"), (8.0, "8"),
])
def test_short_numbers_for_sentences(value: float, expected: str) -> None:
    assert short_tr(value) == expected


def test_negative_percent_puts_the_sign_first() -> None:
    """Regresyon: rapor ve arayüz düşüşü "%-2,2" yazıyordu."""
    assert percent_tr(-0.0216) == "-%2,2" and percent_tr(0.5, 0) == "%50" and percent_tr(-0.0001) == "%0,0"


def test_table_stays_numeric_but_looks_turkish() -> None:
    """Regresyon: sayılar metne çevrildiği için tablo başlığına tıklanınca 9,5 değeri 10,2'nin üstüne sıralanıyordu."""
    frame = pd.DataFrame({"skor": [9.5, 10.2, np.nan], "adet": [1, 2, 3], "liste": [["a", 1.5], [], ["b"]],
                          "not": ["x", None, "z"]})
    table = display_table(frame)
    assert pd.api.types.is_float_dtype(table.data["skor"])
    html = table.to_html()
    assert ">10,200<" in html and ">a | 1,500<" in html and "nan" not in html and "None" not in html
    assert frame["liste"].iloc[0] == ["a", 1.5]


def test_table_falls_back_when_styler_cannot_render() -> None:
    repeated = pd.DataFrame([[1.5, 2.5]], columns=["a", "a"])
    assert display_table(repeated).iloc[0].tolist() == ["1,500", "2,500"]
    large = pd.DataFrame(np.zeros((60_000, 2)), columns=["a", "b"])
    assert isinstance(display_table(large), pd.DataFrame)
    assert display_frame(large.head(1)).iloc[0, 0] == "0,000"


def test_column_names_do_not_become_markdown() -> None:
    """Regresyon: "Price ($)" ve "Cost ($)" aynı cümlede geçince aradaki metin LaTeX olarak çiziliyordu."""
    assert escape_markdown("Price ($) ile Cost ($)") == r"Price (\$) ile Cost (\$)"
    assert escape_markdown("birim_fiyat ile *puan* [x] _gizli_") == r"birim_fiyat ile \*puan\* \[x\] \_gizli\_"
    assert escape_markdown(ValueError("a~b")) == r"a\~b"


def test_unknown_metric_names_are_kept() -> None:
    assert metric_label("R2 Score") == "R²" and metric_label("MAE") == "MAE"
