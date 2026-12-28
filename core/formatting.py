"""Veriyi değiştirmeden Türkçe sayı ve grafik sunumu."""

from __future__ import annotations

import math
import re
from numbers import Integral, Real
from typing import Any

import pandas as pd

_TR_SEPARATORS = str.maketrans({",": ".", ".": ","})

# Hesap katmanı sütunları İngilizce adla tutar; kullanıcı yalnızca bu karşılıkları görür.
PROBLEM_LABELS = {"Classification": "Sınıflandırma", "Regression": "Regresyon"}
METRIC_LABELS = {
    "Accuracy": "Doğruluk",
    "F1-Score (Weighted)": "Ağırlıklı F1",
    "F1-Score (Macro)": "Makro F1",
    "R2 Score": "R²",
    "CV F1-Score (Weighted) (ort.)": "Çapraz doğrulama F1",
    "CV F1-Score (Macro) (ort.)": "Çapraz doğrulama makro F1",
    "CV R2 Score (ort.)": "Çapraz doğrulama R²",
    "CV std": "Std. sapma",
}

_STYLER_CELLS = 100_000


def metric_label(name: str) -> str:
    """Model metriğinin Türkçe adı; karşılığı olmayan ad (MAE, RMSE) olduğu gibi kalır."""
    return METRIC_LABELS.get(name, name)


def decimal_tr(value: float, digits: int = 1) -> str:
    # "z": yuvarlanınca sıfır olan eksi değer "-0,00" değil "0,00" yazılır.
    return f"{float(value):z,.{digits}f}".translate(_TR_SEPARATORS)


def percent_tr(ratio: float, digits: int = 1) -> str:
    """Oranı Türkçe yüzdeye çevirir; eksi işareti yüzde işaretinden önce gelir: -0,022 → `-%2,2`."""
    text = decimal_tr(ratio * 100, digits)
    return f"-%{text[1:]}" if text.startswith("-") else f"%{text}"


def short_tr(value: float) -> str:
    """Cümle içinde okunur sayı: büyük değerde ondalık yok, küçük değerde üç anlamlı basamak, gereksiz sıfır yok."""
    size = abs(float(value))
    digits = 0 if size >= 1_000 else 2 if size >= 1 or size == 0 else min(8, 2 - math.floor(math.log10(size)))
    text = decimal_tr(value, digits)
    return text.rstrip("0").rstrip(",") if "," in text else text


def escape_markdown(text: str) -> str:
    """Veriden gelen metni Streamlit'te olduğu gibi gösterir.

    "Price ($)" ve "Cost ($)" aynı cümlede geçince aradaki metin LaTeX formülüne dönüşür; `*`, `[` ve
    kelime kenarındaki `_` de biçim değiştirir. Kelime içindeki `_` (birim_fiyat) zaten düz okunur.
    """
    return re.sub(r"([\\`*\[\]$~]|(?<!\w)_|_(?!\w))", r"\\\1", str(text))


def integer_tr(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def _cell(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return ""
    if isinstance(value, Real) and not isinstance(value, (Integral, bool)):
        return "" if pd.isna(value) else decimal_tr(value, 3)
    if isinstance(value, (list, tuple)):
        return " | ".join(str(_cell(item)) for item in value)
    return value


def display_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Tablonun metne çevrilmiş sunum kopyası; hesaplama ve CSV'deki sayısal tipler korunur."""
    return frame.map(_cell)


def display_table(frame: pd.DataFrame) -> Any:
    """Arayüz tablosu: hücreler Türkçe görünür ama değerler sayı kalır.

    Metne çevrilmiş sayılar başlığa tıklanınca metin gibi sıralanır ("9,5", "10,2"den büyük çıkar). Biçim bu
    yüzden pandas Styler ile yalnızca görünüme verilir. Styler tekrarlanan etiketleri ve çok büyük tabloları
    desteklemez; o durumda metin kopyası gösterilir.
    """
    if frame.size > _STYLER_CELLS or not (frame.columns.is_unique and frame.index.is_unique):
        return display_frame(frame)
    listed = frame.copy()
    for column in listed.columns:
        if listed[column].map(lambda value: isinstance(value, (list, tuple))).any():
            listed[column] = listed[column].map(_cell)
    return listed.style.format(_cell)


def localize_figure(figure: Any, *, light: bool = False) -> Any:
    """Bağımsız sunum kopyasında eksen, renk ölçeği ve hücre metinlerini yerelleştirir."""
    import plotly.graph_objects as go

    result = go.Figure(figure)
    result.update_layout(separators=",.")
    if light:
        result.update_layout(template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
                             font_color="#16202e")
    for trace in result.data:
        if trace.type == "heatmap" and trace.z is not None:
            trace.text = [[decimal_tr(float(value), 2) for value in row] for row in trace.z]
            trace.texttemplate = "%{text}"
        if trace.type == "parcoords":
            for dimension in trace.dimensions:
                values = pd.Series(dimension.values).dropna()
                if not values.empty:
                    low, high = float(values.min()), float(values.max())
                    ticks = [low + (high - low) * index / 4 for index in range(5)]
                    dimension.tickvals = ticks
                    dimension.ticktext = [decimal_tr(value, 2) for value in ticks]
    return result
