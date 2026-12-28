"""Önceden tanımlı, deterministik veri temizleme eylemleri."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from core.columns import (
    datetime_text_notes,
    is_identifier_name,
    is_text_series,
    numeric_text_ratio,
    parse_datetime_text,
    parse_numeric_text,
    text_columns,
)
from core.formatting import decimal_tr, integer_tr


class AuditLog(BaseModel):
    column: str
    action: str
    reason: str
    affected_count: int
    before_sample: list[Any] = Field(default_factory=list)
    after_sample: list[Any] = Field(default_factory=list)
    sample_rows: list[Any] = Field(default_factory=list)  # örneklerin geldiği satırlar (girdi indeksi)


_AUDIT_SAMPLES = 5


class RejectedAction(BaseModel):
    """İzin verilen ama veri koruma kontrolünden geçemeyen plan önerisi (uygulanmadı)."""

    column: str
    action: str
    plan_reason: str
    rejection: str


class ActionExecutor:
    def __init__(self) -> None:
        self.audit_logs: list[AuditLog] = []
        self.rejected_actions: list[RejectedAction] = []

    def _reject(self, column: str, action: str, plan_reason: str, rejection: str) -> None:
        self.rejected_actions.append(RejectedAction(
            column=str(column), action=action, plan_reason=plan_reason or "—", rejection=rejection,
        ))

    def _record(self, column: str, action: str, reason: str, count: int,
                before: pd.Series | list[Any], after: pd.Series | list[Any],
                changed: pd.Series | None = None, rows: list[Any] | None = None) -> None:
        """Değişikliği kaydeder. Örnekler, değişikliğin kanıtı olsun diye değişen satırlardan seçilir.

        `changed` verilmezse önce/sonra serilerinden hesaplanır; sütun silmede (sonrası boş) örnekler boş
        olmayan değerlerden alınır. `sample_rows`, örneklerin hangi satırlardan geldiğini gösterir.
        """
        sample_rows: list[Any] = list(rows or [])
        if isinstance(before, pd.Series) and isinstance(after, pd.Series) and len(after):
            if changed is None:
                old, new = before.astype(object), after.astype(object)
                changed = ~((old == new) | (old.isna() & new.isna()))
            index = changed[changed.fillna(False).astype(bool)].index[:_AUDIT_SAMPLES]
            before_sample, after_sample = before.loc[index].tolist(), after.loc[index].tolist()
            sample_rows = list(index)
        elif isinstance(before, pd.Series):
            values = before.dropna() if before.notna().any() else before
            before_sample, after_sample = values.head(_AUDIT_SAMPLES).tolist(), list(after[:_AUDIT_SAMPLES])
            sample_rows = sample_rows or list(values.head(_AUDIT_SAMPLES).index)
        else:
            before_sample, after_sample = list(before[:_AUDIT_SAMPLES]), list(after[:_AUDIT_SAMPLES])
        self.audit_logs.append(AuditLog(
            column=column, action=action, reason=reason, affected_count=int(count),
            before_sample=before_sample, after_sample=after_sample,
            sample_rows=[int(row) if isinstance(row, (int, np.integer)) else str(row) for row in sample_rows],
        ))

    def drop_saved_index(self, frame: pd.DataFrame) -> pd.DataFrame:
        """`to_csv` ile yanlışlıkla kaydedilmiş satır numarası sütununu (`Unnamed: 0`) kaldırır.

        Yalnızca adsız ve birer birer artan tam sayı sütunu hedeflenir. Kalırsa ölçü sanılır ve her satırı
        benzersiz yaptığı için mükerrer kayıtlar bulunamaz.
        """
        result = frame.copy()
        for column in list(result.columns):
            series = result[column]
            if (
                re.fullmatch(r"Unnamed: \d+", str(column)) and len(series) > 1
                and pd.api.types.is_integer_dtype(series) and bool((series.diff().iloc[1:] == 1).all())
            ):
                self._record(str(column), "Satır numarasını kaldır",
                             "Adsız sütun yalnızca kaydedilmiş satır numarası içerdiği için kaldırıldı.",
                             len(series), series, [])
                result = result.drop(columns=[column])
        return result

    def drop_constant_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        for column in list(result.columns):
            if result[column].nunique(dropna=False) <= 1:
                values = result[column]
                result = result.drop(columns=[column])
                self._record(str(column), "Sabit sütunu kaldır", "Tek değer içerdiği için kaldırıldı.",
                             len(frame), values, [])
        return result

    def drop_column(self, frame: pd.DataFrame, column: str, reason: str = "") -> pd.DataFrame:
        """Planın silme önerisini yalnızca %90'dan fazlası boş ya da sabit sütunlarda uygular.

        Aksiyonun izin listesinde olması önerinin veri açısından doğru olduğunu göstermez: dolu ve değişken
        bir sütun silinmez, öneri gerekçesiyle `rejected_actions` içine kaydedilir.
        """
        result = frame.copy()
        if column not in result.columns:
            return result
        series = result[column]
        missing = float(series.isna().mean())
        if missing > 0.90:
            explanation = f"%90'dan fazlası boş olduğu için kaldırıldı (eksik oranı %{decimal_tr(missing * 100)})."
        elif series.nunique(dropna=False) <= 1:
            explanation = "Tek değer içerdiği için kaldırıldı."
        else:
            self._reject(
                column, "drop_column", reason,
                f"Sütunun %{decimal_tr((1 - missing) * 100)} kadarı dolu ve {series.nunique()} farklı değer içeriyor; "
                "veri kaybını önlemek için yalnızca %90'dan fazlası boş veya sabit sütunlar silinir.",
            )
            return result
        if reason:
            explanation += f" Plan gerekçesi: {reason}"
        self._record(column, "Sütunu kaldır", explanation, len(result), series.dropna(), [])
        return result.drop(columns=[column])

    def drop_high_null_columns(self, frame: pd.DataFrame, threshold: float = 0.90) -> pd.DataFrame:
        result = frame.copy()
        for column in list(result.columns):
            if result[column].isna().mean() > threshold:
                self._record(str(column), "Boş sütunu kaldır", f"%{decimal_tr(threshold * 100, 0)}'dan fazlası boş olduğu için otomatik kaldırıldı.",
                             int(result[column].isna().sum()), result[column], [])
                result = result.drop(columns=[column])
        return result

    def remove_duplicates(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        mask = result.duplicated()
        count = int(mask.sum())
        if count:
            duplicates = result.loc[mask].head(_AUDIT_SAMPLES)
            self._record("Tüm sütunlar", "Mükerrerleri kaldır", "Tamamen aynı satırlar kaldırıldı.",
                         count, [" | ".join(map(str, row)) for row in duplicates.itertuples(index=False)], [],
                         rows=list(duplicates.index))
            result = result.loc[~mask].reset_index(drop=True)
        return result

    def strip_whitespace(self, frame: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
        result = frame.copy()
        columns = [column] if column else text_columns(result)
        for current_column in columns:
            if current_column not in result.columns:
                continue
            original = result[current_column].copy()
            stripped = original.map(lambda value: value.strip() if isinstance(value, str) else value)
            blank = original.notna() & (stripped == "").fillna(False).astype(bool)
            result[current_column] = stripped.mask(blank)
            changed = blank | (original.notna() & (original != stripped).fillna(False).astype(bool))
            if changed.any():
                reason = "Metin başı ve sonundaki boşluklar kaldırıldı."
                if blank.any():
                    reason += f" İçeriği olmayan {integer_tr(int(blank.sum()))} hücre eksik değer sayıldı."
                self._record(str(current_column), "Boşlukları temizle", reason, int(changed.sum()), original,
                             result[current_column], changed=changed)
        return result

    def blank_infinite_values(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Sonsuz değer (sıfıra bölme kalıntısı "inf") ölçüm değildir; ortalamayı ve modelleri bozar, eksik sayılır."""
        result = frame.copy()
        for column in result.select_dtypes(include="number").columns:
            infinite = result[column].isin([np.inf, -np.inf])
            if infinite.any():
                before = result[column].copy()
                result[column] = result[column].mask(infinite)
                self._record(str(column), "Sonsuz değerleri boş bırak",
                             "Sonsuz (inf) değer bir ölçüm değildir; eksik değer sayıldı.",
                             int(infinite.sum()), before, result[column], changed=infinite)
        return result

    def impute_median(self, frame: pd.DataFrame, column: str) -> pd.DataFrame:
        result = frame.copy()
        if column not in result.columns or not pd.api.types.is_numeric_dtype(result[column]):
            return result
        missing = result[column].isna()
        if missing.any():
            median = result[column].median()
            if pd.isna(median):
                return result
            before = result[column].copy()
            result[column] = result[column].fillna(median)
            self._record(column, "Eksikleri medyan ile doldur", "Sayısal eksikler sütun medyanı ile dolduruldu.",
                         int(missing.sum()), before, result[column], changed=missing)
        return result

    def impute_mode(self, frame: pd.DataFrame, column: str) -> pd.DataFrame:
        result = frame.copy()
        if column not in result.columns:
            return result
        missing = result[column].isna()
        modes = result[column].mode(dropna=True)
        if missing.any() and not modes.empty:
            before = result[column].copy()
            result[column] = result[column].fillna(modes.iloc[0])
            self._record(column, "Eksikleri mod ile doldur", "Eksikler en sık görülen değer ile dolduruldu.",
                         int(missing.sum()), before, result[column], changed=missing)
        return result

    def cast_categorical(self, frame: pd.DataFrame, column: str) -> pd.DataFrame:
        result = frame.copy()
        if column in result.columns and result[column].dtype != "category":
            before = result[column].copy()
            result[column] = result[column].astype("category")
            self._record(column, "Kategorik türe dönüştür", "Düşük kardinaliteli sütun kategorik yapıya çevrildi.",
                         len(result), before, result[column])
        return result

    def clean_currency_and_numeric_strings(self, frame: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
        """Tamamı sayı biçiminde olan metin sütunlarını sayıya çevirir.

        Değerlerin en az %90'ı sayı biçiminde olmalıdır; aksi halde kalanlar boşalırdı. Otomatik modda kimlik
        adlı sütunlara dokunulmaz. Plan bir sütunu açıkça verdiğinde eşik aynıdır; altında kalırsa öneri
        reddedilir ve gerekçesiyle kaydedilir.
        """
        result = frame.copy()
        explicit = column is not None
        threshold = 0.90
        columns = [column] if explicit else text_columns(result)
        for current_column in columns:
            if current_column not in result.columns or not is_text_series(result[current_column]):
                continue
            if not explicit and is_identifier_name(current_column):
                continue
            series = result[current_column]
            present = int(series.notna().sum())
            if not present or (not explicit and numeric_text_ratio(series) < threshold - 0.10):
                continue
            numbers, valid = parse_numeric_text(series)
            converted = int(valid.sum())
            if converted / present < threshold:
                if explicit:
                    self._reject(
                        current_column, "parse_currency", "",
                        f"Değerlerin yalnızca %{decimal_tr(converted / present * 100)} kadarı sayı biçiminde; "
                        f"dönüştürme {present - converted} değeri boşaltırdı.",
                    )
                continue
            reason = "Para birimi ve yerel sayı biçimi sayısala çevrildi."
            if converted < present:
                reason += f" Sayı biçiminde olmayan {present - converted} değer boş bırakıldı."
            result[current_column] = numbers
            self._record(str(current_column), "Para ve sayısal metinleri dönüştür", reason,
                         converted, series, result[current_column])
        return result

    def parse_datetime_columns(self, frame: pd.DataFrame, column: str | None = None) -> pd.DataFrame:
        result = frame.copy()
        columns = [column] if column else text_columns(result)
        for current_column in columns:
            if current_column not in result.columns:
                continue
            series = result[current_column]
            if pd.api.types.is_datetime64_any_dtype(series):
                continue
            parsed = parse_datetime_text(series)
            if parsed is None:
                continue
            valid = series.notna() & parsed.notna()
            unread = series.notna() & parsed.isna() & (series.astype(str).str.strip() != "")
            result[current_column] = parsed
            reason = " ".join(["Tarih biçimi standartlaştırıldı.", *datetime_text_notes(series)])
            self._record(str(current_column), "Tarihleri dönüştür", reason,
                         int(valid.sum()), series, result[current_column], changed=valid)
            if unread.any():
                # Ayrı kayıt: kaybolan değerler dönüştürülenlerin arasında gizlenmez, örnekleri audit'te görünür.
                self._record(str(current_column), "Okunamayan tarihleri boş bırak",
                             f"{integer_tr(int(unread.sum()))} değer sütunun tarih biçimine uymadığı için boş bırakıldı; "
                             "kaynak kayıtları inceleyin.",
                             int(unread.sum()), series, result[current_column], changed=unread)
        return result

    def cap_outliers_iqr(self, frame: pd.DataFrame, multiplier: float = 1.5,
                         column: str | None = None) -> pd.DataFrame:
        result = frame.copy()
        columns = [column] if column else list(result.select_dtypes(include=[np.number]).columns)
        for current_column in columns:
            if current_column not in result.columns:
                continue
            if is_identifier_name(current_column):
                continue
            series = result[current_column]
            q1, q3 = series.quantile([0.25, 0.75])
            iqr = q3 - q1
            if pd.isna(iqr) or iqr == 0:
                continue
            lower, upper = q1 - multiplier * iqr, q3 + multiplier * iqr
            mask = (series < lower) | (series > upper)
            if mask.any():
                before = series.copy()
                result[current_column] = series.clip(lower, upper)
                self._record(str(current_column), "Aykırı değerleri sınırla", "IQR yöntemiyle uç değerler sınırlandı.",
                             int(mask.sum()), before, result[current_column], changed=mask)
        return result

    def execute_plan(self, frame: pd.DataFrame, approved_actions: list[Any]) -> pd.DataFrame:
        """Onaylanan planı beyaz listedeki deterministik metotlarla sırayla uygular."""
        result = frame.copy()
        for item in approved_actions:
            if hasattr(item, "column") and hasattr(item, "action"):
                column, action = item.column, item.action
                reason = getattr(item, "reason", "")
                approved = True
            else:
                column = str(item.get("column", ""))
                action = str(item.get("action", "keep_as_is"))
                reason = str(item.get("reason", ""))
                approved = bool(item.get("onay", item.get("approved", True)))
            if not approved or action == "keep_as_is":
                continue
            if action == "drop_column":
                result = self.drop_column(result, column, reason)
            elif action == "parse_currency":
                result = self.clean_currency_and_numeric_strings(result, column)
            elif action == "parse_datetime":
                result = self.parse_datetime_columns(result, column)
            elif action == "impute_median":
                result = self.impute_median(result, column)
            elif action == "impute_mode":
                result = self.impute_mode(result, column)
            elif action == "cap_outliers_iqr":
                result = self.cap_outliers_iqr(result, column=column)
            elif action == "cast_categorical":
                result = self.cast_categorical(result, column)
            elif action == "strip_whitespace":
                result = self.strip_whitespace(result, column)
            else:
                raise ValueError(f"Desteklenmeyen plan aksiyonu: {action}")
        return result
