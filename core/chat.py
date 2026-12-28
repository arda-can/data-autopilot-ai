"""Güvenli doğal dil veri sorgulama ve Plotly görselleştirme motoru.

LLM (ya da anahtar yoksa kurallı ayrıştırıcı) yalnızca `StructuredDataQuery` planı üretir. Plan,
sütun ve tip doğrulamasından geçtikten sonra önceden yazılmış pandas işlemleriyle çalıştırılır;
`eval`/`DataFrame.query` gibi metin yorumlayan hiçbir yol yoktur. Her cevap için eşdeğer pandas ve
SQL kodu yalnızca gösterim amacıyla üretilir, çalıştırılmaz.
"""

from __future__ import annotations

import pandas as pd
import plotly.express as px
from pydantic import BaseModel

from core.chat_parser import AGG_TR, GRAIN_LABELS, QueryFilter, QuestionParser, StructuredDataQuery, names_a_person
from core.columns import is_text_series, parse_numeric_text
from core.formatting import decimal_tr, integer_tr, localize_figure
from core.metadata import DatasetMetadataCard, MetadataGenerator
from core.planner import GEMINI_MODEL, PlanOrigin, failure_reason, request_structured

__all__ = ["DataChatEngine", "QueryCode", "QueryFilter", "StructuredDataQuery"]

MONTHS_TR = ("Ocak", "Şubat", "Mart", "Nisan", "Mayıs", "Haziran",
             "Temmuz", "Ağustos", "Eylül", "Ekim", "Kasım", "Aralık")
_WEEKDAYS = ("Pazartesi", "Salı", "Çarşamba", "Perşembe", "Cuma", "Cumartesi", "Pazar")
_PERIODS = {"day": "D", "week": "W-SUN", "month": "M", "year": "Y"}
_SQL_AGG = {"mean": "AVG", "sum": "SUM", "count": "COUNT", "min": "MIN", "max": "MAX"}


class QueryCode(BaseModel):
    """Cevabın nasıl hesaplandığı: eşdeğer pandas ve SQL (yalnızca gösterim, çalıştırılmaz)."""

    filters: list[str]
    rows_used: int
    pandas: str
    sql: str


_DESCRIBE_TR = {
    "count": "Dolu kayıt", "unique": "Farklı değer", "top": "En sık değer", "freq": "En sık değerin sayısı",
    "mean": "Ortalama", "std": "Std. sapma", "min": "En küçük", "25%": "%25", "50%": "Medyan", "75%": "%75",
    "max": "En büyük",
}


def _result_name(label: str, group: str) -> str:
    """Sonuç sütununun adı; gruplanan sütun da aynı adı taşıyorsa ("Sayı", "Değer") ayrıştırılır."""
    return label if label != group else f"{label} (sonuç)"


class DataChatEngine:
    """LLM'i yalnızca doğrulanmış sorgu planı üretmek için kullanan motor."""

    def __init__(self, api_key: str | None = None, model: str = GEMINI_MODEL) -> None:
        self.api_key = api_key.strip() if api_key else ""
        self.model = model
        self.origin = PlanOrigin(source="yerel kurallar", reason="Henüz soru sorulmadı.")

    def answer(
        self,
        frame: pd.DataFrame,
        question: str,
        metadata: DatasetMetadataCard | None = None,
    ) -> tuple[pd.DataFrame, str, object, StructuredDataQuery]:
        if not isinstance(frame, pd.DataFrame) or frame.empty:
            raise ValueError("Sorgulama için boş olmayan bir pandas DataFrame gereklidir.")
        if not question.strip():
            raise ValueError("Lütfen bir veri sorusu yazın.")
        card = metadata or MetadataGenerator().generate(frame)
        query = self._plan(question, card, frame)
        filtered, descriptions = self.apply_filters(frame, query)
        periods = self._period_count(frame, query) if query.per_grain else None
        result, summary, figure = self._execute(filtered, query, periods)
        if descriptions:
            summary = f"{summary} Filtre: {'; '.join(descriptions)} ({integer_tr(len(filtered))} kayıt)."
        return result, summary, localize_figure(figure), query

    # --- Planlama ----------------------------------------------------------------------------

    def _plan(
        self,
        question: str,
        card: DatasetMetadataCard,
        frame: pd.DataFrame,
    ) -> StructuredDataQuery:
        if not self.api_key:
            self.origin = PlanOrigin(source="yerel kurallar", reason="Gemini API anahtarı girilmedi.")
            return self._fallback(question, frame)
        if names_a_person(frame, question):
            self.origin = PlanOrigin(
                source="yerel kurallar", reason="Soruda bir kişiye ait bilgi geçtiği için soru Gemini'ye gönderilmedi.",
            )
            return self._fallback(question, frame)
        try:
            query = self._validate_columns(
                request_structured(self.api_key, self.model, self._build_prompt(question, card), StructuredDataQuery),
                frame,
            )
        except Exception as exc:  # SDK hataları ve geçersiz sütun seçen planlar
            self.origin = PlanOrigin(
                source="yerel kurallar", error=True,
                reason=f"Gemini sorgu planı kullanılamadı ({failure_reason(exc)}); yerel ayrıştırıcı kullanıldı.",
            )
            return self._fallback(question, frame)
        self.origin = PlanOrigin(source="Gemini", reason=f"{self.model} sorgu planı doğrulandı.")
        return query

    @staticmethod
    def _build_prompt(question: str, card: DatasetMetadataCard) -> str:
        """LLM'e giden metin: soru da metadata gibi PII maskesinden geçer."""
        return (
            "Türkçe kullanıcı sorusunu yalnızca aşağıdaki KVKK/PII maskeli "
            "metadata ile analiz et. Ham veri isteme veya üretme. Sadece "
            "doğrulanmış StructuredDataQuery JSON'u döndür. Koşullar `filters` içinde "
            "(tarihler YYYY-MM-DD; hariç tutma `!=`; boş/dolu `is_null`/`not_null`; tarih sütununda hafta sonu/içi `weekend`/`workday`), zaman kırılımı `time_trend` + `time_col` + `time_grain` ile "
            "verilir. Oran için agg_func `share` + `share_value`, farklı değer sayısı için `nunique`, en düşükten "
            "sıralama için `ascending` kullan. İki tarih arasındaki gün sayısı için bitiş tarihini `target_col`, başlangıcı "
            "`since_col` olarak ver. “Günde ortalama kaç kayıt / ne kadar ciro” için agg_func `count`/`nunique`/`sum` + `time_col` + "
            "`per_grain`; haftanın günleri için time_grain `weekday` kullan. Soru bu verilerle yanıtlanamıyorsa sütun uydurma.\n"
            f"Kullanıcı sorusu: {MetadataGenerator.mask_pii(question)}\n"
            f"Metadata: {card.model_dump_json()}"
        )

    @staticmethod
    def _fallback(question: str, frame: pd.DataFrame) -> StructuredDataQuery:
        return QuestionParser(frame, question).parse()

    @staticmethod
    def _validate_columns(query: StructuredDataQuery, frame: pd.DataFrame) -> StructuredDataQuery:
        columns = {str(column) for column in frame.columns}
        names = [query.group_col, query.target_col, query.time_col, query.since_col, *[item.column for item in query.filters]]
        for name in names:
            if name is not None and name not in columns:
                raise ValueError(f"Plan sütun içermiyor veya geçersiz sütun seçti: {name}")
        if query.agg_func == "share" and (query.target_col is None or query.share_value is None):
            raise ValueError("Oran hesabı için sütun ve sayılacak değer gerekir.")
        if query.agg_func == "nunique" and query.target_col is None:
            raise ValueError("Farklı değer sayısı için bir sütun gerekir.")
        if query.operation == "time_trend" and (
            query.time_col is None or not pd.api.types.is_datetime64_any_dtype(frame[query.time_col])
        ):
            raise ValueError("Zaman kırılımı için geçerli bir tarih sütunu gerekir.")
        for item in query.filters:
            if item.operator in ("weekend", "workday") and not pd.api.types.is_datetime64_any_dtype(frame[item.column]):
                raise ValueError(f"“{item.column}” tarih sütunu değil; hafta sonu koşulu uygulanamaz.")
        if query.since_col is not None:
            if query.target_col is None or query.since_col == query.target_col or not all(
                pd.api.types.is_datetime64_any_dtype(frame[name]) for name in (query.target_col, query.since_col)
            ):
                raise ValueError("Süre hesabı için iki farklı tarih sütunu gerekir.")
            if query.operation not in ("groupby_agg", "time_trend") or query.agg_func in ("share", "nunique", "count"):
                raise ValueError("Süre yalnızca ortalama, medyan, toplam, en kısa ve en uzun olarak hesaplanır.")
        if query.per_grain is not None and (
            query.operation != "groupby_agg" or query.agg_func not in ("count", "nunique", "sum") or query.group_col
            or query.since_col or (query.agg_func == "count") != (query.target_col is None)
            or query.time_col is None or not pd.api.types.is_datetime64_any_dtype(frame[query.time_col])
        ):
            raise ValueError("Dönem başına ortalama yalnızca kırılımsız sayım ya da toplam ve bir tarih sütunuyla hesaplanır.")
        if query.group_col is not None and MetadataGenerator.is_contact_column(frame[query.group_col], query.group_col):
            raise ValueError(
                f"“{query.group_col}” kişisel veri içerdiği için değerleri listelenmez; müşteri numarasına göre sorabilirsiniz."
            )
        return query

    # --- Filtreler ---------------------------------------------------------------------------

    @staticmethod
    def _typed_value(series: pd.Series, raw: str, column: str):
        if pd.api.types.is_datetime64_any_dtype(series):
            try:
                return pd.Timestamp(raw)
            except ValueError as exc:
                raise ValueError(f"“{column}” için geçersiz tarih: {raw}") from exc
        if pd.api.types.is_bool_dtype(series):
            return raw.strip().lower() in ("true", "1", "evet", "yes")
        if pd.api.types.is_numeric_dtype(series):
            value = parse_numeric_text(pd.Series([raw]))[0].iloc[0]
            if pd.isna(value):
                raise ValueError(f"“{column}” sayısal; “{raw}” sayı değil.")
            return float(value)
        return raw

    def apply_filters(self, frame: pd.DataFrame, query: StructuredDataQuery) -> tuple[pd.DataFrame, list[str]]:
        """Filtreleri tipleri doğrulanmış maskelerle uygular; girdiyi değiştirmez."""
        self._validate_columns(query, frame)
        mask = pd.Series(True, index=frame.index)
        descriptions: list[str] = []
        for item in query.filters:
            series = frame[item.column]
            if item.operator in ("is_null", "not_null"):
                mask &= series.isna() if item.operator == "is_null" else series.notna()
                descriptions.append(f"{item.column} {'boş' if item.operator == 'is_null' else 'dolu'}")
                continue
            if item.operator in ("weekend", "workday"):
                weekend = item.operator == "weekend"
                mask &= (series.dt.dayofweek >= 5) if weekend else (series.dt.dayofweek < 5)
                descriptions.append(f"{item.column} {'hafta sonu' if weekend else 'hafta içi'}")
                continue
            if item.operator == "in":
                if not item.values:
                    raise ValueError(f"“{item.column}” için liste filtresi boş.")
                values = [self._typed_value(series, value, item.column) for value in item.values]
                mask &= series.isin(values)
                descriptions.append(f"{item.column} ∈ {{{', '.join(item.values)}}}")
                continue
            value = self._typed_value(series, item.value, item.column)
            if item.operator not in ("==", "!=") and is_text_series(series):
                raise ValueError(f"“{item.column}” metin sütunu; “{item.operator}” karşılaştırması yapılamaz.")
            comparisons = {
                # SQL'deki <> gibi: boş değer "eşit değil" koşulunu sağlamaz (pandas'ta NaN != x True olurdu).
                "==": series == value, "!=": (series != value) & series.notna(), ">": series > value,
                ">=": series >= value, "<": series < value, "<=": series <= value,
            }
            mask &= comparisons[item.operator].fillna(False)
            shown = value.strftime("%d.%m.%Y") if isinstance(value, pd.Timestamp) else (
                decimal_tr(value, 2).rstrip("0").rstrip(",") if isinstance(value, float) else value
            )
            descriptions.append(f"{item.column} {item.operator} {shown}")
        filtered = frame[mask]
        if query.filters and filtered.empty:
            raise ValueError(f"Filtrelere uyan kayıt yok: {'; '.join(descriptions)}.")
        return filtered, descriptions

    # --- Çalıştırma --------------------------------------------------------------------------

    @staticmethod
    def _period_labels(periods: pd.Series, grain: str) -> pd.Series:
        if grain == "weekday":
            return periods.map(lambda day: _WEEKDAYS[day])
        if grain == "month":
            return periods.map(lambda stamp: f"{MONTHS_TR[stamp.month - 1]} {stamp.year}")
        if grain == "year":
            return periods.map(lambda stamp: str(stamp.year))
        if grain == "week":
            return periods.map(lambda stamp: f"{stamp:%d.%m.%Y} haftası")
        return periods.map(lambda stamp: f"{stamp:%d.%m.%Y}")

    def _period_count(self, frame: pd.DataFrame, query: StructuredDataQuery) -> int:
        """Dönem başına ortalamanın paydası: tarih koşullarına uyan ilk ve son kayıt arasındaki bütün dönemler.

        Diğer koşullar (ör. şehir) paydayı küçültmez; o şehirde kayıt olmayan gün de sıfır kayıtlı bir gündür.
        """
        own = [item for item in query.filters if item.column == query.time_col]
        stamps = self.apply_filters(frame, query.model_copy(update={"filters": own}))[0][query.time_col].dropna()
        if stamps.empty:
            raise ValueError(f"“{query.time_col}” sütununda dönem sayısını hesaplamak için tarih yok.")
        days = pd.Series(pd.date_range(stamps.min().normalize(), stamps.max().normalize()))
        for item in own:
            if item.operator in ("weekend", "workday"):
                days = days[(days.dt.dayofweek >= 5) == (item.operator == "weekend")]
        return int(days.dt.to_period(_PERIODS[query.per_grain]).nunique())

    def _measure(self, frame: pd.DataFrame, query: StructuredDataQuery) -> tuple[pd.Series, str]:
        """(toplulaştırılacak seri, pandas işlevi). Oran, 0/100 göstergesinin ortalamasıdır; boşlar paydaya girmez."""
        series = frame[query.target_col]
        if query.since_col is not None:
            return (series.dt.normalize() - frame[query.since_col].dt.normalize()).dt.days.astype(float), query.agg_func
        if query.agg_func == "share":
            hits = series == self._typed_value(series, query.share_value or "", query.target_col)
            return hits.astype(float).where(series.notna()) * 100, "mean"
        if query.agg_func in ("count", "nunique"):
            return series, query.agg_func
        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
            raise ValueError(f"“{query.target_col}” sayısal olmadığı için {AGG_TR[query.agg_func]} hesaplanamaz.")
        return series, query.agg_func

    @staticmethod
    def _format_value(value: float, query: StructuredDataQuery) -> str:
        if query.agg_func == "share":
            return f"%{decimal_tr(value, 2)}"
        if query.since_col is not None:
            return f"{integer_tr(int(value)) if query.agg_func in ('min', 'max') else decimal_tr(value, 2)} gün"
        if query.per_grain is not None:
            return decimal_tr(value, 2)
        return integer_tr(int(value)) if query.agg_func in ("count", "nunique") else decimal_tr(value, 2)

    def _execute(
        self, frame: pd.DataFrame, query: StructuredDataQuery, periods: int | None = None,
    ) -> tuple[pd.DataFrame, str, object]:
        group = query.group_col
        target = query.target_col
        if query.operation == "time_trend":
            grain = query.time_grain or "month"
            stamps = frame[query.time_col].dropna()
            keys = stamps.dt.dayofweek if grain == "weekday" else stamps.dt.to_period(_PERIODS[grain]).dt.start_time
            if query.agg_func == "count" or target is None:
                values = keys.value_counts().sort_index()
                label = "Kayıt Sayısı"
            else:
                measure, function = self._measure(frame.loc[stamps.index], query)
                values = measure.groupby(keys).agg(function).sort_index()
                label = "Oran (%)" if query.agg_func == "share" else "Süre (gün)" if query.since_col else "Değer"
            result = pd.DataFrame({"Dönem": self._period_labels(pd.Series(values.index), grain).to_numpy(),
                                   label: values.to_numpy()})
            axis = {"y": values.to_numpy(), "title": query.explanation, "labels": {"x": "Dönem", "y": label}}
            figure = (px.bar(x=result["Dönem"], **axis) if grain == "weekday"
                      else px.line(x=values.index, markers=True, **axis))
            summary = query.explanation
            known = values.dropna()
            if len(known) > 1:
                shown = self._period_labels(pd.Series([known.idxmax(), known.idxmin()]), grain).tolist()
                counting = query if label != "Kayıt Sayısı" else query.model_copy(update={"agg_func": "count"})
                summary += (f" En yüksek: {shown[0]} ({self._format_value(known.max(), counting)}), "
                            f"en düşük: {shown[1]} ({self._format_value(known.min(), counting)}).")
            return result, summary, figure
        if query.operation == "correlation":
            result = frame.select_dtypes(include="number").corr().round(3)
            return result, query.explanation, px.imshow(result, text_auto=True, color_continuous_scale="RdBu_r")
        if query.operation == "describe":
            described = frame if target is None else frame[[target]]
            result = described.describe(include="all").transpose().rename(columns=_DESCRIBE_TR)
            result.insert(0, "Sütun", result.index)
            result = result.reset_index(drop=True)
            return result, query.explanation, px.bar(result, x="Sütun", y="Dolu kayıt", title="Sütun istatistikleri")
        if query.operation == "histogram":
            histogram_col = target or group
            if histogram_col is None or histogram_col not in frame:
                raise ValueError("Histogram için geçerli bir hedef veya grup sütunu gerekir.")
            values = frame[histogram_col].dropna()
            if pd.api.types.is_numeric_dtype(values):
                bin_count = min(10, max(1, values.nunique()))
                bins = pd.cut(values, bins=bin_count, include_lowest=True, duplicates="drop")
                result = bins.value_counts(sort=False).rename_axis("Aralık").reset_index(name="Sayı")
                # Yalnızca sunum etiketleri değişir; pd.cut sınırları ve frekanslar korunur.
                result["Aralık"] = result["Aralık"].map(
                    lambda interval: f"({interval.left:,.3f} … {interval.right:,.3f}]".translate(
                        str.maketrans({",": ".", ".": ","})
                    )
                )
            else:
                result = values.value_counts().rename_axis(histogram_col).reset_index(
                    name=_result_name("Sayı", histogram_col))
            figure = px.histogram(
                frame[[histogram_col]].dropna(),
                x=histogram_col,
                title=query.explanation,
            )
            return result, query.explanation, figure
        if query.operation == "groupby_agg" and group is None:
            if target is None and query.agg_func != "count":
                raise ValueError("Hesaplama için hedef sütun gerekir.")
            suffix = ""
            if query.per_grain:
                periods = periods or self._period_count(frame, query.model_copy(update={"filters": []}))
                unit = GRAIN_LABELS[query.per_grain]
                dated = frame[frame[query.time_col].notna()]
                if target is None:
                    total, name = len(dated), f"{unit} başına kayıt sayısı"
                else:
                    keys = dated[query.time_col].dt.to_period(_PERIODS[query.per_grain])
                    total = dated[target].groupby(keys).agg(query.agg_func).sum()
                    name = f"{unit} başına {'farklı' if query.agg_func == 'nunique' else 'toplam'} {target}"
                value = total / periods
                shown = decimal_tr(total, 2) if query.agg_func == "sum" else integer_tr(int(total))
                suffix = f" ({shown} ÷ {integer_tr(periods)} {unit}; kaydı olmayanlar dahil)"
                if len(dated) < len(frame):
                    suffix += f"; tarihi boş {integer_tr(len(frame) - len(dated))} kayıt hesaba girmedi"
            elif target is None:
                value, name = len(frame), "Kayıt sayısı"
            else:
                measure, function = self._measure(frame, query)
                value = measure.agg(function)
                name = {
                    "share": f"{target} = {query.share_value} (%)", "nunique": f"farklı {target}",
                }.get(query.agg_func, f"{AGG_TR[query.agg_func]} {target}")
                if query.since_col:
                    name = f"{AGG_TR[query.agg_func]} {target} − {query.since_col} (gün)"
            if pd.isna(value):
                raise ValueError(f"Seçilen kayıtlarda “{target}” değeri yok; hesap yapılamadı.")
            result = pd.DataFrame({"Ölçü": [name], "Değer": [value]})
            summary = f"{query.explanation} Sonuç: {self._format_value(value, query)}{suffix}."
            return result, summary, px.bar(result, x="Ölçü", y="Değer")
        if group is None or group not in frame:
            raise ValueError("Bu soru için geçerli bir grup sütunu bulunamadı.")
        if query.operation == "value_counts":
            counts = frame[group].value_counts(dropna=False, ascending=query.ascending)
            number = _result_name("Sayı", group)
            result = counts.head(query.limit).rename_axis(group).reset_index(name=number)
            figure = px.pie(result, names=group, values=number) if query.chart_type == "pie" else px.bar(result, x=group, y=number)
            return result, query.explanation + self._truncated(len(counts), query.limit), figure
        if query.operation == "top_n":
            if target is None or not pd.api.types.is_numeric_dtype(frame[target]):
                raise ValueError("En yüksek değer sorgusu için sayısal hedef sütun gerekir.")
            result = frame[[group, target]].dropna().sort_values(target, ascending=query.ascending).head(query.limit)
            return result, query.explanation, px.bar(result, x=group, y=target, title=query.explanation)
        if target is None:
            raise ValueError("Gruplu hesaplama için hedef sütun gerekir.")
        measure, function = self._measure(frame, query)
        label = _result_name(
            "Oran (%)" if query.agg_func == "share" else "Süre (gün)" if query.since_col else "Değer", group)
        grouped = measure.groupby(frame[group], dropna=False).agg(function).sort_values(ascending=query.ascending)
        result = grouped.head(query.limit).rename(label).rename_axis(group).reset_index()
        figure = px.line(result, x=group, y=label) if query.chart_type == "line" else px.bar(result, x=group, y=label)
        return result, query.explanation + self._truncated(len(grouped), query.limit), figure

    @staticmethod
    def _truncated(groups: int, limit: int) -> str:
        return f" {integer_tr(groups)} grubun ilk {limit} tanesi gösteriliyor." if groups > limit else ""

    # --- Şeffaflık ---------------------------------------------------------------------------

    def explain(self, frame: pd.DataFrame, query: StructuredDataQuery) -> QueryCode:
        """Cevabın eşdeğer pandas ve SQL kodu. Yalnızca gösterilir; hiçbir zaman çalıştırılmaz."""
        filtered, descriptions = self.apply_filters(frame, query)

        def sql_name(name: str) -> str:
            return '"' + name.replace('"', '""') + '"'

        def sql_value(column: str, raw: str) -> str:
            series = frame[column]
            if pd.api.types.is_bool_dtype(series):
                return str(self._typed_value(series, raw, column)).upper()
            if pd.api.types.is_numeric_dtype(series):
                return repr(self._typed_value(series, raw, column))
            if pd.api.types.is_datetime64_any_dtype(series):
                return f"TIMESTAMP '{pd.Timestamp(raw):%Y-%m-%d %H:%M:%S}'"
            return "'" + raw.replace("'", "''") + "'"

        def py_value(column: str, raw: str) -> str:
            series = frame[column]
            if pd.api.types.is_numeric_dtype(series):
                return repr(self._typed_value(series, raw, column))
            if pd.api.types.is_datetime64_any_dtype(series):
                return f"pd.Timestamp({pd.Timestamp(raw).date().isoformat()!r})"
            return repr(raw)

        py_conditions, sql_conditions = [], []
        for item in query.filters:
            if item.operator in ("is_null", "not_null"):
                empty = item.operator == "is_null"
                py_conditions.append(f"df[{item.column!r}].{'isna' if empty else 'notna'}()")
                sql_conditions.append(f"{sql_name(item.column)} IS {'NULL' if empty else 'NOT NULL'}")
            elif item.operator in ("weekend", "workday"):
                weekend = item.operator == "weekend"
                py_conditions.append(f"(df[{item.column!r}].dt.dayofweek {'>=' if weekend else '<'} 5)")
                sql_conditions.append(f"EXTRACT(ISODOW FROM {sql_name(item.column)}) {'>=' if weekend else '<'} 6")
            elif item.operator == "in":
                py_conditions.append(f"df[{item.column!r}].isin([{', '.join(py_value(item.column, v) for v in item.values)}])")
                sql_conditions.append(f"{sql_name(item.column)} IN ({', '.join(sql_value(item.column, v) for v in item.values)})")
            else:
                condition = f"(df[{item.column!r}] {item.operator} {py_value(item.column, item.value)})"
                if item.operator == "!=":
                    condition = f"({condition} & df[{item.column!r}].notna())"
                py_conditions.append(condition)
                sql_operator = "=" if item.operator == "==" else ("<>" if item.operator == "!=" else item.operator)
                sql_conditions.append(f"{sql_name(item.column)} {sql_operator} {sql_value(item.column, item.value)}")
        lines = ["df = veri"]
        if py_conditions:
            lines.append(f"df = df[{' & '.join(py_conditions)}]")
        where = f"\nWHERE {' AND '.join(sql_conditions)}" if sql_conditions else ""
        group, target, agg, limit = query.group_col, query.target_col, query.agg_func, query.limit

        order_sql = "ASC" if query.ascending else "DESC"
        # pandas kodunda toplulaştırılan seri: oran için 0/1 göstergesi, diğerlerinde sütunun kendisi.
        if agg == "share":
            lines.append(f"olcu = (df[{target!r}] == {py_value(target, query.share_value)}).astype(float)"
                         f".where(df[{target!r}].notna()) * 100")
        if query.since_col:
            lines.append(f"olcu = (df[{target!r}].dt.normalize() - df[{query.since_col!r}].dt.normalize()).dt.days")
        series_code, function = (
            ("olcu", "mean") if agg == "share" else ("olcu", agg) if query.since_col else (f"df[{target!r}]", agg)
        )

        def sql_agg(column: str) -> str:
            if agg == "share":
                name = sql_name(column)
                return (f"100.0 * AVG(CASE WHEN {name} IS NULL THEN NULL "
                        f"WHEN {name} = {sql_value(column, query.share_value)} THEN 1.0 ELSE 0.0 END)")
            if agg == "nunique":
                return f"COUNT(DISTINCT {sql_name(column)})"
            value = sql_name(column)
            if query.since_col:
                value = f"CAST({value} AS DATE) - CAST({sql_name(query.since_col)} AS DATE)"
            if agg == "median":
                return f"PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY {value})"
            return f"{_SQL_AGG[agg]}({value})"

        operation = query.operation
        if operation == "time_trend":
            grain = query.time_grain or "month"
            key = f"df[{query.time_col!r}].dt." + (
                "dayofweek" if grain == "weekday" else f"to_period({_PERIODS[grain]!r}).dt.start_time")
            if agg == "count" or target is None:
                lines.append(f"sonuc = {key}.value_counts().sort_index()")
                measure = "COUNT(*)"
            else:
                lines.append(f"sonuc = {series_code}.groupby({key}).agg({function!r}).sort_index()")
                measure = sql_agg(target)
            time = sql_name(query.time_col)
            truncated = f"EXTRACT(ISODOW FROM {time})" if grain == "weekday" else f"DATE_TRUNC('{grain}', {time})"
            sql = (f"SELECT {truncated} AS donem, {measure} AS deger\nFROM veri{where}"
                   f"{' AND ' if where else chr(10) + 'WHERE '}{sql_name(query.time_col)} IS NOT NULL"
                   f"\nGROUP BY donem\nORDER BY donem;")
        elif query.per_grain:
            time, grain = sql_name(query.time_col), query.per_grain
            own = [sql for sql, item in zip(sql_conditions, query.filters) if item.column == query.time_col]
            scope = f" WHERE {' AND '.join(own)}" if own else ""
            kind = next((item.operator for item in query.filters
                         if item.column == query.time_col and item.operator in ("weekend", "workday")), None)
            lines.append(f"donem_sayisi = {self._period_count(frame, query)}  # {GRAIN_LABELS[grain]}, kayıt olmayanlar dahil")
            if target is None:
                lines.append(f"sonuc = df[{query.time_col!r}].notna().sum() / donem_sayisi")
            else:
                lines.append(f"donem = df[{query.time_col!r}].dt.to_period({_PERIODS[grain]!r})")
                lines.append(f"sonuc = df[{target!r}].groupby(donem).agg({agg!r}).sum() / donem_sayisi")
            measure = "COUNT(*)" if target is None else sql_agg(target)
            sql = (f"SELECT SUM(donem.deger) * 1.0 / (\n  SELECT COUNT(DISTINCT DATE_TRUNC('{grain}', gun))\n"
                   f"  FROM GENERATE_SERIES((SELECT MIN({time}) FROM veri{scope})::date, "
                   f"(SELECT MAX({time}) FROM veri{scope})::date, INTERVAL '1 day') AS gun"
                   + (f"\n  WHERE EXTRACT(ISODOW FROM gun) {'>=' if kind == 'weekend' else '<'} 6" if kind else "")
                   + f"\n) AS deger\nFROM (\n  SELECT {measure} AS deger FROM veri{where.replace(chr(10), ' ')}"
                   f"{' AND ' if where else ' WHERE '}{time} IS NOT NULL\n  GROUP BY DATE_TRUNC('{grain}', {time})\n) AS donem;")
        elif operation == "groupby_agg" and group is None:
            lines.append("sonuc = len(df)" if target is None else f"sonuc = {series_code}.agg({function!r})")
            sql = f"SELECT {'COUNT(*)' if target is None else sql_agg(target)} AS deger\nFROM veri{where};"
        elif operation == "groupby_agg":
            lines.append(
                f"sonuc = {series_code}.groupby(df[{group!r}], dropna=False).agg({function!r})"
                f".sort_values(ascending={query.ascending}).head({limit})"
            )
            sql = (f"SELECT {sql_name(group)}, {sql_agg(target)} AS deger\nFROM veri{where}"
                   f"\nGROUP BY {sql_name(group)}\nORDER BY deger {order_sql} NULLS LAST\nLIMIT {limit};")
        elif operation == "value_counts":
            lines.append(f"sonuc = df[{group!r}].value_counts(dropna=False, ascending={query.ascending}).head({limit})")
            sql = (f"SELECT {sql_name(group)}, COUNT(*) AS sayi\nFROM veri{where}"
                   f"\nGROUP BY {sql_name(group)}\nORDER BY sayi {order_sql}\nLIMIT {limit};")
        elif operation == "top_n":
            lines.append(f"sonuc = df[[{group!r}, {target!r}]].dropna().sort_values({target!r}, ascending={query.ascending}).head({limit})")
            not_null = f"{sql_name(target)} IS NOT NULL AND {sql_name(group)} IS NOT NULL"
            sql = (f"SELECT {sql_name(group)}, {sql_name(target)}\nFROM veri"
                   f"{where + ' AND ' if where else chr(10) + 'WHERE '}{not_null}"
                   f"\nORDER BY {sql_name(target)} {order_sql}\nLIMIT {limit};")
        elif operation == "histogram":
            column = target or group
            lines.append(f"sonuc = pd.cut(df[{column!r}].dropna(), bins=10, include_lowest=True).value_counts(sort=False)")
            sql = (f"-- Yaklaşık karşılık: eşit genişlikte 10 aralık\n"
                   f"SELECT WIDTH_BUCKET({sql_name(column)}, (SELECT MIN({sql_name(column)}) FROM veri), "
                   f"(SELECT MAX({sql_name(column)}) FROM veri), 10) AS aralik, COUNT(*) AS sayi\n"
                   f"FROM veri{where}\nGROUP BY aralik\nORDER BY aralik;")
        elif operation == "correlation":
            lines.append("sonuc = df.select_dtypes(include='number').corr()")
            numeric = [str(c) for c in frame.select_dtypes(include="number").columns][:3]
            pairs = [f"CORR({sql_name(a)}, {sql_name(b)})" for i, a in enumerate(numeric) for b in numeric[i + 1:]]
            sql = ("-- Her sayısal sütun çifti için CORR(a, b)\n"
                   f"SELECT {', '.join(pairs) or 'NULL'}\nFROM veri{where};")
        else:
            lines.append(f"sonuc = df{'' if target is None else f'[[{target!r}]]'}.describe(include='all')")
            sql = f"-- Sütun başına COUNT, AVG, MIN, MAX\nSELECT COUNT(*) AS kayit_sayisi\nFROM veri{where};"
        return QueryCode(filters=descriptions, rows_used=len(filtered), pandas="\n".join(lines), sql=sql)
