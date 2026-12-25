"""Yerel (LLM'siz) sohbet ayrıştırıcısı: Türkçe soruyu doğrulanabilir bir sorgu planına çevirir.

İlkeler:

- Metin katlanarak karşılaştırılır (`core.columns.fold`): "İstanbul", "istanbul" ve "Istanbul" aynıdır. Katlama
  uzunluğu değiştirmediği için bulunan konumlar sorudaki konumlardır.
- Sütun adları kelime kelime ve Türkçe ekleriyle eşleşir ("şehirlere", "tutarı"); alt dize aranmaz.
- Her koşul (tarih, sayı, değer) soruda tükettiği yeri işaretler; hedef ve grup kalan metinde aranır.
- Anlaşılamayan koşul sessizce atlanmaz: yanlış bir cevap yerine Türkçe `ValueError` verilir. Sorudan
  çıkarılamayan ama makul bir seçim yapıldıysa seçim açıklamaya yazılır.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from core.columns import (
    POSITIVE_VALUES, fold, has_token, is_geo_coordinate_name, is_identifier_column, is_identifier_name, is_key_like,
    is_person_name_column, parse_numeric_text, value_text, vocabulary,
)
from core.customers import CUSTOMER_WORDS, ORDER_WORDS, amount_columns
from core.formatting import integer_tr

Operator = Literal["==", "!=", ">", ">=", "<", "<=", "in"]
TimeGrain = Literal["day", "week", "month", "year"]
AggFunc = Literal["mean", "sum", "count", "min", "max", "median", "nunique", "share"]

AGG_TR = {"mean": "ortalama", "sum": "toplam", "count": "kayıt sayısı", "min": "en düşük", "max": "en yüksek",
          "median": "medyan", "nunique": "farklı değer sayısı", "share": "oran"}
GRAIN_LABELS = {"day": "gün", "week": "hafta", "month": "ay", "year": "yıl"}
_MAX_FILTER_CATEGORIES = 50
_MAX_GROUP_VALUES = 50


class QueryFilter(BaseModel):
    """Tek bir filtre koşulu. Değerler metin olarak taşınır, sütun tipine göre çevrilir."""

    column: str
    operator: Operator = "=="
    value: str = ""
    values: list[str] = Field(default_factory=list)


class StructuredDataQuery(BaseModel):
    operation: Literal[
        "groupby_agg", "value_counts", "top_n", "describe",
        "correlation", "histogram", "time_trend",
    ]
    group_col: str | None = None
    target_col: str | None = None
    agg_func: AggFunc = "mean"
    share_value: str | None = None  # agg_func "share": target_col == share_value olan kayıtların yüzdesi
    chart_type: Literal[
        "bar", "pie", "line", "histogram", "box", "scatter", "heatmap",
    ] = "bar"
    limit: int = Field(default=10, ge=1, le=100)
    ascending: bool = False
    filters: list[QueryFilter] = Field(default_factory=list)
    time_col: str | None = None
    time_grain: TimeGrain | None = None
    explanation: str


# --- Kelime ve ek eşleştirme (katlanmış metinde) ------------------------------------------------

# Çoğul + iyelik + hâl + yapım ekleri: "şehir-ler-e", "tutar-ı-nı", "kategori-si-nde-ki". Ek listesi kapalıdır;
# "teslim" kelimesi "teslimat" ile eşleşmez.
_SUFFIX = (
    r"(?:l[ae]r)?(?:s?[iu]|[iu]m[iu]z)?(?:n?[iu]n|n?[ae]|n?[iu]|y[aeiu]|n?[dt][ae]n?|y?l[ae]|n?c[ae])?"
    r"(?:ki|l[iu]k?|s[iu]z)?"
)
_SOFTENED = {"k": "[kg]", "p": "[pb]", "t": "[td]"}
_IRREGULAR = {"sehir": "seh(?:ir|r)"}


@lru_cache(maxsize=4096)
def _word_pattern(token: str) -> str:
    """Sütun adındaki bir kelimenin sorudaki çekimli biçimleri."""
    if token.isdigit() or len(token) <= 2:
        return re.escape(token) + ("" if token.isdigit() else r"(?:l[ae]r\w{0,5})?")
    if token in _IRREGULAR:
        return _IRREGULAR[token] + _SUFFIX
    stem = re.sub(r"(?:s[iu]|[iu])$", "", token) if len(token) >= 4 else token
    if len(stem) < 3:
        stem = token
    ending = _SOFTENED.get(stem[-1])
    return re.escape(stem[:-1]) + (ending or re.escape(stem[-1])) + _SUFFIX


def _column_tokens(name: str) -> list[str]:
    spaced = re.sub(r"(?<=[a-zçğıöşü])(?=[A-ZÇĞİÖŞÜ])", " ", name)
    return re.findall(r"[0-9a-z]+", fold(spaced))


def _phrase(tokens: list[str]) -> str:
    return r"(?<![0-9a-z])" + r"[\s_\-]+".join(_word_pattern(token) for token in tokens) + r"(?![0-9a-z])"


@dataclass(frozen=True)
class _Mention:
    start: int
    end: int
    column: str
    tokens: int


@dataclass(frozen=True)
class _Period:
    start: int
    end: int
    first: pd.Timestamp
    after: pd.Timestamp  # dönemin bittiği an (hariç)


_MONTHS = ("ocak", "subat", "mart", "nisan", "mayis", "haziran",
           "temmuz", "agustos", "eylul", "ekim", "kasim", "aralik")
_MONTH = "|".join(_MONTHS)
_YEAR = r"(?:19|20)\d{2}"
_DATE_PATTERN = re.compile(
    rf"\b(?P<y1>{_YEAR})-(?P<m1>\d{{2}})(?:-(?P<d1>\d{{2}}))?\b"
    rf"|\b(?P<d2>\d{{1,2}})[./](?P<m2>\d{{1,2}})[./](?P<y2>{_YEAR})\b"
    rf"|\b(?:(?P<d3>\d{{1,2}})\s+)?(?P<n3>{_MONTH})\s+(?P<y3>{_YEAR})\b"
    rf"|\b(?P<y4>{_YEAR})\s+(?:yili\s+)?(?P<n4>{_MONTH})(?![a-z])"
    rf"|\b(?P<y5>{_YEAR})\b"
)
_CASE = r"(?:\s*['’]?\s*[a-z]{1,5}(?![a-z]))?"  # 2025'ten, 2024 yılından (yıl kelimesi ayrıca)
_YEAR_WORD = r"(?:\s+(?:yil|sene|ay)[a-z]{0,7})?"
_NUMBER = r"(\d+(?:[.,]\d+)*)"
_CURRENCY = r"(?:tl|₺|try|lira|usd|dolar|\$|eur|euro|avro|€)"
_UNIT = rf"(?:\s*({_CURRENCY}|%|[a-z]{{2,14}}))??"
_ABLATIVE = r"\s*['’]?\s*(?:[iu]?n?[dt][ae]n)"
_RELATIVE = {"gun": "days", "hafta": "weeks", "ay": "months", "yil": "years"}

_AGG_WORDS: tuple[tuple[str, AggFunc], ...] = (
    ("ortalama", "mean"), ("toplam", "sum"), ("medyan", "median"), ("ortanca", "median"),
    ("minimum", "min"), ("maksimum", "max"),
)
_SUPERLATIVE = re.compile(
    r"\ben\s+(yuksek|cok|fazla|buyuk|iyi|uzun|pahali|dusuk|az|kucuk|kotu|kisa|ucuz)(?![0-9a-z])|\btop\b|\bilk\b(?=\s+\d)"
)
_ASCENDING = {"dusuk", "az", "kucuk", "kotu", "kisa", "ucuz"}
_GRAINS = (
    ("day", r"gunluk|gun\s+gun|gunlere\s+gore|gun\s+bazinda|hangi\s+gun"),
    ("week", r"haftalik|haftalara\s+gore|hafta\s+bazinda|hangi\s+hafta"),
    ("month", r"aylik|ay\s+ay|aylara\s+gore|ay\s+bazinda|hangi\s+ay|zamanla|zaman\s+icinde|trend[a-z]*"),
    ("year", r"yillik|yil\s+yil|yillara\s+gore|yil\s+bazinda|hangi\s+yil"),
)
# Toplamı anlamsız olan ölçüler: "en yüksek puanlı şehir" puanların toplamına değil ortalamasına bakar.
_AVERAGED = vocabulary(
    "puan", "puanı", "skor", "skoru", "score", "rating", "oran", "oranı", "rate", "ratio", "yüzde", "yaş", "yaşı",
    "age", "fiyat", "fiyatı", "price", "sıcaklık", "temperature", "süre", "süresi", "duration", "hız", "nem",
)
_REVENUE_WORDS = ("ciro", "gelir", "hasilat", "kazanc", "kazandiran", "satis", "harcama", "harcayan")
_ENTITY_WORDS = CUSTOMER_WORDS | ORDER_WORDS
_ROW_WORDS = ("kayit", "satir")
_GENERIC_VALUES = {"evet", "hayir", "var", "yok", "true", "false", "yes", "no"}
# Üç harfli değerler ("Web", "Van", "VIP") sorudaki günlük kelimelerle karışmasın: bunlar yalnızca aynı yazımla eşleşir.
_SHORT_WORDS = {"ile", "her", "kac", "cok", "son", "ilk", "ama", "bir", "gun", "yil", "tum", "iki", "alt", "ust", "ana",
                "ara", "dis", "kar", "ben", "ise", "kim", "tek", "ort", "min", "max", "top", "adi", "yas"}
_LEFTOVER = re.compile(
    r"\b(?:uzeri[a-z]*|ustu[a-z]*|altinda[a-z]*|arasi[a-z]*|haric[a-z]*|disinda[a-z]*|once[a-z]*|sonra[a-z]*|"
    r"itibaren|beri|buyuk|kucuk)\b"
)
_NEGATION = r"\s*['’]?\s*(?:[a-z]{1,4}\s+)?(?:haric[a-z]*|disinda[a-z]*|olmayan[a-z]*|degil)\b"


class QuestionParser:
    """Tek bir sorunun planını çıkarır. Girdi verisini değiştirmez."""

    def __init__(self, frame: pd.DataFrame, question: str) -> None:
        self.frame = frame
        self.question = question
        self.text = fold(question)
        self.columns = [str(column) for column in frame.columns]
        self.dates = [c for c in self.columns if pd.api.types.is_datetime64_any_dtype(frame[c])]
        self.numeric = [
            c for c in self.columns
            if pd.api.types.is_numeric_dtype(frame[c]) and not pd.api.types.is_bool_dtype(frame[c])
        ]
        self.categorical = [c for c in self.columns if c not in self.numeric and c not in self.dates]
        self.consumed: list[tuple[int, int]] = []
        self.filters: list[QueryFilter] = []
        self.notes: list[str] = []
        self.compared: str | None = None  # soruda birden çok değeri sayılan sütun ("Ankara ve İzmir için")

    # --- Yardımcılar ---------------------------------------------------------------------------

    @property
    def remaining(self) -> str:
        text = self.text
        for start, end in self.consumed:
            text = text[:start] + " " * (end - start) + text[end:]
        return text

    def _consume(self, start: int, end: int) -> None:
        self.consumed.append((start, end))

    def _mentions(self, columns: list[str], text: str | None = None) -> list[_Mention]:
        """Tam adı geçen sütunlar; çakışan adlarda en uzunu kalır, sonuç konuma göre sıralıdır."""
        text = self.remaining if text is None else text
        found = []
        for column in columns:
            tokens = _column_tokens(column)
            if tokens:
                found += [_Mention(m.start(), m.end(), column, len(tokens)) for m in re.finditer(_phrase(tokens), text)]
        kept: list[_Mention] = []
        for item in sorted(found, key=lambda m: (-m.tokens, -(m.end - m.start), -len(m.column))):
            if all(item.end <= other.start or other.end <= item.start for other in kept):
                kept.append(item)
        return sorted(kept, key=lambda m: m.start)

    def _partial(self, columns: list[str], text: str, *, allow_entities: bool = False) -> _Mention | None:
        """Adının yalnızca bir bölümü geçen sütun ("puan" → `değerlendirme_puanı`); tek aday varsa."""
        best: dict[str, _Mention] = {}
        for column in columns:
            tokens = _column_tokens(column)
            for token in tokens if len(tokens) > 1 else []:
                if len(token) < 3 or (token in _ENTITY_WORDS and not allow_entities):
                    continue
                match = re.search(_phrase([token]), text)
                if match and column not in best:
                    best[column] = _Mention(match.start(), match.end(), column, 1)
        return next(iter(best.values())) if len(best) == 1 else None

    def _key_column(self, words: frozenset[str]) -> str | None:
        """Bir varlığın (müşteri, sipariş…) numara sütunu."""
        return next((
            c for c in self.columns
            if is_identifier_name(c) and not is_person_name_column(c) and is_key_like(self.frame[c])
            and has_token(c, words)
        ), None)

    def _entity(self, word: str) -> tuple[str, str | None] | None:
        """Sayılan şey: ("kayıt", None), ("müşteri", müşteri_no) ya da ("şehir", şehir); tanınmıyorsa None."""
        if any(re.fullmatch(_word_pattern(item), word) for item in _ROW_WORDS):
            return "kayıt", None
        for words in (CUSTOMER_WORDS, ORDER_WORDS):
            if any(re.fullmatch(_word_pattern(item), word) for item in words):
                return word, self._key_column(words)
        for column in self.columns:
            tokens = _column_tokens(column)
            if column in self.numeric and not is_identifier_name(column):
                continue
            core = [token for token in tokens if token not in ("id", "no", "kod", "kodu", "numara", "numarasi")]
            if len(core) == 1 and re.fullmatch(_word_pattern(core[0]), word) and not is_person_name_column(column):
                return column, column
        return None

    # --- Koşullar ------------------------------------------------------------------------------

    def _number(self, raw: str) -> float | None:
        value = parse_numeric_text(pd.Series([raw]))[0].iloc[0]
        return None if pd.isna(value) else float(value)

    def _measure_for(self, start: int, end: int, unit: str | None, bare_year: bool) -> str | None:
        """Sayısal koşulun ait olduğu sütun: birim, koşuldan önceki ad, sonraki ad, para birimi, tek ölçü."""
        mentions = self._mentions(self.numeric)
        before = [m for m in mentions if m.end <= start]
        if bare_year:  # "tutarı 2000'den büyük" sayıdır; "2018'de" değildir
            return before[-1].column if before and not self.text[before[-1].end:start].strip(" '’") else None
        currency = bool(unit and re.fullmatch(_CURRENCY, re.sub(r"d[ae]n$", "", unit)))
        if unit and not currency:
            named = [m for m in mentions if start <= m.start and m.end <= end]
            partial = named[0] if named else self._partial(self.numeric, " " * start + self.text[start:end])
            if partial:
                return partial.column
        money = amount_columns(self.frame)
        if currency and money:
            near = [m for m in before if m.column in money] or [m for m in mentions if m.start >= end and m.column in money]
            return near[-1].column if near else money[0]
        if before:
            self._consume(before[-1].start, before[-1].end)
            return before[-1].column
        partial = self._partial(self.numeric, self.remaining[:start])
        if partial:
            self._consume(partial.start, partial.end)
            return partial.column
        after = [m for m in mentions if m.start >= end and len(self.text[end:m.start].split()) <= 3]
        if after:
            return after[0].column
        measures = [c for c in self.numeric if not is_identifier_name(c) and not is_geo_coordinate_name(c)]
        return measures[0] if len(measures) == 1 else None

    def _add_number_filter(self, match: re.Match, unit: str | None, conditions: list[tuple[str, str]],
                           required: bool = True) -> None:
        numbers = [self._number(raw) for _, raw in conditions]
        if any(value is None for value in numbers):
            return
        bare_year = unit is None and all(re.fullmatch(_YEAR, raw) for _, raw in conditions)
        column = self._measure_for(match.start(), match.end(), unit, bare_year)
        if column is None:
            if bare_year or not required:
                return
            raise ValueError(
                f"“{self.question[match.start():match.end()].strip()}” koşulunun hangi sütuna ait olduğu anlaşılamadı. "
                f"Sütun adını da yazın; sayısal sütunlar: {', '.join(self.numeric) or 'yok'}."
            )
        self.filters += [
            QueryFilter(column=column, operator=operator, value=str(value))
            for (operator, _), value in zip(conditions, numbers)
        ]
        self._consume(match.start(), match.end())
        for mention in self._mentions([column]):
            if mention.end <= match.start() and not self.text[mention.end:match.start()].strip(" '’"):
                self._consume(mention.start, mention.end)

    def _numeric_filters(self) -> None:
        between = rf"{_NUMBER}{_UNIT}\s*(?:ile|ila|ve|-|–)\s*{_NUMBER}{_UNIT}\s+aras[a-z]*"
        for match in re.finditer(between, self.remaining):
            first, unit, second, second_unit = match.groups()
            self._add_number_filter(match, second_unit or unit, [(">=", first), ("<=", second)])
        above, below = r"(?:uzeri|ustu)", r"alti"
        for match in re.finditer(
            rf"{_NUMBER}{_UNIT}(?:\s*['’]?\s*n?[iu]n)?\s+(ve\s+)?({above}|{below})(?:n[a-z]*)?\b", self.remaining,
        ):
            raw, unit, inclusive, word = match.groups()
            operator = ">" if re.match(above, word) else "<"
            self._add_number_filter(match, unit, [(operator + ("=" if inclusive else ""), raw)])
        greater, smaller = "buyuk|fazla|yuksek|uzun|cok", "kucuk|az|dusuk|kisa"
        for match in re.finditer(
            rf"{_NUMBER}{_UNIT}{_ABLATIVE}\s+(daha\s+)?({greater}|{smaller})\b", self.remaining,
        ):
            raw, unit, _, word = match.groups()
            self._add_number_filter(match, unit, [(">" if word in greater.split("|") else "<", raw)])
        for match in re.finditer(rf"\ben\s+(az|fazla)\s+{_NUMBER}{_UNIT}(?![0-9a-z])", self.remaining):
            word, raw, unit = match.groups()
            # "en fazla 3 şehir" bir koşul değil sıralama isteğidir; sütun bulunamazsa koşul sayılmaz.
            self._add_number_filter(match, unit, [(">=" if word == "az" else "<=", raw)], required=False)
        for match in re.finditer(rf"(>=|<=|>|<|=)\s*{_NUMBER}", self.remaining):
            operator, raw = match.groups()
            self._add_number_filter(match, None, [("==" if operator == "=" else operator, raw)])
        for mention in self._mentions(self.numeric):
            match = re.compile(rf"\s*{_NUMBER}\s+olan[a-z]*\b").match(self.remaining, mention.end)
            if match and self._number(match.group(1)) is not None:
                self.filters.append(QueryFilter(column=mention.column, value=str(self._number(match.group(1)))))
                self._consume(mention.start, match.end())

    @staticmethod
    def _period(match: re.Match) -> _Period | None:
        parts = match.groupdict()
        year = next(int(parts[key]) for key in ("y1", "y2", "y3", "y4", "y5") if parts[key])
        name = parts["n3"] or parts["n4"]
        month = _MONTHS.index(name) + 1 if name else int(parts["m1"] or parts["m2"] or 0) or None
        day = int(parts["d1"] or parts["d2"] or parts["d3"] or 0) or None
        try:
            first = pd.Timestamp(year=year, month=month or 1, day=day or 1)
        except ValueError:
            return None
        step = pd.DateOffset(days=1) if day else (pd.DateOffset(months=1) if month else pd.DateOffset(years=1))
        return _Period(match.start(), match.end(), first, first + step)

    def _add_period(self, column: str, first: pd.Timestamp | None, after: pd.Timestamp | None) -> None:
        for operator, stamp in ((">=", first), ("<", after)):
            if stamp is not None:
                self.filters.append(QueryFilter(column=column, operator=operator, value=stamp.date().isoformat()))

    def _date_filters(self) -> None:
        text = self.remaining
        periods = [period for match in _DATE_PATTERN.finditer(text) if (period := self._period(match))]
        if not self.dates:
            year_column = next((c for c in self.numeric if has_token(c, vocabulary("yıl", "year"))), None)
            if periods and year_column:
                self.filters.append(QueryFilter(column=year_column, value=str(float(periods[0].first.year))))
                self._consume(periods[0].start, periods[0].end)
            elif periods:
                shown = self.question[periods[0].start:periods[0].end]
                raise ValueError(f"“{shown}” koşulu uygulanamadı: veride tarih sütunu yok.")
            return
        mention = next(iter(self._mentions(self.dates)), None)
        column = mention.column if mention else self.dates[0]
        if mention:
            self._consume(mention.start, mention.end)

        relative = re.search(r"\bson\s+(\d{1,3})\s+(gun|hafta|ay|yil)[a-z]*", text)
        if relative:
            last = self.frame[column].max().normalize() + pd.Timedelta(days=1)
            start = last - pd.DateOffset(**{_RELATIVE[relative.group(2)]: int(relative.group(1))})
            self._add_period(column, start, None)
            self._consume(*relative.span())
            self.notes.append(f"“{relative.group(0)}” verideki son tarihe ({last - pd.Timedelta(days=1):%d.%m.%Y}) göre sayıldı.")
            return
        vague = re.search(r"\b(?:(?:gecen|bu|onceki)\s+(?:yil|ay|hafta)|dun|bugun)\b", text)
        if vague:
            raise ValueError(f"“{vague.group(0)}” geçmiş veride belirsiz; tarih yazın (ör. “2025'te”, “Kasım 2024”, “son 3 ay”).")
        if not periods:
            self._month_without_year(column, text)
            return
        if len(periods) == 1:
            period = periods[0]
            tail = re.compile(
                rf"{_YEAR_WORD}{_CASE}\s*(once|onces[a-z]*|sonra|sonras[a-z]*|itibaren|beri|bu\s+yana|kadar)\b"
            ).match(text, period.end)
            word = tail.group(1) if tail else ""
            if word.startswith("once"):
                self._add_period(column, None, period.first)
            elif word.startswith("sonra"):
                self._add_period(column, period.after, None)
            elif word == "kadar":
                self._add_period(column, None, period.after)
            elif word:
                self._add_period(column, period.first, None)
            else:
                self._add_period(column, period.first, period.after)
            self._consume(period.start, tail.end() if tail else period.end)
            return
        first, last = min(periods, key=lambda p: p.first), max(periods, key=lambda p: p.after)
        ordered = sorted(periods, key=lambda p: p.first)
        between = text[periods[0].end:periods[-1].start]
        tail = re.compile(rf"{_YEAR_WORD}{_CASE}\s*(aras[a-z]*|kadar)\b").match(text, periods[-1].end)
        is_range = bool(tail) or bool(re.fullmatch(r"\s*[-–]\s*", between))
        if not is_range and any(a.after < b.first for a, b in zip(ordered, ordered[1:])):
            raise ValueError("Soruda ardışık olmayan birden çok dönem var; tek bir aralık yazın (ör. “2023 ile 2025 arasında”).")
        self._add_period(column, first.first, last.after)
        self._consume(periods[0].start, tail.end() if tail else periods[-1].end)

    def _month_without_year(self, column: str, text: str) -> None:
        match = re.search(rf"\b({_MONTH})(?=(?:\s+ay[a-z]*|['’]?[dt]a(?:ki)?)\b)", text)
        if not match:
            return
        month = _MONTHS.index(match.group(1)) + 1
        stamps = self.frame[column].dropna()
        years = sorted(stamps[stamps.dt.month == month].dt.year.unique())
        shown = self.question[match.start():match.end()]
        if len(years) != 1:
            raise ValueError(
                f"“{shown}” için yılı da yazın (ör. “{shown} {years[-1]}”)." if years
                else f"Veride {shown} ayına ait kayıt yok."
            )
        first = pd.Timestamp(year=int(years[0]), month=month, day=1)
        self._add_period(column, first, first + pd.DateOffset(months=1))
        self._consume(match.start(), match.end())

    def _positive_value(self, column: str) -> str | None:
        """İki değerli sütunun olumlu etiketi (Evet, True, 1…)."""
        values = value_text(self.frame[column]).dropna().unique()
        return next((value for value in values if value in POSITIVE_VALUES), None) if len(values) == 2 else None

    def _flag_filters(self) -> None:
        """`iade_edildi` gibi evet/hayır sütunları: "iade edilen", "iade edilmeyen" siparişler."""
        for column in self.categorical:
            tokens = _column_tokens(column)
            verb = re.fullmatch(r"([a-z]{3,})[dt][iu]", tokens[-1]) if len(tokens) > 1 else None
            positive = self._positive_value(column) if verb else None
            if positive is None:
                continue
            subject = r"[\s_\-]+".join(_word_pattern(token) for token in tokens[:-1])
            match = re.search(
                rf"(?<![0-9a-z]){subject}\s+{verb.group(1)}(?:(m[ae])(?:y[ae]n|m[iu]s|d[iu])|(?:[ae]n|m[iu]s))[a-z]{{0,5}}\b",
                self.remaining,
            )
            if match:
                values = value_text(self.frame[column]).dropna().unique()
                chosen = next(v for v in values if v != positive) if match.group(1) else positive
                self.filters.append(QueryFilter(column=column, value=str(chosen)))
                self._consume(*match.span())

    def _value_mentions(self) -> list[tuple[int, int, str, tuple[str, ...]]]:
        """Soruda geçen kategori değerleri: (başlangıç, bitiş, sütun, aynı yazılan değerler)."""
        text = self.remaining
        names = [m for m in self._mentions(self.columns, text) if m.tokens > 1]
        candidates: dict[tuple[int, int, str], list[str]] = {}
        for column in self.categorical:
            series = self.frame[column]
            if is_identifier_column(series, column) or series.nunique() > _MAX_FILTER_CATEGORIES:
                continue
            for value in value_text(series).dropna().unique():
                tokens = re.findall(r"[0-9a-z]+", fold(value))
                letters = "".join(tokens)
                if not tokens or letters in _GENERIC_VALUES or len(letters) < 2:
                    continue
                if len(letters) == 2 and not value.isupper():
                    continue
                if len(letters) == 2 or letters in _SHORT_WORDS:  # "TR", "Kar": yalnızca aynı yazımla
                    pattern, source = rf"(?<!\w){re.escape(value)}(?!\w)", self.question
                else:
                    last = _word_pattern(tokens[-1]) if len(tokens[-1]) >= 4 else re.escape(tokens[-1])
                    head = [re.escape(token) for token in tokens[:-1]]
                    pattern = r"(?<![0-9a-z])" + r"[^0-9a-z]+".join([*head, last]) + r"(?![0-9a-z])"
                    source = text
                for match in re.finditer(pattern, source):
                    if not text[match.start():match.end()].strip():
                        continue
                    if any(m.start <= match.start() and match.end() <= m.end for m in names):
                        continue
                    if re.match(r"\s+(?:gore|bazinda|basina)\b", text[match.end():]):
                        continue
                    candidates.setdefault((match.start(), match.end(), column), []).append(str(value))
        taken: list[tuple[int, int, str, tuple[str, ...]]] = []
        # Uzun eşleşme önce gelir ("teslim edilmedi" sorusu "teslim" kayıtlarını almaz).
        for (start, end, column), values in sorted(candidates.items(), key=lambda item: (item[0][0] - item[0][1], item[0][0])):
            if all(end <= other[0] or other[1] <= start for other in taken):
                exact = tuple(v for v in values if fold(v) == text[start:end])
                taken.append((start, end, column, exact or tuple(values)))
        return sorted(taken)

    def _value_filters(self) -> None:
        text = self.remaining
        found = self._value_mentions()
        negated = [False] * len(found)
        for index in range(len(found) - 1, -1, -1):
            start, end, column, _ = found[index]
            if re.match(_NEGATION, text[end:]):
                negated[index] = True
            elif index + 1 < len(found) and negated[index + 1] and found[index + 1][2] == column:
                # "İstanbul ve Ankara hariç": olumsuzluk listenin tamamına aittir.
                negated[index] = bool(re.fullmatch(r"\s*(?:,|ve|veya|ile)\s*", text[end:found[index + 1][0]]))
        included: dict[str, list[str]] = {}
        mentioned: dict[str, int] = {}
        for (start, end, column, values), is_negated in zip(found, negated):
            self._consume(start, end)
            if is_negated:
                for value in values:
                    self.filters.append(QueryFilter(column=column, operator="!=", value=value))
                negation = re.match(_NEGATION, text[end:])
                if negation:
                    self._consume(end, end + negation.end())
            else:
                bucket = included.setdefault(column, [])
                fresh = [value for value in values if value not in bucket]
                bucket += fresh
                mentioned[column] = mentioned.get(column, 0) + bool(fresh)
        self.compared = next((c for c in self.categorical if mentioned.get(c, 0) > 1), None)
        for column in self.categorical:
            values = included.get(column)
            if values:
                self.filters.append(
                    QueryFilter(column=column, value=values[0]) if len(values) == 1
                    else QueryFilter(column=column, operator="in", values=sorted(values))
                )

    # --- Ölçü, grup ve işlem -------------------------------------------------------------------

    def _share(self) -> tuple[str, str] | None:
        """"iade oranı", "iptal oranı", "kredi kartı payı" → (sütun, değer)."""
        text = self.remaining
        match = re.search(rf"(?<![0-9a-z])(?:{_word_pattern('orani')}|{_word_pattern('yuzdesi')}|payi[a-z]{{0,3}})(?![0-9a-z])", text)
        if not match or any(m.start <= match.start() < m.end for m in self._mentions(self.numeric)):
            return None
        for start, end, column, values in self._value_mentions():
            if end <= match.start() and not text[end:match.start()].strip():
                self._consume(start, match.end())
                if len(values) > 1:
                    self.notes.append(f"Yalnızca “{values[0]}” yazımı sayıldı; veride başka yazımları da var ({', '.join(values[1:])}).")
                return column, values[0]
        words = [(m.start(), m.group()) for m in re.finditer(r"[a-z]+", text[:match.start()])][-2:]
        for column in self.columns:
            if column in self.dates or (positive := self._positive_value(column)) is None:
                continue
            for start, word in words:
                if any(len(t) >= 3 and re.fullmatch(_word_pattern(t), word) for t in _column_tokens(column)):
                    self._consume(start, match.end())
                    return column, positive
        if self._partial(self.numeric, text[:match.end()]):
            return None
        phrase = self.question[words[0][0] if words else match.start():match.end()].strip()
        raise ValueError(
            f"“{phrase}” hesaplanamadı: bu orana karşılık gelen bir evet/hayır sütunu ya da kategori değeri bulunamadı."
        )

    def _counted(self) -> tuple[str, str | None] | None:
        """"kaç müşteri", "müşteri sayısı", "farklı şehir sayısı" → (ad, sayılacak sütun ya da None = kayıt)."""
        text = self.remaining
        extra = r"(?:farkli|tane|adet|benzersiz|ayri|tekil)"
        for pattern in (rf"\bkac\s+(?:{extra}\s+)*([a-z]+)", rf"([a-z]+)\s+(?:sayi(?:si|lari)?|adedi|adetleri)[a-z]{{0,3}}\b"):
            for match in re.finditer(pattern, text):
                entity = self._entity(match.group(1))
                if entity:
                    self._consume(*match.span())
                    return entity
        if re.search(r"\b(?:kac|sayi(?:si|lari)?[a-z]{0,3}|frekans[a-z]*)\b", text) and not self._mentions(self.numeric, text):
            return "kayıt", None
        return None

    def _group(self) -> tuple[str | None, bool]:
        """(grup sütunu, açıkça "göre/bazında/her" ile mi istendi)."""
        text = self.remaining
        candidates = [c for c in self.categorical if not is_person_name_column(c) or fold(c) in text]
        anchored = (
            (r"((?:[0-9a-z_]+\s+){0,3}[0-9a-z_]+)\s+(?:gore|bazinda|bazli|basina|kirilim[a-z]*)\b", True),
            (r"\bher\s+(?:bir\s+)?((?:[0-9a-z_]+\s*){1,3})", True),
            (r"\bhangi\s+((?:[0-9a-z_]+\s*){1,3})", False),
            (r"\b\d{1,3}\s+((?:[a-z_]+\s*){1,3})", False),
        )
        for pattern, explicit in anchored:
            for match in re.finditer(pattern, text):
                window = " " * match.start(1) + match.group(1)
                mentions = self._mentions(candidates, window)
                mention = (mentions[-1] if explicit and "gore" in pattern else mentions[0]) if mentions else None
                if mention is None:
                    mention = self._partial([c for c in candidates if not is_identifier_name(c)], window)
                if mention is None:
                    words = list(re.finditer(r"[a-z]+", window))
                    for word in reversed(words) if "gore" in pattern else words:
                        entity = self._entity(word.group())
                        if entity and entity[1] and entity[1] not in self.numeric or entity and entity[1] and is_identifier_name(entity[1]):
                            mention = _Mention(word.start(), word.end(), entity[1], 1)
                            break
                if mention is not None:
                    self._consume(mention.start, mention.end)
                    return mention.column, explicit
        mentions = [m for m in self._mentions(candidates, text) if not is_identifier_name(m.column)]
        if mentions:
            best = max(mentions, key=lambda m: m.tokens)
            self._consume(best.start, best.end)
            return best.column, False
        return None, False

    def _numeric_group(self, target: str | None) -> str | None:
        """"yaşa göre ortalama harcama": az değerli sayısal sütun da grup olabilir (ölçü ayrıca verilmişse)."""
        text = self.remaining
        for mention in self._mentions(self.numeric, text):
            if mention.column != target and re.match(r"\s+(?:gore|bazinda|basina)\b", text[mention.end:]):
                distinct = self.frame[mention.column].nunique()
                if distinct > _MAX_GROUP_VALUES:
                    raise ValueError(
                        f"“{mention.column}” {integer_tr(distinct)} farklı değer içerdiği için gruplanamaz; "
                        "bir aralık koşulu yazın (ör. “40'tan büyük”)."
                    )
                return mention.column
        return None

    def _target(self, has_superlative: bool) -> str | None:
        text = self.remaining
        mentions = self._mentions(self.numeric, text)
        if mentions:
            # "yaşa göre ortalama harcama": "göre" önündeki ölçü, başka ölçü varsa hedef değildir.
            free = [m for m in mentions if not re.match(r"\s+(?:gore|bazinda|basina)\b", text[m.end:])]
            pool = free if free and not has_superlative else mentions
            best = max(pool, key=lambda m: (m.tokens, m.end - m.start))
            others = sorted({m.column for m in pool} - {best.column})
            if others:
                self.notes.append(f"Soruda birden fazla ölçü var; yalnızca “{best.column}” hesaplandı.")
            return best.column
        partial = self._partial(self.numeric, text)
        if partial:
            return partial.column
        money = amount_columns(self.frame)
        if money and any(re.search(_phrase([word]), text) for word in _REVENUE_WORDS):
            return money[0]
        return None

    def _default_measure(self) -> str:
        """Ölçü yazılmadan ortalama/toplam istendiğinde: tek ölçü ya da tutar; ikisi de yoksa sorulur."""
        measures = [c for c in self.numeric if not is_identifier_name(c) and not is_geo_coordinate_name(c)]
        if len(measures) == 1:
            return measures[0]
        money = amount_columns(self.frame)
        if not money:
            raise ValueError(
                f"Hangi ölçünün hesaplanacağı anlaşılamadı. Sayısal sütunlar: {', '.join(measures) or 'yok'}."
            )
        self.notes.append(f"Ölçü belirtilmediği için “{money[0]}” kullanıldı.")
        return money[0]

    def _row_label(self) -> str:
        """Tek tek kayıtlar listelenirken yanında gösterilecek sütun: sipariş numarası ya da ilk kategori."""
        order = self._key_column(ORDER_WORDS)
        if order:
            return order
        fixed = {item.column for item in self.filters if item.operator == "=="}
        usable = [c for c in self.categorical if c not in fixed]
        return next((c for c in usable if not is_identifier_column(self.frame[c], c)), (usable or self.columns)[0])

    # --- Plan ----------------------------------------------------------------------------------

    def parse(self) -> StructuredDataQuery:
        self._numeric_filters()
        self._date_filters()
        self._flag_filters()

        measure_spans = [(m.start, m.end) for m in self._mentions(self.numeric)]
        grain = None
        if self.dates:
            for name, pattern in _GRAINS:
                match = re.search(rf"\b(?:{pattern})\b", self.remaining)
                if match and not any(start <= match.start() < end for start, end in measure_spans):
                    grain = name
                    self._consume(*match.span())
                    break
        share = self._share()
        self._value_filters()

        superlative = _SUPERLATIVE.search(self.remaining)
        ascending = bool(superlative and superlative.group(1) in _ASCENDING)
        if superlative:
            self._consume(*superlative.span())
        leftover = _LEFTOVER.search(self.remaining)
        if leftover:
            raise ValueError(
                f"“{self.question[leftover.start():leftover.end()]}” koşulu anlaşılamadı. Koşulu sütun adı ve değerle yazın "
                "(ör. “tutarı 1000'den büyük”, “İstanbul hariç”, “2024'ten önce”)."
            )
        agg = next((
            (name, match) for word, name in _AGG_WORDS
            if (match := re.search(_phrase([word]), self.remaining))
            and not any(start <= match.start() < end for start, end in measure_spans)
        ), None)
        if agg:
            self._consume(*agg[1].span())
        chosen_agg: AggFunc | None = agg[0] if agg else None

        text = self.remaining
        special = next((name for name, pattern in (
            ("correlation", r"korelasyon[a-z]*"), ("histogram", r"histogram[a-z]*"),
            ("describe", r"(?:ozet[a-z]*|istatistik[a-z]*|describe)"), ("distribution", r"dagilim[a-z]*"),
        ) if re.search(rf"\b{pattern}\b", text)), None)

        counted = None if share or special == "correlation" else self._counted()
        limit_match = re.search(r"(?<![0-9.,])(\d{1,3})(?![0-9]|[.,]\d)", self.remaining)
        limit = max(1, min(int(limit_match.group(1)), 100)) if limit_match else 10
        group, explicit_group = self._group()
        target = None if counted else self._target(bool(superlative))
        if group is None and target and not superlative:
            group = self._numeric_group(target)
            explicit_group = group is not None
        if limit_match and not superlative:
            self.notes.append(f"“{limit_match.group(1)}” sayısı en çok kaç satır gösterileceği olarak yorumlandı.")

        recognised = bool(
            self.filters or grain or share or superlative or agg or special or counted or group or target
        )
        if not recognised or (superlative and not (target or group or counted or grain or agg or share)):
            raise ValueError(
                "Soruda bu verideki bir sütun, değer ya da işlem bulunamadı. "
                f"Sorabileceğiniz sütunlar: {', '.join(self.columns[:15])}{'…' if len(self.columns) > 15 else ''}."
            )

        common = {"filters": self.filters, "limit": limit, "ascending": ascending}
        if special == "correlation":
            return self._query("correlation", "Sayısal sütunlar arasındaki korelasyon gösteriliyor.",
                               chart_type="heatmap", **common)
        if special == "histogram" or (special == "distribution" and target and group is None and not grain):
            column = target or group or self._default_measure()
            return self._query("histogram", f"{column} değerlerinin dağılımı (histogram) gösteriliyor.",
                               target_col=column, chart_type="histogram", **common)
        if special == "describe" and not target and not group:
            return self._query("describe", "Temel istatistiksel özet hazırlanıyor.", **common)

        # Ölçü ve hesap
        measure: AggFunc
        share_value = None
        if share:
            target, share_value = share
            measure, label = "share", f"“{target} = {share_value}” oranı"
        elif counted:
            name, column = counted
            if column is None and name != "kayıt":
                self.notes.append(f"“{name}” numarası taşıyan bir sütun olmadığı için kayıtlar sayıldı.")
            unique = column is not None and self.frame[column].is_unique and self.frame[column].notna().all()
            target = None if unique else column
            measure = "nunique" if target else "count"
            label = f"farklı {target} sayısı" if target else "kayıt sayısı"
        elif target is None and chosen_agg is None and not (superlative and not group):
            measure, label = "count", "kayıt sayısı"
        else:
            target = target or self._default_measure()
            if chosen_agg:
                measure = chosen_agg
            elif superlative and explicit_group:
                measure = "min" if ascending else "max"  # "şehirlere göre en yüksek harcama"
            else:
                measure = "mean" if has_token(target, _AVERAGED) else "sum"
                if special is None and not superlative and group is None and not grain:
                    measure = "mean"  # "harcama nedir?"
            label = f"{AGG_TR[measure]} {target}"

        shared = {**common, "target_col": target, "agg_func": measure, "share_value": share_value}
        if grain:
            return self._query("time_trend", f"{GRAIN_LABELS[grain].capitalize()} bazında {label} gösteriliyor.",
                               chart_type="line", time_col=self._time_column(), time_grain=grain, **shared)
        if superlative and group is None and not (chosen_agg or share or counted):
            direction = "En düşük" if ascending else "En yüksek"
            return self._query("top_n", f"{direction} {limit} {target} kaydı gösteriliyor.",
                               group_col=self._row_label(), **shared)
        if group is None:
            if superlative and not self.compared:
                raise ValueError(
                    f"Hangi gruplar karşılaştırılsın? Soruya bir kırılım ekleyin (ör. “şehirlere göre {label}”)."
                )
            group = self.compared  # "Ankara ve İzmir için toplam harcama": değerler karşılaştırılır
        if group is None:
            return self._query("groupby_agg", f"Seçilen kayıtlar için {label} hesaplanıyor.", **shared)
        if measure == "count":
            pie = special == "distribution"
            return self._query("value_counts", f"{group} değerlerine göre kayıt sayısı gösteriliyor.",
                               group_col=group, chart_type="pie" if pie else "bar", **common)
        order = (", küçükten büyüğe sıralı" if ascending else ", büyükten küçüğe sıralı") if superlative else ""
        return self._query("groupby_agg", f"{group} bazında {label} gösteriliyor{order}.", group_col=group, **shared)

    def _time_column(self) -> str:
        used = next((item.column for item in self.filters if item.column in self.dates), None)
        mention = next(iter(self._mentions(self.dates, self.text)), None)
        return mention.column if mention else (used or self.dates[0])

    def _query(self, operation: str, explanation: str, **fields) -> StructuredDataQuery:
        return StructuredDataQuery(operation=operation, explanation=" ".join([explanation, *self.notes]), **fields)
