"""Yerel (LLM'siz) sohbet ayrıştırıcısı: Türkçe soruyu doğrulanabilir bir sorgu planına çevirir.

İlkeler:

- Metin katlanarak karşılaştırılır (`core.columns.fold`): "İstanbul", "istanbul" ve "Istanbul" aynıdır. Katlama
  uzunluğu değiştirmediği için bulunan konumlar sorudaki konumlardır.
- Sütun adları kelime kelime ve Türkçe ekleriyle eşleşir ("şehirlere", "tutarı"); alt dize aranmaz.
- Her koşul (tarih, sayı, değer) soruda tükettiği yeri işaretler; hedef ve grup kalan metinde aranır.
- Anlaşılamayan koşul sessizce atlanmaz: plan kurulduktan sonra soruda açıklanamayan kelime kaldıysa
  ("İzmit'te", "premium", "hafta sonu") yanlış bir cevap yerine o kelimeyi söyleyen Türkçe `ValueError` verilir
  (`_check_every_word_is_used`). Makul bir seçim yapıldıysa seçim açıklamaya yazılır.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from difflib import get_close_matches
from functools import lru_cache
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from core.columns import (
    POSITIVE_VALUES, fold, has_token, is_averaged_name, is_geo_coordinate_name, is_identifier_column, is_identifier_name, is_key_like,
    is_person_name_column, parse_numeric_text, value_text, vocabulary,
)
from core.customers import CUSTOMER_WORDS, ORDER_WORDS, amount_columns
from core.formatting import integer_tr
from core.metadata import MetadataGenerator

Operator = Literal["==", "!=", ">", ">=", "<", "<=", "in", "is_null", "not_null", "weekend", "workday"]
PeriodGrain = Literal["day", "week", "month", "year"]
TimeGrain = Literal["day", "week", "month", "year", "weekday"]  # weekday: haftanın günleri (Pazartesi … Pazar)
AggFunc = Literal["mean", "sum", "count", "min", "max", "median", "nunique", "share"]

AGG_TR = {"mean": "ortalama", "sum": "toplam", "count": "kayıt sayısı", "min": "en düşük", "max": "en yüksek",
          "median": "medyan", "nunique": "farklı değer sayısı", "share": "oran"}
GRAIN_LABELS = {"day": "gün", "week": "hafta", "month": "ay", "year": "yıl", "weekday": "haftanın günü"}
_MAX_FILTER_CATEGORIES = 50
_MAX_GROUP_VALUES = 50


class QueryFilter(BaseModel):
    """Tek bir filtre koşulu. Değerler metin olarak taşınır, sütun tipine göre çevrilir.

    `is_null` / `not_null` (boş / dolu) ve tarih sütununda `weekend` / `workday` (hafta sonu / hafta içi) değer almaz.
    """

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
    # Süre: target_col tarihi ile bu tarih arasındaki takvim günü ("ortalama teslim süresi").
    since_col: str | None = None
    # "Günde ortalama kaç sipariş", "aylık ortalama ciro": dönem başına sayım/toplamların ortalaması; time_col
    # aralığındaki kaydı olmayan dönemler sıfır sayılır.
    per_grain: PeriodGrain | None = None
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
    body = re.escape(stem[:-1]) + (ending or re.escape(stem[-1]))
    # Son ünlü her zaman ek değildir: "puan-ı" ama "kategori-ler-i-nde", "müşteri-ler-in".
    return (body if stem == token else f"(?:{body}|{re.escape(token)})") + _SUFFIX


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
_ORDINALS = {"ilk": 1, "birinci": 1, "ikinci": 2, "ucuncu": 3, "dorduncu": 4}
# "2025 ikinci çeyrek", "2025'in 2. çeyreği", "2025 Q2", "Q2 2025", "2024 ilk yarısı"
_PART_PATTERN = re.compile(
    rf"\b(?P<y1>{_YEAR})(?:\s*['’]?\s*[iu]n)?(?:\s+yil(?:i|inin))?[\s/-]+(?:q(?P<q1>[1-4])\b|"
    rf"(?:(?P<n1>[1-4])\s*\.?|(?P<w1>{'|'.join(_ORDINALS)}|son))\s*(?P<p1>ceyre[kg]|yari)(?:[iu]|s[iu])?(?:n?[dt][ae]n?(?:ki)?|n[iu]n)?\b)"
    rf"|\bq(?P<q2>[1-4])[\s/-]+(?P<y2>{_YEAR})\b"
)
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
# Tarih sütunu adlarında ayırt edici olmayan kelimeler ve Türkçe soruda İngilizce karşılıkları
_DATE_WORDS = {"tarih", "tarihi", "date", "time", "timestamp", "datetime", "zaman", "zamani", "at", "on"}
_DATE_SYNONYMS = {"deliver": "teslim", "delivered": "teslim", "delivery": "teslim", "order": "siparis",
                  "purchase": "siparis", "ship": "kargo", "shipped": "kargo", "shipping": "kargo", "estimated": "tahmini"}
_BIRTH = vocabulary("doğum", "birth", "birthday", "dob")
_TOTAL_WORDS = r"\b(?:ciro|hasilat)[a-z]*\b"  # tanımı gereği toplam olan ölçüler
_PER_GRAIN = {"gun": "day", "hafta": "week", "ay": "month", "yil": "year"}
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
    ("weekday", r"haftanin\s+(?:hangi\s+gun(?:u|unde|leri(?:nde)?)|gunleri(?:n?e\s+gore|\s+bazinda|nde)?)"),
    ("day", r"gunluk|gun\s+gun|gunler(?:in)?e\s+gore|gun\s+bazinda|hangi\s+gun(?:ler)?(?:de)?"),
    ("week", r"haftalik|haftalar(?:in)?a\s+gore|hafta\s+bazinda|hangi\s+hafta(?:lar)?(?:da)?"),
    ("month", r"aylik|ay\s+ay|aylar(?:in)?a\s+gore|ay\s+bazinda|hangi\s+ay(?:lar)?(?:da)?|zamanla|zaman\s+icinde"
              r"|trend(?:i|in|ini|inde|ler|leri)?"),  # "Trendyol" bir kanal adıdır
    ("year", r"yillik|yil\s+yil|yillar(?:in)?a\s+gore|yil\s+bazinda|hangi\s+yil(?:lar)?(?:da)?"),
)
_REVENUE_WORDS = ("ciro", "gelir", "hasilat", "kazanc", "kazandiran", "satis", "harcama", "harcayan")
_REVENUE_VERB = r"\b(?:harca|kazan)[a-z]+\b"  # "en çok harcamış", "en çok kazandırmış"
_ENTITY_WORDS = CUSTOMER_WORDS | ORDER_WORDS
# Yalnızca bu kelimeyle bir sütun seçilmez: "siparişlerin oranı" `indirim_oranı` demek değildir.
_VAGUE_TOKENS = vocabulary("oran", "oranı", "yüzde", "yüzdesi", "pay", "payı", "rate", "ratio", "percent")
_ROW_WORDS = ("kayit", "satir")
_GENERIC_VALUES = {"evet", "hayir", "var", "yok", "true", "false", "yes", "no"}
# Üç harfli değerler ("Web", "Van", "VIP") sorudaki günlük kelimelerle karışmasın: bunlar yalnızca aynı yazımla eşleşir.
_SHORT_WORDS = {"ile", "her", "kac", "cok", "son", "ilk", "ama", "bir", "gun", "yil", "tum", "iki", "alt", "ust", "ana",
                "ara", "dis", "kar", "ben", "ise", "kim", "tek", "ort", "min", "max", "top", "adi", "yas"}
_LEFTOVER = re.compile(
    r"\b(?:uzeri[a-z]*|ustu[a-z]*|altinda[a-z]*|arasi[a-z]*|haric[a-z]*|disinda[a-z]*|once[a-z]*|sonra[a-z]*|"
    r"itibaren|beri|buyuk|kucuk)\b"
)
_NOT_VERB = r"[a-z]{2,12}m[ae](?:y[ae]n|m[iu]s|d[iu])(?:l[ae]r)?(?:[iu]n|[iu]|[ae]|d[ae]n?)?"  # edilmeyen, gelmemiş
_NEGATION = rf"\s*['’]?\s*(?:[a-z]{{1,4}}\s+)?(?:haric[a-z]*|disinda[a-z]*|degil|{_NOT_VERB})\b"
_PLURAL = r"(?:l[ae]r[a-z]{0,4})?"
_EMPTY = r"(?:bos|eksik|girilmemis|girilmeyen|belirtilmemis|belirtilmeyen|bilinmeyen|kayitsiz)"
_ABSENT = r"(?:olmayan|bulunmayan|yok)"
_FILLED = r"(?:dolu|girilmis|girilen|belirtilmis|belirtilen|bilinen)"

# --- Soruda anlam taşımayan kelimeler. Burada, veride ve planda karşılığı olmayan her kelime soruyu durdurur. ---
_ENDING = r"(?:l[ae]r)?(?:s?[iu])?(?:n?[iu]n|n?[ae]|n?[iu]|n?[dt][ae]n?|y?l[ae])?(?:ki)?(?:d[iu]r)?"
_FILLER = re.compile("|".join((
    r"ve|veya|ya|yada|ile|icin|gore|bazinda|bazli|basina|her|bir|biri|olarak|ait|ilgili|hakkinda|icinde|acaba|peki|lutfen",
    r"hangi(?:si|leri|sinde|sinin|lerinde)?|ne|nedir|neler|nelerdir|neydi|nasil|nasildir|kac|kaci|kactir|kacar|kadar|kadardir",
    r"kim|kimdir|kimler|kimin|m[iu]|m[iu]d[iu]r|m[iu]s[iu]n(?:[iu]z)?|var|vardir|vardi|bu|su|o|de|da|te|ta|den|dan|ten|tan|ki|deki|daki|en|yani",
    r"tum|tumu|tumunun|butun|hepsi|genel|genelde|sadece|yalniz|yalnizca|bana|bize|ben|biz|bizim|toplamda|simdi|diger",
    r"farkli|tane|benzersiz|ayri|tekil|kez|defa|kere|numarali|nolu|no|lu|kodlu|frekans[a-z]*|kirilim[a-z]*",
    r"trend(?:i|in|ini|inde|ler|leri)?|sepet|set(?:i|inin|inde|indeki)?|(?:pasta|cubuk|cizgi|sutun)(?=\s+grafi)",
    r"korelasyon[a-z]*|iliski[a-z]*|histogram[a-z]*|ozet[a-z]*|istatistik[a-z]*|describe|dagilim[a-z]*",
    r"ay(?:i|in|inda|indaki|lar|larda|larin|lari)?|alisveris(?:l[ae]r)?(?:[iu]n|[iu]|t[ae])?",
    rf"(?:yil|sene|tarih|donem|sayi|liste|grafi[kg]|tablo|sonuc|deger|veri|bilgi){_ENDING}",
    # Olumlu fiiller: "gösterir misin", "veren", "yapılan", "geliyor". Olumsuz çekimler bilerek dışarıda.
    r"(?:goster|listele|sirala|hesapla|bul|ver|al|yap|ed|et|ol|sat|gel|getir|kazan|kazandir|harca|cikar|ciz|iste|ogren|bak"
    r"|soyle|karsilastir|gerceklestir|olustur|yer|bulun|dus|ode|kullan|tercih|git|anlat|acikla|incele|kal|icer|tasi)"
    r"(?:[iu]?[ln])?(?:[iu]?yor|[dt][iu]|m[iu]s|y?[ae]n|[iuae]?r|m[ae]k|m[ae](?:s[iu])?(?:n[iu])?|s[iu]n|d[iu]g[iu]|t[iu]g[iu]|[iu]p)?"
    r"(?:l[ae]r)?(?:[iu]n|[iu]|[ae]|d[ae]n?|m[iu]s[iu]n)?",
)))
_CHANGE = re.compile(
    r"\b(?:fark[iı]?[a-z]{0,3}|art(?:ti|mis|is|isi|iyor)|azal(?:di|mis|is|isi|iyor)|degis(?:ti|im|imi|iyor)|buyu(?:me|mesi|du)"
    r"|dustu|yukseldi)\b"
)
_NUMBER_WORDS = {"iki", "uc", "dort", "bes", "alti", "yedi", "sekiz", "dokuz", "on", "yirmi", "otuz", "elli", "yuz", "bin"}


def _phrases(question: str) -> list[tuple[int, int]]:
    """Sorudaki 1–6 kelimelik parçaların yerleri, uzundan kısaya; kesme işaretinden sonraki ek dışarıda kalır."""
    words = []
    for match in re.finditer(r"[^\s,;?!()\"“”]+", question):
        core = re.split(r"['’]", match.group())[0].rstrip(".:")
        if core:
            words.append((match.start(), match.start() + len(core)))
    return [
        (words[i][0], words[i + size - 1][1]) for size in range(min(6, len(words)), 0, -1)
        for i in range(len(words) - size + 1)
    ]


_SEPARATOR = "\x1f"


class _ValueIndex:
    """Bir sütunun farklı değerlerinde katlanmış tam eşleşme arar.

    Değerler tek metinde birleştirilip bir kez katlanır; katlama uzunluğu değiştirmediği için bulunan yer özgün
    metinde de aynıdır. Değerleri tek tek katlamak 300.000 satırda soru başına 8 saniye sürüyordu.
    """

    def __init__(self, series: pd.Series) -> None:
        self.raw = _SEPARATOR + _SEPARATOR.join(value_text(series).dropna().unique()) + _SEPARATOR
        self.folded = fold(self.raw)

    def find(self, text: str) -> list[str]:
        """Aynı yazılan bütün değerler ("Ankara", "ANKARA")."""
        needle, found = _SEPARATOR + text + _SEPARATOR, []
        position = self.folded.find(needle)
        while position >= 0:
            found.append(self.raw[position + 1:position + 1 + len(text)])
            position = self.folded.find(needle, position + 1)
        return found


def names_a_person(frame: pd.DataFrame, question: str) -> bool:
    """Soruda verideki bir kişiye ait değer (ad, müşteri numarası, adres…) geçiyor mu?

    Desen maskesi "Zeynep Yılmaz"ı tanıyamaz; böyle sorular LLM'e gönderilmez, yerel ayrıştırıcı cevaplar.
    """
    text = fold(question)
    grams = {text[start:end] for start, end in _phrases(question) if end - start >= 3}
    for column in frame.columns:
        series = frame[column]
        if not is_key_like(series) or not MetadataGenerator.is_sensitive_column(series, column):
            continue
        index = _ValueIndex(series)
        if is_person_name_column(column):  # yalnızca ad ya da soyad da kişiyi belirtir
            index.folded += index.folded.replace(" ", _SEPARATOR)
        if any(_SEPARATOR + gram + _SEPARATOR in index.folded for gram in grams):
            return True
    return False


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
        self.noted: set[str] = set()  # hesaba girmediği açıklamada zaten söylenen sütunlar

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
                if len(token) < 3 or token in _VAGUE_TOKENS or (token in _ENTITY_WORDS and not allow_entities):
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
        beside = re.match(r"\s+([a-z]+l[iu])\b", self.remaining[end:])  # "10'dan fazla indirimli siparişlerin tutarı"
        suffixed = self._suffixed(beside.group(1), r"l[iu]") if beside else None
        if suffixed:
            self._consume(end, end + beside.end())
            return suffixed
        after = [m for m in mentions if m.start >= end and len(self.text[end:m.start].split()) <= 3]
        if after:
            return after[0].column
        following = re.match(r"(?:\s+[a-z]+){1,2}", self.remaining[end:])  # "10'dan fazla indirimli"
        partial = self._partial(self.numeric, following.group()) if following else None
        if partial:
            self._consume(end + partial.start, end + partial.end)
            return partial.column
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
        percent = re.search(r"(?:%|\byuzde)\s*$", self.text[:match.start()])
        if percent:
            self._consume(*percent.span())
        if percent or unit == "%":
            known = self.frame[column].dropna()
            if len(known) and known.abs().quantile(0.95) <= 1:  # oran 0–1 ölçeğinde tutuluyor
                numbers = [round(value / 100, 10) for value in numbers]
                self.notes.append(f"“{column}” 0–1 ölçeğinde olduğu için yüzde 100'e bölündü.")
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
        greater, smaller = "buyuk|fazla|yuksek|uzun|cok|pahali", "kucuk|az|dusuk|kisa|ucuz"
        for match in re.finditer(
            rf"{_NUMBER}{_UNIT}{_ABLATIVE}\s+(daha\s+)?({greater}|{smaller})\b", self.remaining,
        ):
            raw, unit, _, word = match.groups()
            self._add_number_filter(match, unit, [(">" if word in greater.split("|") else "<", raw)])
        repeated = re.search(r"\ben\s+(?:az|fazla|cok)\s+\d+\s+([a-z]+)\s+[a-z]+[ae]n\b", self.remaining)
        if repeated and any(re.fullmatch(_word_pattern(word), repeated.group(1)) for word in _ENTITY_WORDS):
            raise ValueError(  # "en az 2 sipariş veren müşteriler": grup büyüklüğüne koşul
                f"“{self.question[repeated.start():repeated.end()]}” koşulu sohbette desteklenmiyor; "
                "“en çok sipariş veren 10 müşteri” yazın ya da Müşteri sayfasındaki RFM segmentlerine bakın."
            )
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
        for match in re.finditer(rf"\b([a-z]{{3,}})\s+{_NUMBER}\s+olan[a-z]*\b", self.remaining):  # "puanı 5 olan"
            partial = self._partial(self.numeric, match.group(1))
            if partial and self._number(match.group(2)) is not None:
                self.filters.append(QueryFilter(column=partial.column, value=str(self._number(match.group(2)))))
                self._consume(*match.span())
        for match in re.finditer(rf"(?<![0-9.,]){_NUMBER}\s+([a-z]{{3,}}l[iu])\b", self.remaining):  # "3 adetli", "5 puanlı"
            column = self._suffixed(match.group(2), r"l[iu]")
            if column and not self._ranked(match.start()):
                self.filters.append(QueryFilter(column=column, value=str(self._number(match.group(1)))))
                self._consume(*match.span())

    # --- Boş / dolu ve -lı / -sız --------------------------------------------------------------

    def _suffixed(self, word: str, suffix: str) -> str | None:
        """"indirimsiz" + "s[iu]z" → `indirim_oranı`: eki alınan kelime tek bir sayısal sütunun adında geçiyorsa."""
        found = set()
        for column in self.numeric:
            for token in _column_tokens(column):
                stem = re.sub(r"(?:s[iu]|[iu])$", "", token) if len(token) >= 4 else token
                if len(stem) >= 3 and re.fullmatch(re.escape(stem) + suffix, word):
                    found.add(column)
        return next(iter(found)) if len(found) == 1 else None

    def _ranked(self, start: int) -> bool:
        """"en yüksek puanlı", "en yüksek 5 puanlı": sıralama ifadesidir, koşul değildir."""
        return bool(re.search(r"\ben\s+[a-z]+(?:\s+\d+)?\s*$", self.text[:start]))

    def _absence(self, column: str, shown: str, present: bool) -> None:
        """"indirimsiz" → 0 olanlar, "puansız" → boş olanlar: hangisi veride daha yaygınsa; seçim söylenir."""
        series = self.frame[column]
        zeros = int((series == 0).sum()) if column in self.numeric else 0
        if zeros > int(series.isna().sum()):
            self.filters.append(QueryFilter(column=column, operator=">" if present else "==", value="0"))
            meaning = "0'dan büyük" if present else "0 olan"
        else:
            self.filters.append(QueryFilter(column=column, operator="not_null" if present else "is_null"))
            meaning = "dolu olan" if present else "boş olan"
        self.notes.append(f"“{shown}” için “{column}” değeri {meaning} kayıtlar alındı.")

    def _null_filters(self) -> None:
        """"telefonu boş olan", "teslim tarihi eksik", "puanı olmayan", "puanı dolu"."""
        text = self.remaining
        pattern = rf"\s+(?:(?:bilgisi|degeri|alani)\s+)?(?:({_EMPTY})|({_ABSENT})|({_FILLED}))(?:\s+olan)?{_PLURAL}\b"
        for match in re.finditer(pattern, text):
            head = text[:match.start()]
            mention = next((m for m in self._mentions(self.columns, head) if m.end == len(head)), None)
            if mention is None:
                last = re.search(r"[0-9a-z_]+$", head)
                partial = self._partial(self.columns, " " * last.start() + last.group(), allow_entities=True) if last else None
                mention = partial if partial and partial.end == len(head) else None
            if mention is None or re.search(r"\d\s*$", head[:mention.start]):
                continue
            empty, absent, _ = match.groups()
            if absent:
                if self._positive_value(mention.column) is not None:
                    continue  # "iade olmayan": evet/hayır sütunu, `_flag_filters` çözer
                self._absence(mention.column, self.question[mention.start:match.end()].strip(), present=False)
            else:
                self.filters.append(QueryFilter(column=mention.column, operator="is_null" if empty else "not_null"))
            self._consume(mention.start, match.end())

    def _suffix_filters(self) -> None:
        """"indirimli" / "indirimsiz", "puanlı" / "puansız" siparişler."""
        for match in re.finditer(r"\b[a-z]{3,}?(s[iu]z|l[iu])\b", self.remaining):
            present = match.group(1)[0] == "l"
            column = self._suffixed(match.group(), r"l[iu]" if present else r"s[iu]z")
            if column is None or self._ranked(match.start()) or any(item.column == column for item in self.filters):
                continue
            self._absence(column, self.question[match.start():match.end()], present)
            self._consume(*match.span())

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

    @staticmethod
    def _part_of_year(match: re.Match) -> _Period | None:
        """Çeyrek ya da yarıyıl."""
        parts = match.groupdict()
        year, quarter = int(parts["y1"] or parts["y2"]), parts["q1"] or parts["q2"]
        months = 6 if parts["p1"] == "yari" else 3
        index = int(quarter or parts["n1"] or 0) or _ORDINALS.get(parts["w1"], 12 // months)  # "son çeyrek"
        if index > 12 // months:
            return None
        first = pd.Timestamp(year=year, month=(index - 1) * months + 1, day=1)
        return _Period(match.start(), match.end(), first, first + pd.DateOffset(months=months))

    def _date_filters(self) -> None:
        text = self.remaining
        periods = [period for match in _PART_PATTERN.finditer(text) if (period := self._part_of_year(match))]
        periods += [
            period for match in _DATE_PATTERN.finditer(text)
            if (period := self._period(match)) and all(period.end <= p.start or p.end <= period.start for p in periods)
        ]
        # "Mart ile Haziran 2025 arasında": yıl iki ay için ortaktır.
        for match in re.finditer(rf"\b({_MONTH})(?=\s*(?:ile|ila|ve|-|–)\s*(?:{_MONTH})\s+({_YEAR})\b)", text):
            first = pd.Timestamp(year=int(match.group(2)), month=_MONTHS.index(match.group(1)) + 1, day=1)
            if all(match.end() <= p.start or p.end <= match.start() for p in periods):
                periods.append(_Period(match.start(), match.end(), first, first + pd.DateOffset(months=1)))
        periods.sort(key=lambda period: period.start)
        if not self.dates:
            year_column = next((c for c in self.numeric if has_token(c, vocabulary("yıl", "year"))), None)
            whole_year = len(periods) == 1 and periods[0].after == periods[0].first + pd.DateOffset(years=1)
            if periods and year_column and whole_year:
                self.filters.append(QueryFilter(column=year_column, value=str(float(periods[0].first.year))))
                self._consume(periods[0].start, periods[0].end)
            elif periods:
                shown = self.question[periods[0].start:periods[0].end]
                reason = f"“{year_column}” yalnızca tek bir yılla süzülebilir" if year_column else "veride tarih sütunu yok"
                raise ValueError(f"“{shown}” koşulu uygulanamadı: {reason}.")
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

    def _weekday_filter(self) -> None:
        """"hafta sonu verilen", "hafta içi", "hafta sonu hariç"."""
        found = list(re.finditer(
            rf"\bhafta\s*(sonu|ici)(?:l[ae]r[iu]?)?(?:n?[dt][ae](?:ki)?|n[iu]n)?\b({_NEGATION})?", self.remaining,
        ))
        if not found:
            return
        shown = self.question[found[0].start():found[0].end()]
        if not self.dates:
            raise ValueError(f"“{shown}” koşulu uygulanamadı: veride tarih sütunu yok.")
        kinds = {(match.group(1) == "sonu") != bool(match.group(2)) for match in found}
        if len(kinds) > 1:
            raise ValueError("Hafta içi ve hafta sonu tek soruda birlikte hesaplanamıyor; ikisini ayrı ayrı sorun ya da "
                             "kırılım isteyin (ör. “haftanın günlerine göre toplam tutar”).")
        self.filters.append(QueryFilter(column=self._time_column(), operator="weekend" if kinds.pop() else "workday"))
        for match in found:
            self._consume(*match.span())

    def _duration(self) -> tuple[str, str] | None:
        """"ortalama teslim süresi", "siparişler kaç günde teslim ediliyor" → (başlangıç, bitiş) tarih sütunları."""
        text = self.remaining
        asked = re.search(r"\bkac\s+(?:is\s+)?gun(?:de|dur|u|unde)?\b(?!\s+bir\b)", text)
        lasting = list(re.finditer(
            r"\barasi(?:nda(?:ki)?)?\b|\b(?:sur|gec)(?:[iu]yor|[ae]r|m[iu]s|[ae]n|[dt][iu])[a-z]*\b", self.text))
        if asked and not (lasting or asked.group().endswith("de") or re.search(r"\b(?:ortalama|medyan|ortanca|en)\b", text)):
            asked = None  # "kaç gün teslimat yapıldı" gün sayımıdır, süre değil
        named = re.search(r"\bsure(?:ler)?(?:s?i)?(?:n?[iu]n|n?[dt]e|n?e|ni|d[iu]r)?\b", text)
        if not asked and not named:
            return None
        own = next((m for m in self._mentions(self.numeric, text)
                    if has_token(m.column, vocabulary("süre", "süresi", "gün", "day", "days", "duration"))), None)
        if own:  # süre zaten bir sütunda yazılı
            if asked:
                self._consume(*asked.span())
            return None
        shown = self.question[(asked or named).start():(asked or named).end()]
        if len(self.dates) < 2:
            raise ValueError(f"“{shown}” hesaplanamadı: süre için iki tarih sütunu gerekir, veride {len(self.dates)} tane var.")
        if asked and re.search(r"\bis\s+gun", asked.group()):
            raise ValueError("İş günü hesabı desteklenmiyor; “kaç gün” takvim günüyle hesaplanır.")

        def days(first: str, second: str) -> pd.Series:
            """Aynı kayıtta iki tarih arasındaki gün; sıra sütun ortancasından değil buradan okunur."""
            return (self.frame[second].dt.normalize() - self.frame[first].dt.normalize()).dt.days.dropna()

        chosen = list(dict.fromkeys(mention.column for mention in self._mentions(self.dates, self.text)))
        spans: list[tuple[int, int]] = []
        if len(chosen) < 2:
            matched: dict[str, dict[str, tuple[int, int]]] = {}
            for column in self.dates:
                tokens = {_DATE_SYNONYMS.get(token, token) for token in _column_tokens(column)} - _DATE_WORDS
                hits = {token: match.span() for token in tokens if len(token) >= 4
                        and (match := re.search(rf"\b{re.escape(token)}[a-z]*", self.text))}
                if tokens and len(hits) == len(tokens) or column in chosen:
                    matched[column] = hits
            # "tahmini teslim süresi": `teslim_tarihi` daha az kelimeyle eşleştiği için elenir.
            chosen = [column for column, hits in matched.items()
                      if column in chosen or not any(set(hits) < set(other) for other in matched.values())]
            spans = [span for column in chosen for span in matched[column].values()]
        if not chosen and len(self.dates) == 2:
            chosen = list(self.dates)
        if len(chosen) == 1:
            # Başlangıç: ana tarih sütunu (ilk sütun) ya da bitişten önce gelen tek tarih; belirsizse sorulur.
            earlier = [column for column in self.dates if column != chosen[0] and not has_token(column, _BIRTH)
                       and len(gap := days(column, chosen[0])) and gap.median() >= 0]
            if len(earlier) == 1 or self.dates[0] in earlier:
                chosen.append(earlier[0])
        if len(chosen) != 2:
            raise ValueError(
                f"“{shown}” için hangi iki tarihin kullanılacağı anlaşılamadı. Tarih sütunlarının adını yazın "
                f"(ör. “{self.dates[0]} ile {self.dates[-1]} arasında ortalama kaç gün var”). Tarihler: {', '.join(self.dates)}."
            )
        for span in [*spans, *(match.span() for match in (asked, named, *lasting) if match)]:
            self._consume(*span)
        for mention in self._mentions(self.dates, self.text):
            self._consume(mention.start, mention.end)
        start, end = chosen
        gap = days(start, end)
        if gap.empty:
            raise ValueError(f"“{start}” ve “{end}” tarihlerinin ikisi de dolu olan kayıt yok; süre hesaplanamadı.")
        if (gap.median(), gap.mean()) < (0, 0):
            start, end, gap = end, start, -gap
        self.notes.append(f"Süre, “{start}” tarihinden “{end}” tarihine kadar geçen takvim günüdür; "
                          "tarihlerden biri boş olan kayıt hesaba girmez.")
        if (gap < 0).any():
            self.notes.append(f"Verinin tamamında {integer_tr(int((gap < 0).sum()))} kayıtta “{end}” daha erken olduğu için süre eksidir.")
        return start, end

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

    def _flag_mentions(self, past: bool = False) -> list[tuple[int, int, str, str]]:
        """`iade_edildi` gibi evet/hayır sütunları: "iade edilen", "iade edilmeyen" (`past` ile "iade edildi" de)."""
        found = []
        for column in self.categorical:
            tokens = _column_tokens(column)
            verb = re.fullmatch(r"([a-z]{3,})[dt][iu]", tokens[-1]) if len(tokens) > 1 else None
            positive = self._positive_value(column) if verb else None
            if positive is None:
                continue
            subject = r"[\s_\-]+".join(_word_pattern(token) for token in tokens[:-1])
            match = re.search(
                rf"(?<![0-9a-z]){subject}\s+(?:{verb.group(1)}(?:(m[ae])(?:y[ae]n|m[iu]s|d[iu])|(?:[ae]n|m[iu]s|[iu]yor{'|[dt][iu]' if past else ''}))[a-z]{{0,5}}"
                rf"|(olmayan){_PLURAL}|olan{_PLURAL})\b",
                self.remaining,
            )
            if match:
                values = value_text(self.frame[column]).dropna().unique()
                chosen = next(v for v in values if v != positive) if match.group(1) or match.group(2) else positive
                found.append((*match.span(), column, str(chosen)))
        return found

    def _flag_filters(self) -> None:
        for start, end, column, value in self._flag_mentions():
            self.filters.append(QueryFilter(column=column, value=value))
            self._consume(start, end)

    def _value_mentions(self) -> list[tuple[int, int, str, tuple[str, ...], bool]]:
        """Soruda geçen kategori değerleri: (başlangıç, bitiş, sütun, aynı yazılan değerler, olumsuz mu).

        Olumsuz: "Teslim edildi" değerinin "teslim edilmeyen" çekimi.
        """
        text = self.remaining
        names = [m for m in self._mentions(self.columns, text) if m.tokens > 1]
        candidates: dict[tuple[int, int, str, bool], list[str]] = {}
        for column in self.categorical:
            series = self.frame[column]
            if is_identifier_column(series, column) or series.nunique() > _MAX_FILTER_CATEGORIES:
                continue
            for value in value_text(series).dropna().unique():
                tokens = re.findall(r"[0-9a-z]+", fold(value))
                letters = "".join(tokens)
                if not tokens or letters in _GENERIC_VALUES:
                    continue
                if len(letters) <= 2 and not value.isupper():
                    continue
                negative = None
                if len(letters) <= 2 or letters in _SHORT_WORDS:  # "TR", "Kar": yalnızca aynı yazımla
                    pattern, source = rf"(?<!\w){re.escape(value)}(?!\w)", self.question
                elif len(tokens[-1]) >= 6 and re.search(r"[dt][iu]$", tokens[-1]):  # "Teslim edildi", "Tamamlandı"
                    stem = r"[^0-9a-z]+".join([*map(re.escape, tokens[:-1]), re.escape(tokens[-1][:-2])])
                    pattern = rf"(?<![0-9a-z]){stem}(?:[dt][iu]|m[iu]s|y?[ae]n){_PLURAL}(?![0-9a-z])"
                    negative = rf"(?<![0-9a-z]){stem}m[ae](?:y[ae]n|m[iu]s|d[iu]){_PLURAL}(?![0-9a-z])"
                    source = text
                else:
                    last = _word_pattern(tokens[-1]) if len(tokens[-1]) >= 4 else re.escape(tokens[-1])
                    head = [re.escape(token) for token in tokens[:-1]]
                    pattern = r"(?<![0-9a-z])" + r"[^0-9a-z]+".join([*head, last]) + r"(?![0-9a-z])"
                    source = text
                matches = [(match, False) for match in re.finditer(pattern, source)]
                for part in fold(value).split("/") if "/" in value else ():  # "havale" → "Havale/EFT"
                    if len(part.strip()) >= 3 and part.strip() not in _SHORT_WORDS:
                        piece = r"[^0-9a-z]+".join(_word_pattern(token) for token in re.findall(r"[0-9a-z]+", part))
                        matches += [(match, False) for match in re.finditer(rf"(?<![0-9a-z]){piece}(?![0-9a-z])", text)]
                matches += [(match, True) for match in re.finditer(negative, source)] if negative else []
                for match, is_negative in matches:
                    if not text[match.start():match.end()].strip():
                        continue
                    if len(letters) == 1 and not self._beside_column(column, match.start(), match.end()):
                        continue  # tek harf yalnızca sütun adının yanında değerdir: "B grubu", "deney grubu B"
                    if any(m.start <= match.start() and match.end() <= m.end for m in names):
                        continue
                    if re.match(r"\s+(?:gore|bazinda|basina)\b", text[match.end():]):
                        continue
                    candidates.setdefault((match.start(), match.end(), column, is_negative), []).append(str(value))
        taken: list[tuple[int, int, str, tuple[str, ...], bool]] = []
        # Uzun eşleşme önce gelir ("teslim edilmedi" sorusu "teslim" kayıtlarını almaz); aynı yerde değerin kendisi
        # ("Teslim edilmedi") başka bir değerin olumsuzundan önce gelir.
        for (start, end, column, is_negative), values in sorted(
            candidates.items(), key=lambda item: (item[0][0] - item[0][1], item[0][3], item[0][0]),
        ):
            if all(end <= other[0] or other[1] <= start for other in taken):
                exact = tuple(v for v in values if fold(v) == text[start:end])
                taken.append((start, end, column, exact or tuple(values), is_negative))
        return sorted(taken)

    def _beside_column(self, column: str, start: int, end: int) -> tuple[int, int] | None:
        """Değerin hemen yanında kendi sütununun adı ("Kitap kategorisinde", "deney grubu B") varsa yeri."""
        phrases = [_phrase(_column_tokens(column))]
        phrases += [_phrase([token]) for token in _column_tokens(column) if len(token) >= 3]
        text = self.remaining
        for phrase in phrases:
            after = re.match(rf"\s+{phrase}", text[end:])
            if after and not re.match(r"\s+(?:gore|bazinda|basina)\b", text[end + after.end():]):
                return end, end + after.end()
            before = next((m for m in re.finditer(phrase, text[:start]) if not text[m.end():start].strip()), None)
            if before:
                return before.span()
        return None

    def _value_filters(self) -> None:
        text = self.remaining
        found = self._value_mentions()
        negated = [False] * len(found)
        for index in range(len(found) - 1, -1, -1):
            start, end, column, _, is_negative = found[index]
            if is_negative or re.match(_NEGATION, text[end:]):
                negated[index] = True
            elif index + 1 < len(found) and negated[index + 1] and found[index + 1][2] == column:
                # "İstanbul ve Ankara hariç": olumsuzluk listenin tamamına aittir.
                negated[index] = bool(re.fullmatch(r"\s*(?:,|ve|veya|ile)\s*", text[end:found[index + 1][0]]))
        included: dict[str, list[str]] = {}
        mentioned: dict[str, int] = {}
        single = {column for column in self.categorical if sum(item[2] == column for item in found) == 1}
        for (start, end, column, values, _), is_negated in zip(found, negated):
            beside = self._beside_column(column, start, end) if column in single and not is_negated else None
            self._consume(start, end)
            if beside:
                self._consume(*beside)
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

    def _lookup_filters(self) -> None:
        """Çok değerli sütunlardaki tek bir değer: "MUS-01208 numaralı müşteri", "iPhone 13", "Zeynep Yılmaz"."""
        plain = re.compile("|".join([_SUPERLATIVE.pattern, *(_phrase([word]) for word, _ in _AGG_WORDS)]))
        blanked = {i for match in plain.finditer(self.remaining) for i in range(*match.span())}
        unknown = [span for span in self._unexplained(self.columns) if span[0] not in blanked]
        if not unknown:
            return  # sıradan sorularda sütun değerleri hiç taranmaz
        grams = [
            (start, end) for start, end in _phrases(self.question)
            if any(start <= a and b <= end for a, b in unknown) and (end - start >= 4 or re.search(r"\d", self.text[start:end]))
        ]
        for column in self.categorical + [c for c in self.numeric if is_identifier_name(c)]:
            series = self.frame[column]
            if not is_identifier_column(series, column) and series.nunique() <= _MAX_FILTER_CATEGORIES:
                continue  # `_value_filters` baktı
            index = _ValueIndex(series)
            for start, end in grams:
                if any(a < end and start < b for a, b in self.consumed):
                    continue
                found = index.find(self.text[start:end])
                if not found:
                    continue
                if column in self.numeric and not self._names_entity(column, start, end):
                    continue  # "17850" ancak "17850 numaralı müşteri" gibi yazılınca müşteri numarasıdır
                self.filters.append(
                    QueryFilter(column=column, value=found[0]) if len(found) == 1
                    else QueryFilter(column=column, operator="in", values=sorted(found))
                )
                self._consume(start, end)
                key = self._key_column(CUSTOMER_WORDS)
                if key and key != column and MetadataGenerator.is_sensitive_column(series, column):
                    people = int(self.frame.loc[series.isin(found), key].nunique())
                    if people > 1:  # adaşlar tek kişi sanılmasın
                        self.notes.append(f"“{found[0]}” değerini taşıyan {integer_tr(people)} farklı {key} var; hepsi alındı.")

    def _names_entity(self, column: str, start: int, end: int) -> bool:
        near = " ".join(self.text[:start].split()[-2:] + self.text[end:].split()[:3])
        return any(re.search(_phrase([token]), near) for token in _column_tokens(column) if len(token) >= 3)

    # --- Ölçü, grup ve işlem -------------------------------------------------------------------

    def _share_of_records(self) -> tuple[str, str] | None:
        """"siparişlerin yüzde kaçı iade edildi", "iade edilen siparişlerin oranı" → (sütun, değer)."""
        text = self.remaining
        records = r"\b(?:siparis|satis|kayit|islem)[a-z]*\s+"
        asked = re.search(rf"(?:{records})?\byuzde\s+kac(?:i|idir)?\b", text)
        named = re.search(rf"{records}(?:orani|yuzdesi|payi)\b", text)
        phrase = asked or named
        if not phrase or asked and re.search(r"\bmusteri[a-z]*\s*$", text[:asked.start()]):
            return None  # "müşterilerin yüzde kaçı": kayıt oranı müşteri oranı değildir
        mentions = [(start, end, column, (value,)) for start, end, column, value in self._flag_mentions(past=True)]
        mentions += [mention[:4] for mention in self._value_mentions() if not mention[4]]
        if asked:
            chosen = min((m for m in mentions if m[0] >= asked.end()), default=None, key=lambda m: m[0])
        else:
            chosen = next((m for m in mentions if m[1] <= named.start() and not text[m[1]:named.start()].strip()), None)
        if chosen is None:
            return None
        start, end, column, values = chosen
        self._consume(*phrase.span())
        self._consume(start, end)
        self._note_variants(values)
        return column, values[0]

    def _note_variants(self, values: tuple[str, ...]) -> None:
        if len(values) > 1:
            self.notes.append(f"Yalnızca “{values[0]}” yazımı sayıldı; veride başka yazımları da var ({', '.join(values[1:])}).")

    def _share(self) -> tuple[str, str] | None:
        """"iade oranı", "iptal oranı", "kredi kartı payı" → (sütun, değer)."""
        text = self.remaining
        match = re.search(rf"(?<![0-9a-z])(?:{_word_pattern('orani')}|{_word_pattern('yuzdesi')}|payi[a-z]{{0,3}})(?![0-9a-z])", text)
        if not match or any(m.start <= match.start() < m.end for m in self._mentions(self.numeric)):
            return None
        for start, end, column, values, is_negative in self._value_mentions():
            if not is_negative and end <= match.start() and not text[end:match.start()].strip():
                self._consume(start, match.end())
                self._note_variants(values)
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
        duration = re.search(rf"\bkac\s+(?:{extra}\s+)*(?:gun|hafta|ay|yil|saat|dakika)[a-z]{{0,4}}\b", text)
        if duration:
            raise ValueError(
                f"“{self.question[duration.start():duration.end()]}” hesaplanamadı: süreler yalnızca gün olarak hesaplanır "
                "(ör. “ortalama teslim süresi kaç gün”)."
            )
        if re.search(rf"\bkac\s+{_CURRENCY}(?![a-z])", text):
            return None  # "kaç lira ciro": sayım değil tutar
        for pattern in (rf"\bkac\s+(?:{extra}\s+)*([a-z]+)", rf"([a-z]+)\s+(?:sayi(?:si|lari)?|adedi|adetleri)[a-z]{{0,3}}\b",
                        rf"([a-z]+)\s+kac\s+{extra}\b"):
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
        asked = re.search(r"\b([a-z]+)\s+(?:hangisi|hangileri|kim)(?:d[iu]r)?\b", text)
        entity = self._entity(asked.group(1)) if asked else None
        if entity and entity[1]:
            self._consume(asked.start(1), asked.end(1))
            return entity[1], False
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
                self.noted.update(others)
                self.notes.append(f"Soruda birden fazla ölçü var; yalnızca “{best.column}” hesaplandı.")
            return best.column
        partial = self._partial(self.numeric, text)
        if partial:
            return partial.column
        money = amount_columns(self.frame)
        if money and (re.search(_REVENUE_VERB, text) or any(re.search(_phrase([word]), text) for word in _REVENUE_WORDS)):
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

    def _ranking_measure(self, adjective: str, group: str) -> str | None:
        """"en pahalı 5 sipariş", "en iyi müşteri": ölçü yazılmadıysa para; "en çok/en az" ise sayım demektir."""
        money = amount_columns(self.frame)
        if adjective in ("cok", "fazla", "az") or not money:
            return None
        price = next((c for c in money if has_token(c, vocabulary("fiyat", "fiyatı", "price"))), None)
        chosen = price if price and adjective in ("pahali", "ucuz") and not has_token(group, ORDER_WORDS) else money[0]
        self.notes.append(f"Ölçü belirtilmediği için “{chosen}” kullanıldı.")
        return chosen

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
        query = self._build()
        self._check_every_word_is_used(query)
        return query

    def _unexplained(self, used: Iterable[str]) -> list[tuple[int, int]]:
        """Koşula dönüşmemiş, `used` sütunlarının adında geçmeyen ve dolgu olmayan kelimelerin yerleri."""
        text = self.remaining
        words = [token for column in used for token in _column_tokens(column)]
        words += [*_ENTITY_WORDS, *_ROW_WORDS]
        money = bool(amount_columns(self.frame))
        words += _REVENUE_WORDS if money else ()
        known = re.compile("|".join(dict.fromkeys(_word_pattern(word) for word in words)))
        found = []
        for match in re.finditer(r"[0-9a-z]+", text):
            word = match.group()
            if match.start() and text[match.start() - 1] in "'’":
                continue  # "İzmir'deki": ek, önündeki kelimeye aittir
            if known.fullmatch(word) or (money and re.fullmatch(_CURRENCY + r"(?:lik|dir)?", word)):
                continue
            if re.fullmatch(_NOT_VERB, word) or not _FILLER.fullmatch(word):
                found.append(match.span())
        return found

    def _check_every_word_is_used(self, query: StructuredDataQuery) -> None:
        """Cevap sorunun tamamını karşılamıyorsa hesaplamaz: "İzmit'te kaç sipariş var?" tüm siparişleri saymamalı."""
        if query.operation in ("correlation", "describe"):
            used = set(self.columns)
        else:
            used = {query.group_col, query.target_col, query.time_col, query.since_col, *(item.column for item in query.filters)} - {None}
        spans = self._unexplained(sorted(used | self.noted))
        broken = re.search(r"([0-9a-z_'’]+)\s+(?:gore|bazinda|bazli|basina)\b", self.text)
        if broken and not (query.group_col or query.time_grain or spans):
            raise ValueError(f"“{self.question[broken.start():broken.end()]}” kırılımı anlaşılamadı; gruplanacak sütunun adını yazın.")
        if not spans:
            return
        change = _CHANGE.search(self.text)
        if change:
            raise ValueError(
                f"“{self.question[change.start():change.end()]}” hesabı sohbette desteklenmiyor. Dönemleri yan yana görmek için "
                "“yıllara göre toplam …” ya da “aylık …” yazın; değişimin nedenini Zaman Serisi sayfasındaki “Neden Değişti?” açıklar."
            )
        phrases: list[list[int]] = []
        for start, end in spans:
            if phrases and not self.text[phrases[-1][1]:start].strip():
                phrases[-1][1] = end
            else:
                phrases.append([start, end])
        shown = ", ".join(f"“{self.question[start:end]}”" for start, end in phrases)
        words = [self.text[start:end] for start, end in spans]
        hint = "Sayıları rakamla yazın. " if any(word in _NUMBER_WORDS for word in words) else ""
        unused = [
            next((c for c in self.columns if c not in used and self._mentions([c], " " * start + self.text[start:end])), None)
            for start, end in phrases
        ]
        if all(unused):
            raise ValueError(
                f"“{unused[0]}” bu hesaba katılamadı: tek seferde bir kırılım ve bir ölçü hesaplanır. "
                "Soruyu ikiye bölün; eksik cevap vermemek için hesap yapılmadı."
            )
        values: dict[str, str] = {}
        for column in self.categorical:
            if self.frame[column].nunique() <= _MAX_FILTER_CATEGORIES:
                for value in value_text(self.frame[column]).value_counts().index:  # en sık yazım önce
                    values.setdefault(fold(value), str(value))
        close = [match for word in words if len(word) >= 4 for match in get_close_matches(word, values, n=1, cutoff=0.75)]
        if close:
            hint += f"Şunu mu demek istediniz: “{values[close[0]]}”? "
        raise ValueError(
            f"{shown} anlaşılamadı: bu veride böyle bir değer, sütun ya da desteklenen koşul yok. {hint}"
            "Yanlış sonuç vermemek için hesap yapılmadı."
        )

    def _build(self) -> StructuredDataQuery:
        self._null_filters()
        self._numeric_filters()
        self._date_filters()
        self._weekday_filter()
        share = self._share_of_records()
        self._flag_filters()
        self._suffix_filters()
        duration = self._duration()

        measure_spans = [(m.start, m.end) for m in self._mentions(self.numeric)]
        grain = None
        # "günde ortalama kaç sipariş", "ayda ortalama ciro"
        rate = re.search(r"\b(gun|hafta|ay|yil)(?:da|de)(?=\s+ortalama\b)", self.remaining) if self.dates else None
        if rate:
            grain = _PER_GRAIN[rate.group(1)]
            self._consume(*rate.span())
        if self.dates:
            for name, pattern in _GRAINS:
                match = re.search(rf"\b(?:{pattern})\b", self.remaining)
                if match and not rate and not any(start <= match.start() < end for start, end in measure_spans):
                    grain = name
                    self._consume(*match.span())
                    break
        share = share or self._share()
        self._value_filters()
        self._lookup_filters()

        superlatives = list(_SUPERLATIVE.finditer(self.remaining))
        # "ilk 5 en düşük tutar": yönü "ilk" değil "en düşük" belirler.
        superlative = next((match for match in superlatives if match.group(1)), superlatives[0] if superlatives else None)
        ascending = bool(superlative and superlative.group(1) in _ASCENDING)
        for match in [*superlatives, *re.finditer(r"\bdaha\s+(?:cok|fazla|az|yuksek|dusuk)\b", self.remaining)]:
            self._consume(*match.span())
        correlated = re.search(r"\b(?:korelasyon|iliski)[a-z]*\b", self.remaining)
        for match in re.finditer(r"\barasinda(?:ki)?\b", self.remaining) if correlated else ():
            self._consume(*match.span())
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
        for word, name in _AGG_WORDS:
            second = re.search(_phrase([word]), self.remaining) if agg and name != chosen_agg else None
            if second and not any(start <= second.start() < end for start, end in measure_spans):
                self._consume(*second.span())
                self.notes.append(f"Soruda birden fazla hesap var; yalnızca {AGG_TR[chosen_agg]} hesaplandı.")

        text = self.remaining
        special = next((name for name, pattern in (
            ("correlation", r"(?:korelasyon|iliski)[a-z]*"), ("histogram", r"histogram[a-z]*"),
            ("describe", r"(?:ozet[a-z]*|istatistik[a-z]*|describe)"), ("distribution", r"dagilim[a-z]*"),
        ) if re.search(rf"\b{pattern}\b", text)), None)

        counted = None if share or duration or special == "correlation" else self._counted()
        limit_match = re.search(r"(?<![0-9.,])(\d{1,3})(?![0-9]|[.,]\d)", self.remaining)
        limit = max(1, min(int(limit_match.group(1)), 100)) if limit_match else 10
        group, explicit_group = self._group()
        target = None if counted or duration or special == "correlation" else self._target(bool(superlative))
        if superlative and superlative.group(1) and group and not (target or counted or share or agg or duration):
            target = self._ranking_measure(superlative.group(1), group)
        if group is None and target and not superlative:
            group = self._numeric_group(target)
            explicit_group = group is not None
        if limit_match and (superlative or group):
            self._consume(*limit_match.span())
        if duration and not rate:
            return self._duration_query(duration, chosen_agg, group, grain, superlative, ascending, limit, special or share)
        summed = target in self.numeric and not is_averaged_name(target) and (rate or re.search(_TOTAL_WORDS, self.text))
        if chosen_agg == "mean" and grain and grain != "weekday" and (counted or summed):
            unit = GRAIN_LABELS[grain]
            if group or superlative or share or special:
                raise ValueError(
                    f"{unit.capitalize()} başına ortalama tek bir sayı olarak hesaplanıyor; kırılım ya da sıralama eklenemiyor "
                    "(ör. “İstanbul'da günlük ortalama sipariş sayısı”)."
                )
            column = target if summed else self._countable(counted)
            measure = "sum" if summed else "nunique" if column else "count"
            label = {"sum": f"toplam {column}", "nunique": f"farklı {column} sayısı", "count": "kayıt sayısı"}[measure]
            return self._query(
                "groupby_agg", f"{unit.capitalize()} başına ortalama {label} hesaplanıyor.", target_col=column,
                agg_func=measure, time_col=self._time_column(), per_grain=grain, filters=self.filters,
            )
        if rate:
            raise ValueError(
                f"“{self.question[rate.start():rate.end()]} ortalama” yalnızca sayılar ve toplanabilen tutarlar için "
                "hesaplanıyor (ör. “günde ortalama kaç sipariş”, “ayda ortalama ciro”)."
            )
        if counted and chosen_agg not in (None, "sum"):
            raise ValueError(
                f"Sayımın {AGG_TR[chosen_agg]} değeri tek adımda hesaplanamıyor; sayının kendisini isteyin "
                "(ör. “aylık sipariş sayısı”, “şehirlere göre müşteri sayısı”)."
            )
        if limit_match and not superlative and group:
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
        if special == "describe":
            if group:
                raise ValueError(f"Özet “{group}” kırılımıyla hazırlanamıyor; bir hesap yazın (ör. “{group} bazında ortalama”).")
            return self._query("describe", f"{target or 'Tüm sütunlar'} için temel istatistikler gösteriliyor.",
                               target_col=target, **common)

        # Ölçü ve hesap
        measure: AggFunc
        share_value = None
        if share:
            target, share_value = share
            measure, label = "share", f"“{target} = {share_value}” oranı"
        elif counted:
            target = self._countable(counted)
            measure = "nunique" if target else "count"
            label = f"farklı {target} sayısı" if target else "kayıt sayısı"
        elif target is None and chosen_agg is None and (group or grain or not superlative):
            measure, label = "count", "kayıt sayısı"
        else:
            target = target or self._default_measure()
            if chosen_agg:
                measure = chosen_agg
            elif superlative and explicit_group:
                measure = "min" if ascending else "max"  # "şehirlere göre en yüksek harcama"
            else:
                measure = "mean" if is_averaged_name(target) else "sum"  # "en yüksek puanlı şehir" ortalamaya bakar
                if special is None and not superlative and group is None and not grain:
                    measure = "sum" if re.search(_TOTAL_WORDS, self.text) else "mean"  # "harcama nedir?"
            label = f"{AGG_TR[measure]} {target}"

        shared = {**common, "target_col": target, "agg_func": measure, "share_value": share_value}
        if grain and group:
            raise ValueError(
                f"Hem zamana hem “{group}” sütununa göre kırılım birlikte gösterilemiyor; birini seçin ya da tek bir değer "
                f"yazın (ör. “İstanbul için aylık ciro” gibi)."
            )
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

    def _countable(self, counted: tuple[str, str | None]) -> str | None:
        """Farklı değerleri sayılacak sütun; None kayıtların sayılması demektir."""
        name, column = counted
        if column is None and name != "kayıt":
            self.notes.append(f"“{name}” numarası taşıyan bir sütun olmadığı için kayıtlar sayıldı.")
        unique = column is not None and self.frame[column].is_unique and self.frame[column].notna().all()
        return None if unique else column

    def _duration_query(
        self, duration: tuple[str, str], chosen_agg: AggFunc | None, group: str | None, grain: TimeGrain | None,
        superlative: re.Match | None, ascending: bool, limit: int, unsupported: object,
    ) -> StructuredDataQuery:
        start, end = duration
        if unsupported:
            raise ValueError("Süre için ortalama, medyan, en kısa ve en uzun değer hesaplanabilir; bu hesap desteklenmiyor.")
        if group and grain:
            raise ValueError(f"Hem zamana hem “{group}” sütununa göre kırılım birlikte gösterilemiyor; birini seçin.")
        extreme: AggFunc = "min" if ascending else "max"
        measure = chosen_agg or (extreme if superlative and not group and not grain else "mean")
        label = f"{ {'min': 'en kısa', 'max': 'en uzun'}.get(measure, AGG_TR[measure]) } süre (gün)"
        shared = {"filters": self.filters, "limit": limit, "ascending": ascending, "target_col": end, "since_col": start,
                  "agg_func": measure}
        if grain:
            return self._query("time_trend", f"{GRAIN_LABELS[grain].capitalize()} bazında {label} gösteriliyor.",
                               chart_type="line", time_col=start, time_grain=grain, **shared)
        if group:
            return self._query("groupby_agg", f"{group} bazında {label} gösteriliyor.", group_col=group, **shared)
        return self._query("groupby_agg", f"Seçilen kayıtlar için {label} hesaplanıyor.", **shared)

    def _time_column(self) -> str:
        used = next((item.column for item in self.filters if item.column in self.dates), None)
        mention = next(iter(self._mentions(self.dates, self.text)), None)
        return mention.column if mention else (used or self.dates[0])

    def _query(self, operation: str, explanation: str, **fields) -> StructuredDataQuery:
        return StructuredDataQuery(operation=operation, explanation=" ".join([explanation, *self.notes]), **fields)
