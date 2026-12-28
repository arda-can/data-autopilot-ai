"""Sütun tipi çıkarımı: metin, sayı, tarih ve kimlik tespitinin tek doğruluk kaynağı."""

from __future__ import annotations

import re

import pandas as pd

_PYTHON_STRING = pd.StringDtype(storage="python")
_PROBE_SIZE = 2000

# --- Metin sütunları -------------------------------------------------------------------------


def is_text_series(series: pd.Series) -> bool:
    """pandas 2 (`object`) ve pandas 3 (`str`) metin sütunlarını birlikte tanır."""
    return bool(pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series))


def is_text_dtype_name(dtype: str) -> bool:
    return dtype in {"object", "str"} or dtype.startswith("string")


def text_columns(frame: pd.DataFrame) -> list:
    return [column for column in frame.columns if is_text_series(frame[column])]


def is_key_like(series: pd.Series) -> bool:
    """Anahtar olabilecek tip: metin veya tam sayı (boşluk yüzünden `17850.0` okunanlar dahil); tarih, ondalıklı
    sayı ve mantıksal değer değil."""
    if pd.api.types.is_datetime64_any_dtype(series) or pd.api.types.is_bool_dtype(series):
        return False
    if pd.api.types.is_integer_dtype(series) or is_text_series(series):
        return True
    if pd.api.types.is_float_dtype(series):
        values = series.dropna()
        return bool(len(values)) and bool((values % 1 == 0).all())
    return False


def value_text(series: pd.Series) -> pd.Series:
    """Değerlerin tek ve tutarlı metin karşılığı; boşlar boş kalır.

    Boş hücre içeren tam sayı sütunu pandas'ta ondalıklı olur; düz `astype(str)` 3 yerine "3.0" yazar ve
    "3" ile karşılaştırma sessizce başarısız olur. Tam sayı değerler burada her zaman "3" biçimindedir.
    """
    if pd.api.types.is_float_dtype(series) and is_key_like(series):
        text = series.astype("Int64").astype(str)
    else:
        text = series.astype(str)
    return text.where(series.notna())


def _as_text(series: pd.Series) -> pd.Series:
    """Regex işlemleri için Python `re` semantiğiyle çalışan, kırpılmış metin serisi."""
    return series.astype(_PYTHON_STRING).str.strip()


def _probe(series: pd.Series) -> pd.Series:
    present = series.dropna()
    return present.sample(_PROBE_SIZE, random_state=0) if len(present) > _PROBE_SIZE else present


# --- Sütun adı sezgileri ---------------------------------------------------------------------

_CAMEL_BOUNDARY = re.compile(r"(?<=[a-zçğıöşü0-9])(?=[A-ZÇĞİÖŞÜ])")
_TOKEN_SPLIT = re.compile(r"[^0-9a-zçğıöşü]+")
_FOLD = str.maketrans("çğıöşüâîû", "cgiosuaiu")


# İki değerli bir sütunda "olay gerçekleşti" anlamına gelen etiketler (dönüşüm, iade, sohbetteki oranlar).
POSITIVE_VALUES = ("Evet", "evet", "EVET", "True", "true", "1", "yes", "Yes", "Var", "var", "Başarılı")


def fold(text: str) -> str:
    """Küçük harfe çevirir ve Türkçe harfleri ASCII karşılığına indirger; metnin uzunluğu değişmez.

    `SATIŞ`, `satış` ve `satis` aynı kelimedir: Python `"I".lower()` için "i" verdiğinden büyük harfli Türkçe
    başlıklar ("AĞIRLIK" → "ağirlik") yalnızca katlanmış biçimde güvenle karşılaştırılabilir.
    """
    return text.replace("İ", "i").lower().translate(_FOLD)


def vocabulary(*words: str) -> frozenset[str]:
    """Sütun adı sözlüğü; `has_token` ile kullanılır. Türkçe ve ASCII yazımı ayrı ayrı yazmak gerekmez."""
    return frozenset(fold(word) for word in words)


_ID_TOKENS = vocabulary(
    "id", "ids", "uuid", "guid", "kimlik", "tckn", "tc", "zip", "posta", "postcode", "postal",
    "code", "kod", "kodu", "no", "numara", "numarası",
)
_SURNAME_TOKENS = vocabulary(
    "soyad", "soyadı", "adsoyad", "firstname", "lastname", "fullname", "surname",
)
# "adı" tek başına kişiye işaret etmez: "müşteri adı" kişi, "ürün adı" ya da "şehir adı" ise kategoridir.
_GENERIC_NAME_TOKENS = vocabulary("adı", "isim", "ismi")
_THING_TOKENS = vocabulary(
    "ürün", "kategori", "şehir", "il", "ilçe", "ülke", "bölge", "semt", "mahalle", "mağaza", "marka", "model",
    "kampanya", "kanal", "departman", "bölüm", "birim", "proje", "hizmet", "malzeme", "stok", "depo", "şube",
    "banka", "okul", "ders", "kitap", "film", "sayfa", "cihaz", "paket", "grup",
)
_PERSON_QUALIFIERS = vocabulary(
    "first", "last", "full", "customer", "user", "client", "person", "contact", "müşteri", "kullanıcı",
)
_GEO_TOKENS = vocabulary("lat", "lng", "lon", "long", "latitude", "longitude", "enlem", "boylam")


def name_tokens(name: object) -> list[str]:
    """Sütun adını kelimelere böler: `customerId`, `order_id`, `Müşteri Adı` → kelime listesi."""
    spaced = _CAMEL_BOUNDARY.sub("_", str(name)).replace("İ", "i").lower()
    return [token for token in (part.rstrip("0123456789") for part in _TOKEN_SPLIT.split(spaced)) if token]


def folded_tokens(name: object) -> set[str]:
    return {fold(token) for token in name_tokens(name)}


def has_token(name: object, words: frozenset[str]) -> bool:
    """Sütun adında `vocabulary(...)` kelimelerinden biri tam kelime olarak geçiyor mu?"""
    return bool(folded_tokens(name) & words)


def is_person_name_column(name: object) -> bool:
    """Ad, kişi adı/soyadı sütununa mı işaret ediyor? ("ürün adı" gibi nesne adları hariç)"""
    tokens = folded_tokens(name)
    if tokens & _SURNAME_TOKENS or tokens == {"ad"}:
        return True
    if tokens & _GENERIC_NAME_TOKENS:
        return not tokens & _THING_TOKENS
    return "name" in tokens and (len(tokens) == 1 or bool(tokens & _PERSON_QUALIFIERS))


def is_identifier_name(name: object) -> bool:
    """Ad, kimlik/kod/kişi adı sütununa işaret ediyor mu? Alt dize değil, tam kelime eşleşir."""
    return has_token(name, _ID_TOKENS) or is_person_name_column(name)


def is_identifier_column(series: pd.Series, name: object) -> bool:
    """Ada göre kimlik ya da neredeyse her satırı benzersiz metin sütunu."""
    if is_identifier_name(name):
        return True
    return bool(
        not pd.api.types.is_numeric_dtype(series)
        and not pd.api.types.is_datetime64_any_dtype(series)
        and series.nunique(dropna=True) >= max(50, int(len(series) * 0.95))
    )


# Dönem ya da grup içinde toplanması anlamsız ölçüler: puan, oran, sıcaklık, bakiye…
_AVERAGED = vocabulary(
    "puan", "puanı", "skor", "skoru", "score", "rating", "oran", "oranı", "rate", "ratio", "yüzde", "percent", "yaş",
    "yaşı", "age", "fiyat", "fiyatı", "price", "sıcaklık", "sıcaklığı", "temperature", "temp", "süre", "süresi",
    "duration", "hız", "hızı", "speed", "nem", "humidity", "basınç", "basıncı", "pressure", "gerilim", "voltage",
    "nabız", "bakiye", "bakiyesi", "balance", "stok", "stoku", "stock", "seviye", "seviyesi", "level", "kur", "kuru",
    "faiz", "faizi", "memnuniyet", "memnuniyeti", "satisfaction", "ortalama", "ortalaması", "average", "avg", "mean",
    "vize", "final", "notu",
)


def is_averaged_name(name: object) -> bool:
    """Ad, toplanınca anlamını yitiren bir ölçüyü mü gösteriyor? (“Nem (%)”, “değerlendirme_puanı”)"""
    return has_token(name, _AVERAGED) or any(sign in str(name) for sign in "%°")


def is_geo_coordinate_name(name: object) -> bool:
    return has_token(name, _GEO_TOKENS)


# --- Sayısal metin ---------------------------------------------------------------------------

_CURRENCY = r"(?:₺|\$|€|£|tl|try|usd|eur)"
_LEADING_UNIT = rf"^(?:{_CURRENCY}|%)\s*"
_TRAILING_UNIT = rf"\s*(?:{_CURRENCY}|%)$"
_TR_CURRENCY = r"₺|(?:^|[^a-z])(?:tl|try)(?:$|[^a-z])"
_TR_NUMBER = r"[+-]?(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d+)?"
_US_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CODE_LIKE = r"[+-]?0\d.*|\d{16,}"


def parse_numeric_text(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Para/sayı biçimli metni sayıya çevirir.

    Bir değer yalnızca *tamamı* sayı biçimindeyse geçerlidir (birim ve para simgesi hariç);
    içinde rakam geçen metinler, hash'ler, tarihler ve baştaki sıfırı anlamlı kodlar sayılmaz.
    Türkçe (`1.250,50`) ve ABD (`1,250.50`) biçimi sütun genelindeki kanıta göre seçilir.
    Dönüş: (float64 sayılar, geçerlilik maskesi).
    """
    text = _as_text(series)
    body = (
        text.str.replace(_LEADING_UNIT, "", regex=True, flags=re.IGNORECASE)
        .str.replace(_TRAILING_UNIT, "", regex=True, flags=re.IGNORECASE)
        .str.strip()
    )
    code_like = body.str.fullmatch(_CODE_LIKE, na=False).astype(bool)
    tr_ok = body.str.fullmatch(_TR_NUMBER, na=False).astype(bool) & ~code_like
    us_ok = body.str.fullmatch(_US_NUMBER, na=False).astype(bool) & ~code_like
    tr_votes = int((tr_ok & ~us_ok).sum())
    us_votes = int((us_ok & ~tr_ok).sum())
    if tr_votes != us_votes:
        turkish = tr_votes > us_votes
    else:
        turkish = bool(text.str.contains(_TR_CURRENCY, regex=True, flags=re.IGNORECASE, na=False).any())
    if turkish:
        valid = tr_ok
        normalized = body.str.replace(".", "", regex=False).str.replace(",", ".", regex=False)
    else:
        valid = us_ok
        normalized = body.str.replace(",", "", regex=False)
    numbers = pd.to_numeric(normalized.where(valid), errors="coerce").astype("float64")
    return numbers, valid


def numeric_text_ratio(series: pd.Series) -> float:
    """Boş olmayan değerlerin ne kadarı sayı biçiminde? Büyük sütunlarda örneklemle tahmin eder."""
    probe = _probe(series)
    if probe.empty:
        return 0.0
    return float(parse_numeric_text(probe)[1].mean())


# --- Tarih metni -----------------------------------------------------------------------------

_TIME_SUFFIX = r"(?:[ T]\d{1,2}:\d{2}.*)?"
_YEAR_FIRST = rf"\d{{4}}[-/.]\d{{1,2}}[-/.]\d{{1,2}}{_TIME_SUFFIX}"
_DAY_FIRST = rf"\d{{1,2}}[-/.]\d{{1,2}}[-/.]\d{{2,4}}{_TIME_SUFFIX}"
_PARTS = r"^(\d{1,2})[-/.](\d{1,2})[-/.]\d{2,4}"
_CLOCK = r"\d{1,2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?"
_UTC_OFFSET = r"\s*(?:Z|[+-]\d{2}:?\d{2}|[+-]\d{2})$"


def _formats(first: str, second: str) -> tuple[str, ...]:
    return tuple(
        f"{first}{separator}{second}{separator}%Y{time}"
        for separator in (".", "/", "-")
        for time in ("", " %H:%M:%S", " %H:%M")
    )


def _order_evidence(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(ilk parça > 12: gün-önce kanıtı, ikinci parça > 12: ay-önce kanıtı) maskeleri."""
    parts = text.str.extract(_PARTS).astype("Float64")
    return (parts[0] > 12).fillna(False).astype(bool), (parts[1] > 12).fillna(False).astype(bool)


def is_month_first(text: pd.Series) -> bool:
    """`12/31/2024` gibi değerler ay-önce (ABD) yazımın kanıtıdır. Kanıt yoksa Türkiye'deki gün-önce geçerlidir."""
    day_first, month_first = _order_evidence(text)
    return int(month_first.sum()) > int(day_first.sum())


def datetime_text_notes(series: pd.Series) -> list[str]:
    """Tarih metni okunurken verilen, sonucu etkileyen kararlar (audit kaydına yazılır)."""
    text = _as_text(series)
    notes = []
    if float(_probe(text).str.fullmatch(_DAY_FIRST, na=False).mean()) >= 0.5 and is_month_first(text):
        notes.append("Değerler ay-önce (ABD, aa/gg/yyyy) yazıldığı için ay önce okundu.")
    if text.str.contains(_CLOCK + _UTC_OFFSET, regex=True, na=False).any():
        notes.append("Saat dilimi eki çıkarıldı; saatler dosyada yazdığı gibi korundu.")
    return notes


def parse_datetime_text(series: pd.Series, min_ratio: float = 0.80) -> pd.Series | None:
    """Metin sütunu tarihse ayrıştırır, değilse `None` döner.

    Yıl-önce (ISO) biçim asla gün-önce varsayımıyla okunmaz; `2017-10-02` her zaman 2 Ekim'dir.
    Yıl-sonda biçimlerde (`02.10.2017`) sıra, sütunun tamamındaki kanıta göre seçilir: 12'den büyük parçalar
    hangi tarafın gün olduğunu gösterir; kanıt yoksa Türkiye'deki gün-önce kullanım geçerlidir. Seçilen sıraya
    uymayan değer ters okunmaz, boş kalır. Saat dilimi eki atılır, yazılı saat korunur.
    """
    if pd.api.types.is_datetime64_any_dtype(series):
        return series
    if not is_text_series(series):
        return None
    text = _as_text(series).str.replace(f"({_CLOCK}){_UTC_OFFSET}", r"\1", regex=True)
    present = int(text.notna().sum())
    probe = _probe(text)
    if probe.empty:
        return None
    year_first = float(probe.str.fullmatch(_YEAR_FIRST, na=False).mean())
    day_first = float(probe.str.fullmatch(_DAY_FIRST, na=False).mean())
    if max(year_first, day_first) < min_ratio:
        return None

    def ratio(parsed: pd.Series) -> float:
        return float(parsed.notna().sum() / present)

    if year_first >= day_first:
        best = pd.to_datetime(text, errors="coerce", format="ISO8601")
        if ratio(best) < min_ratio:
            best = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=False)
    else:
        month_first = is_month_first(text)
        best = max(
            (pd.to_datetime(text, errors="coerce", format=fmt)
             for fmt in (_formats("%m", "%d") if month_first else _formats("%d", "%m"))),
            key=ratio,
        )
        if ratio(best) < min_ratio:
            best = pd.to_datetime(text, errors="coerce", format="mixed", dayfirst=not month_first)
            # pandas "mixed" kipinde sıraya uymayan değeri sessizce ters okur; böyle değerler boş bırakılır.
            best = best.mask(_order_evidence(text)[0 if month_first else 1])
    return best if ratio(best) >= min_ratio else None
