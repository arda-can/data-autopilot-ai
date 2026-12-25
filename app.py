"""Data Autopilot AI — Streamlit giriş noktası: veri kaynağı, ortak oturum durumu ve sayfa gezintisi.

Her sayfa `views/` altında yalnızca sunum yapar; iş mantığı `core/` içindedir. Otopilot sonucu, veri imzası
ve önbellekler oturum durumunda tutulur ve tüm sayfalarca paylaşılır (bkz. `views/common.py`).
"""

from __future__ import annotations

import streamlit as st

from core.demo_data import DEMO_FILENAME, write_demo_data
from core.formatting import escape_markdown
from core.ingestion import (
    content_signature,
    data_directory,
    excel_sheets,
    generate_sample_dirty_data,
    list_local_csv_files,
    read_local_csv,
    read_tabular_file,
)
from views.common import SINGLE_TABLE, init_state, load_dataset

st.set_page_config(page_title="Data Autopilot AI", page_icon="🚀", layout="wide")
init_state()

PAGES = [
    st.Page("views/genel_bakis.py", title="Genel Bakış", icon="🚀", default=True),
    st.Page("views/kalite.py", title="Kalite", icon="🧹"),
    st.Page("views/zaman_serisi.py", title="Zaman Serisi", icon="📈"),
    st.Page("views/model.py", title="Model", icon="🤖"),
    st.Page("views/musteri.py", title="Müşteri", icon="👥"),
    st.Page("views/deney.py", title="Deney", icon="🧪"),
    st.Page("views/rapor.py", title="Rapor", icon="📄"),
]
navigation = st.navigation(PAGES)


def _load_demo() -> None:
    path = data_directory() / DEMO_FILENAME
    if not path.exists():
        write_demo_data(path)
    load_dataset(lambda: read_local_csv(path), f"demo:{path.stat().st_mtime_ns}", path.name)


def _reset_source(*names: str) -> None:
    """Kaynak seçicisini boşaltır (anahtarı değişen widget sıfırdan çizilir).

    Seçili kalan dosya, her yeniden çalıştırmada demo verinin ya da yeni seçilen kaynağın yerine geçerdi.
    """
    for name in names:
        st.session_state[f"{name}_epoch"] = st.session_state.get(f"{name}_epoch", 0) + 1


def _source_key(name: str) -> str:
    return f"{name}_{st.session_state.get(f'{name}_epoch', 0)}"


# Paylaşılabilir demo bağlantısı: ?demo=1 ile açılan oturum demo veriyle başlar (yalnızca ilk açılışta).
if st.query_params.get("demo") == "1" and st.session_state.dataframe is None \
        and not st.session_state.get("demo_autoloaded"):
    st.session_state.demo_autoloaded = True
    _load_demo()

with st.sidebar:
    st.header("Veri Kaynağı")
    st.text_input(
        "Gemini API Key (isteğe bağlı)",
        type="password",
        key="api_key",
        help="Boş bırakılırsa KVKK maskeli metadata üzerinden güvenli yerel fallback kullanılır.",
    )
    work_mode = st.radio("Çalışma modu", [SINGLE_TABLE, "Çoklu tablo (data/ klasörü)"], key="work_mode")
    files = list_local_csv_files()
    selected, uploaded, sheet = "-- Seçin --", None, None
    if work_mode == SINGLE_TABLE:
        # Son seçilen kaynak geçerlidir: birini seçmek diğerini boşaltır.
        selected = st.selectbox("Yerel CSV seçin", ["-- Seçin --", *[p.name for p in files]],
                                key=_source_key("local_file"), on_change=_reset_source, args=("upload",))
        uploaded = st.file_uploader("CSV veya Excel (.xlsx) yükleyin", type=["csv", "xlsx"],
                                    key=_source_key("upload"), on_change=_reset_source, args=("local_file",))
        sheets = excel_sheets(uploaded, uploaded.name) if uploaded is not None else []
        if len(sheets) > 1:
            sheet = st.selectbox("Excel sayfası", sheets, key=f"sheet_{content_signature(uploaded)}",
                                 help=f"Dosyada veri içeren {len(sheets)} sayfa var; analiz tek sayfayla yapılır.")
    else:
        st.caption("Tablolar arası ilişkiler Genel Bakış sayfasında keşfedilir; onayladığınız plan tek tabloya birleştirilir.")
    if work_mode == SINGLE_TABLE and st.button(
        "Demo e-ticaret verisini yükle", key="demo_button", width="stretch",
        help="Sentetik veri: tekrar eden müşteriler, PII sütunları, kural ihlalleri, 2025'te kayma ve bir A/B deneyi.",
    ):
        _load_demo()
        _reset_source("local_file", "upload")
        st.rerun()
    if work_mode == SINGLE_TABLE and st.button("Örnek Kirli Türkçe Veri Üret ve Yükle", width="stretch"):
        path = generate_sample_dirty_data()
        load_dataset(lambda: read_local_csv(path), f"sample:{path.stat().st_mtime_ns}", path.name)
        _reset_source("local_file", "upload")
        st.rerun()

if uploaded is not None:
    load_dataset(
        # Önbellek anahtarı içerikten türetilir: aynı ad ve boyutta farklı dosya eski sonuçları göstermez.
        lambda: read_tabular_file(uploaded, uploaded.name, sheet),
        f"upload:{content_signature(uploaded)}:{sheet or ''}", uploaded.name,
    )
elif selected != "-- Seçin --":
    path = next(path for path in files if path.name == selected)
    file_stat = path.stat()
    load_dataset(
        lambda: read_local_csv(path), f"local:{path}:{file_stat.st_mtime_ns}:{file_stat.st_size}", path.name
    )

st.title("🚀 Data Autopilot AI")
st.caption("Sıfır tıklamalı, güvenli ve açıklanabilir otonom veri bilimi")
if st.session_state.get("load_error"):
    st.error(f"Dosya yüklenemedi: {escape_markdown(st.session_state.load_error)}")

navigation.run()
