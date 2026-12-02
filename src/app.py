"""
LaptopKu - Sistem Pendukung Keputusan Pemilihan Laptop
Metode: K-Means Clustering + TOPSIS Adaptif

Jalankan:
py -3.11 -m streamlit run app.py
"""

import os
import io
import pandas as pd
import streamlit as st
import spk_core as core


# =====================================================
# 1. KONFIGURASI HALAMAN
# =====================================================

st.set_page_config(
    page_title="LaptopKu | Smart Laptop Recommendation",
    page_icon="💻",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =====================================================
# 2. CUSTOM CSS - HARMONIOUS MODERN TECH UI
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@600;700&display=swap');

/* ===== PALET WARNA SENADA =====
   Latar utama : #F5F8FC (Soft Ice Slate)
   Permukaan   : #FFFFFF & #F0F5FC
   Aksen utama : #1E40AF -> #2563EB (Cobalt Blue)
   Aksen kedua : #0E7490 (Deep Cyan)
   Teks utama  : #0F172A (Slate 900)
   Teks sekunder: #334155 (Slate 700)
   Garis halus : #CBD5E1 & #BFDBFE
*/

html, body, .stApp {
    background:
        radial-gradient(circle at 6% 4%, rgba(37, 99, 235, 0.07), transparent 36%),
        radial-gradient(circle at 94% 8%, rgba(14, 116, 144, 0.06), transparent 34%),
        #F5F8FC !important;
    color: #0F172A !important;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
}

#MainMenu, footer, header {
    visibility: hidden;
}

.block-container {
    max-width: 1240px;
    padding: 1.75rem 2.25rem 3.2rem;
}

.stMarkdown, .stMarkdown p, .stMarkdown li, .stText {
    color: #1E293B !important;
    font-size: 15px;
    line-height: 1.75;
}

h1, h2, h3, h4,
.stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4 {
    color: #0F172A !important;
    font-weight: 800 !important;
    letter-spacing: -0.02em;
    font-family: 'Plus Jakarta Sans', 'Segoe UI', sans-serif !important;
}

/* ===== HERO HEADER ===== */

.hero {
    background:
        radial-gradient(circle at 86% 22%, rgba(56, 189, 248, 0.25), transparent 30%),
        linear-gradient(128deg, #0F172A 0%, #1E3A8A 55%, #1D4ED8 100%);
    padding: 40px 44px;
    border-radius: 24px;
    color: #FFFFFF !important;
    margin-bottom: 22px;
    position: relative;
    overflow: hidden;
    border: 1px solid rgba(191, 219, 254, 0.25);
    box-shadow: 0 18px 36px -14px rgba(15, 23, 42, 0.28);
}

.hero:after {
    content: "💻";
    position: absolute;
    right: 48px;
    top: 24px;
    font-size: 112px;
    opacity: 0.14;
    transform: rotate(-8deg);
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.28);
    padding: 6px 15px;
    border-radius: 999px;
    color: #F8FAFC !important;
    font-size: 11px;
    font-weight: 800;
    letter-spacing: 1.3px;
    margin-bottom: 14px;
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 40px !important;
    font-weight: 800 !important;
    margin: 0 0 10px 0 !important;
    line-height: 1.15 !important;
}

.hero p {
    color: #E2E8F0 !important;
    font-size: 15px !important;
    max-width: 660px;
    margin-bottom: 0;
    line-height: 1.72;
}

/* ===== FEATURE CARDS ===== */

.feature-card {
    background: #FFFFFF;
    padding: 22px 24px;
    border-radius: 20px;
    border: 1px solid #CBD5E1;
    border-top: 4px solid #2563EB;
    min-height: 132px;
    margin-bottom: 14px;
    box-shadow: 0 6px 18px -8px rgba(15, 23, 42, 0.06);
    transition: transform 0.2s ease, box-shadow 0.2s ease, border-color 0.2s ease;
}

.feature-card:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 24px -8px rgba(29, 78, 216, 0.14);
    border-color: #93C5FD;
}

.feature-card h3 {
    color: #0F172A !important;
    font-size: 16.5px !important;
    font-weight: 800 !important;
    margin: 0 0 7px 0 !important;
}

.feature-card p {
    color: #334155 !important;
    font-size: 13.8px !important;
    line-height: 1.65;
    margin-bottom: 0;
}

/* ===== SECTION HEADER & GROUP LABEL ===== */

.section-header-box {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 20px;
    padding: 20px 24px;
    margin-top: 8px;
    margin-bottom: 18px;
    box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.05);
}

.section-title {
    color: #0F172A !important;
    font-size: 23px !important;
    font-weight: 800 !important;
    margin: 0 0 4px 0 !important;
}

.section-desc {
    color: #334155 !important;
    font-size: 14.2px !important;
    margin: 0 !important;
    line-height: 1.68;
}

.group-title {
    display: flex;
    align-items: center;
    gap: 8px;
    color: #0F172A !important;
    font-size: 17px !important;
    font-weight: 800 !important;
    margin: 10px 0 14px 0;
    padding: 8px 14px;
    background: #EBF2FC;
    border-left: 4px solid #1D4ED8;
    border-radius: 10px;
}

/* ===== INFORMATION CARD ===== */

.info-card {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 5px solid #2563EB;
    border-radius: 18px;
    padding: 20px 24px;
    margin-bottom: 14px;
    box-shadow: 0 5px 16px -8px rgba(15, 23, 42, 0.06);
}

.info-card h3 {
    color: #0F172A !important;
    font-size: 17px !important;
    font-weight: 800 !important;
    margin: 0 0 8px 0 !important;
    display: flex;
    align-items: center;
    gap: 10px;
}

.info-card p {
    color: #334155 !important;
    font-size: 14.2px !important;
    line-height: 1.72;
    margin-bottom: 6px;
}

.info-card p:last-child {
    margin-bottom: 0;
}

.step-badge {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: #1D4ED8;
    color: #FFFFFF !important;
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px;
    font-weight: 700;
    padding: 4px 10px;
    border-radius: 999px;
    letter-spacing: 0.4px;
}

.scale-pills {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}

.scale-pill {
    background: #EFF6FF;
    border: 1px solid #BFDBFE;
    color: #0F172A !important;
    font-size: 12.8px;
    font-weight: 500;
    padding: 5px 12px;
    border-radius: 999px;
}

.scale-pill b {
    color: #1D4ED8 !important;
    font-weight: 800;
}

/* ===== TABS NAVIGATION (KONTRAS JELAS & SENADA) ===== */

.stTabs {
    margin-top: 6px;
}

.stTabs [data-baseweb="tab-list"],
.stTabs div[role="tablist"] {
    display: flex !important;
    gap: 8px !important;
    background: #FFFFFF !important;
    padding: 8px !important;
    border-radius: 16px !important;
    border: 1px solid #CBD5E1 !important;
    box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.06) !important;
}

.stTabs [data-baseweb="tab"],
.stTabs [data-testid="stTab"],
.stTabs button[role="tab"] {
    background: #F1F5F9 !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 11px !important;
    padding: 11px 20px !important;
    color: #0F172A !important;
    opacity: 1 !important;
    transition: all 0.18s ease !important;
}

.stTabs [data-baseweb="tab"] p,
.stTabs [data-baseweb="tab"] span,
.stTabs [data-baseweb="tab"] div,
.stTabs [data-testid="stTab"] p,
.stTabs [data-testid="stTab"] span,
.stTabs button[role="tab"] p,
.stTabs button[role="tab"] span {
    color: #0F172A !important;
    font-weight: 700 !important;
    font-size: 14px !important;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab"]:hover,
.stTabs [data-testid="stTab"]:hover,
.stTabs button[role="tab"]:hover {
    background: #E0ECFF !important;
    border-color: #60A5FA !important;
}

.stTabs [data-baseweb="tab"]:hover *,
.stTabs [data-testid="stTab"]:hover *,
.stTabs button[role="tab"]:hover * {
    color: #1E3A8A !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"],
.stTabs [data-testid="stTab"][aria-selected="true"],
.stTabs button[role="tab"][aria-selected="true"] {
    background: #1D4ED8 !important;
    border-color: #1D4ED8 !important;
    color: #FFFFFF !important;
    box-shadow: 0 6px 14px -4px rgba(29, 78, 216, 0.35) !important;
}

.stTabs [data-baseweb="tab"][aria-selected="true"] *,
.stTabs [data-testid="stTab"][aria-selected="true"] *,
.stTabs button[role="tab"][aria-selected="true"] * {
    color: #FFFFFF !important;
    font-weight: 800 !important;
    opacity: 1 !important;
}

.stTabs [data-baseweb="tab-highlight"],
.stTabs [data-baseweb="tab-border"],
.stTabs div[data-baseweb="tab-highlight"],
.stTabs div[data-baseweb="tab-border"] {
    display: none !important;
    background: transparent !important;
    height: 0 !important;
}

/* ===== INPUT AREA, SLIDER & BUDGET BOX ===== */

.budget-card {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 18px;
    padding: 20px 22px;
    box-shadow: 0 4px 14px -6px rgba(15, 23, 42, 0.05);
}

.stSlider label,
.stSlider label p,
.stSelectbox label,
.stSelectbox label p,
.stNumberInput label,
.stNumberInput label p,
.stCheckbox label,
.stCheckbox label p,
.stCheckbox span {
    color: #0F172A !important;
    font-weight: 700 !important;
    font-size: 14.2px !important;
}

[data-testid="stSlider"] {
    padding: 14px 18px;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 16px;
    margin-bottom: 12px;
    box-shadow: 0 4px 12px -6px rgba(15, 23, 42, 0.05);
}

[data-testid="stSlider"]:hover {
    border-color: #60A5FA;
}

[data-testid="stSliderTickBarMin"],
[data-testid="stSliderTickBarMax"],
[data-testid="stThumbValue"] {
    color: #0F172A !important;
    font-weight: 700 !important;
}

[data-baseweb="select"] > div,
[data-testid="stNumberInput"] input {
    border-radius: 12px !important;
    border: 1.5px solid #94A3B8 !important;
    background-color: #F8FAFC !important;
    color: #0F172A !important;
    font-weight: 600 !important;
}

[data-baseweb="select"] span,
[data-baseweb="select"] div {
    color: #0F172A !important;
}

[data-baseweb="select"] > div:focus-within,
[data-testid="stNumberInput"] input:focus {
    border-color: #1D4ED8 !important;
    background-color: #FFFFFF !important;
    box-shadow: 0 0 0 3px rgba(29, 78, 216, 0.15);
}

/* ===== BUTTONS ===== */

.stButton > button {
    background: linear-gradient(120deg, #1E3A8A 0%, #1D4ED8 55%, #0E7490 100%) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 14px !important;
    min-height: 52px;
    padding: 0 26px;
    font-size: 15.5px !important;
    font-weight: 800 !important;
    box-shadow: 0 10px 22px -6px rgba(29, 78, 216, 0.38);
    transition: all 0.2s ease;
}

.stButton > button p {
    color: #FFFFFF !important;
    font-weight: 800 !important;
}

.stButton > button:hover {
    background: linear-gradient(120deg, #172554 0%, #1E40AF 55%, #155E75 100%) !important;
    transform: translateY(-2px);
    box-shadow: 0 14px 26px -6px rgba(29, 78, 216, 0.46);
}

.stDownloadButton > button {
    background: #EFF6FF !important;
    color: #1E3A8A !important;
    border: 1.5px solid #93C5FD !important;
    border-radius: 13px !important;
    font-weight: 800 !important;
    min-height: 48px;
    transition: all 0.2s ease;
}

.stDownloadButton > button p {
    color: #1E3A8A !important;
    font-weight: 800 !important;
}

.stDownloadButton > button:hover {
    background: #DBEAFE !important;
    border-color: #3B82F6 !important;
}

/* ===== METRIC CARDS ===== */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 5px solid #0E7490;
    padding: 18px 22px;
    border-radius: 18px;
    box-shadow: 0 5px 16px -6px rgba(15, 23, 42, 0.06);
}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {
    color: #334155 !important;
    font-size: 13.8px !important;
    font-weight: 700 !important;
}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {
    color: #0F172A !important;
    font-family: 'JetBrains Mono', 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 800 !important;
}

/* ===== DATAFRAME & ALERT ===== */

[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 6px 18px -6px rgba(15, 23, 42, 0.06);
}

[data-testid="stAlert"] {
    border-radius: 14px;
    border: 1px solid #93C5FD;
}

[data-testid="stAlert"] p {
    color: #0F172A !important;
    font-weight: 600 !important;
}

hr {
    border: none;
    border-top: 1.5px solid #CBD5E1;
    margin: 24px 0;
}

/* ===== FOOTER ===== */

.footer {
    text-align: center;
    color: #334155 !important;
    font-size: 13px;
    padding: 18px 0 12px;
    line-height: 1.9;
}

.footer-card {
    display: inline-block;
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #1D4ED8;
    border-radius: 18px;
    padding: 18px 34px;
    color: #334155 !important;
    box-shadow: 0 6px 16px -6px rgba(15, 23, 42, 0.06);
}

.footer-card b {
    color: #0F172A !important;
    font-size: 14.5px;
}

/* ===== RESPONSIVE ===== */

@media (max-width: 768px) {

    .block-container {
        padding: 1rem 1rem 2rem;
    }

    .hero {
        padding: 28px 22px;
        border-radius: 20px;
    }

    .hero h1 {
        font-size: 29px !important;
    }

    .hero p {
        font-size: 14px !important;
        max-width: 85%;
    }

    .hero:after {
        right: 12px;
        top: 22px;
        font-size: 64px;
    }

    .feature-card {
        padding: 18px;
        min-height: auto;
    }

    .stTabs [data-baseweb="tab-list"],
    div[role="tablist"] {
        gap: 5px !important;
        padding: 6px !important;
    }

    .stTabs [data-baseweb="tab"],
    button[role="tab"] {
        padding: 9px 11px !important;
        font-size: 12.5px !important;
    }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. MEMUAT SISTEM
# =====================================================

@st.cache_resource(show_spinner="Menyiapkan sistem rekomendasi...")
def muat_sistem(data_laptop_bytes=None):

    if data_laptop_bytes is not None:

        df_laptop = pd.read_csv(
            io.BytesIO(data_laptop_bytes),
            encoding="latin-1"
        )

    else:

        df_laptop = core.muat_laptop()

    return core.SPKLaptop(df_laptop=df_laptop)


# =====================================================
# 4. HEADER WEBSITE
# =====================================================

st.markdown("""
<div class="hero">
    <div class="hero-tag">✦ SMART LAPTOP RECOMMENDATION</div>
    <h1>Find Your Perfect Laptop.</h1>
    <p>
        Bingung memilih laptop yang sesuai kebutuhan?
        LaptopKu membantu mahasiswa menemukan laptop ideal
        berdasarkan prioritas spesifikasi dan anggaran
        menggunakan sistem pendukung keputusan.
    </p>
</div>
""", unsafe_allow_html=True)


# =====================================================
# 5. FITUR UNGGULAN
# =====================================================

f1, f2, f3 = st.columns(3)

with f1:
    st.markdown("""
    <div class="feature-card">
        <h3>🎯 Personal Recommendation</h3>
        <p>Rekomendasi berdasarkan kebutuhan dan prioritas setiap pengguna.</p>
    </div>
    """, unsafe_allow_html=True)

with f2:
    st.markdown("""
    <div class="feature-card">
        <h3>🧠 Smart Calculation</h3>
        <p>Menggunakan kombinasi metode K-Means Clustering dan TOPSIS.</p>
    </div>
    """, unsafe_allow_html=True)

with f3:
    st.markdown("""
    <div class="feature-card">
        <h3>💰 Budget Friendly</h3>
        <p>Sesuaikan rekomendasi laptop dengan anggaran pembelianmu.</p>
    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 6. MEMUAT DATASET OTOMATIS
# =====================================================

try:
    if not os.path.exists(core.PATH_LAPTOP):
        st.error(
            "Dataset laptop tidak ditemukan. "
            "Pastikan file laptop_price.csv berada di folder data."
        )
        st.stop()

    spk = muat_sistem()

except Exception as e:
    st.error(f"Gagal memuat dataset laptop: {e}")
    st.stop()


# =====================================================
# 7. NAVIGASI PENGGUNA
# =====================================================

tab_rek, tab_panduan, tab_tentang = st.tabs([
    "🎯 Rekomendasi Laptop",
    "📖 Panduan",
    "ℹ️ Tentang Sistem"
])


# =====================================================
# TAB 1: REKOMENDASI LAPTOP
# =====================================================

with tab_rek:

    st.markdown("""
    <div class="section-header-box">
        <div class="section-title">🎯 Pilih Laptop Sesuai Kebutuhanmu</div>
        <p class="section-desc">
            Atur tingkat kepentingan setiap kriteria dan temukan
            laptop yang paling sesuai dengan kebutuhanmu.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Petunjuk pengisian
    st.markdown("""
    <div class="info-card">
        <h3>📌 Petunjuk Pengisian Preferensi</h3>
        <p>
        Berikan nilai 1 sampai 5 untuk setiap kriteria.
        Semakin tinggi nilai, semakin penting kriteria tersebut
        dalam pemilihan laptop.
        </p>
        <div class="scale-pills">
            <span class="scale-pill"><b>1</b> = Sangat Tidak Penting</span>
            <span class="scale-pill"><b>2</b> = Tidak Penting</span>
            <span class="scale-pill"><b>3</b> = Cukup Penting</span>
            <span class="scale-pill"><b>4</b> = Penting</span>
            <span class="scale-pill"><b>5</b> = Sangat Penting</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="group-title">⚙️ Atur Prioritas Kriteria</div>', unsafe_allow_html=True)

    # Slider preferensi
    cols = st.columns(3)

    skor = []

    for i, kr in enumerate(core.KRITERIA):

        with cols[i % 3]:

            nilai = st.slider(
                kr,
                min_value=1,
                max_value=5,
                value=3,
                key=f"preferensi_{i}"
            )

            skor.append(nilai)

    st.divider()

    # Anggaran
    st.markdown('<div class="group-title">💰 Pengaturan Anggaran</div>', unsafe_allow_html=True)

    st.markdown('<div class="budget-card">', unsafe_allow_html=True)
    col1, col2 = st.columns(2)

    with col1:

        top_n = st.selectbox(
            "Jumlah rekomendasi laptop",
            options=[3, 5, 10, 15, 20, 30, 50],
            index=1
        )

        kurs_eur_idr = st.number_input(
            "Kurs estimasi 1 € ke Rupiah (Rp)",
            min_value=10000,
            max_value=30000,
            value=17500,
            step=100,
            help="Digunakan untuk menampilkan perkiraan harga dalam Rupiah karena dataset asli menggunakan Euro (€)."
        )

    with col2:

        pakai_harga = st.checkbox(
            "Aktifkan batas harga maksimum"
        )

        if pakai_harga:

            harga_maks = st.number_input(
                "Harga maksimum (€)",
                min_value=100,
                max_value=10000,
                value=1500,
                step=100
            )

            estimasi_rp = harga_maks * kurs_eur_idr
            st.caption(
                f"💱 Estimasi dalam Rupiah: **Rp {estimasi_rp:,.0f}**".replace(",", ".")
            )

        else:

            harga_maks = None
    st.markdown('</div>', unsafe_allow_html=True)

    st.write("")

    # Tombol cari
    cari = st.button(
        "🔍 Cari Laptop Terbaik",
        type="primary",
        use_container_width=True
    )

    if cari:

        try:

            klaster, bobot, rek = spk.rekomendasi(
                skor,
                top_n=int(top_n),
                harga_maks=harga_maks
            )

            st.session_state["hasil_rekomendasi"] = rek.copy()
            st.session_state["hasil_harga"] = harga_maks
            st.session_state["hasil_kurs"] = kurs_eur_idr
            st.session_state["sudah_mencari"] = True

        except ValueError as e:

            st.error(str(e))
            st.session_state["sudah_mencari"] = False

    # =================================================
    # HASIL REKOMENDASI
    # =================================================

    if st.session_state.get("sudah_mencari", False):

        rek = st.session_state["hasil_rekomendasi"]

        st.divider()

        st.markdown("""
        <div class="section-header-box">
            <div class="section-title">🏆 Hasil Rekomendasi Laptop</div>
            <p class="section-desc">
                Berikut alternatif laptop berdasarkan hasil perhitungan
                preferensi dan metode TOPSIS.
            </p>
        </div>
        """, unsafe_allow_html=True)

        if len(rek) > 0:

            # Ringkasan
            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Laptop ditemukan",
                    f"{len(rek)} Laptop"
                )

            with col2:

                harga = st.session_state["hasil_harga"]
                kurs = st.session_state.get("hasil_kurs", 17500)

                if harga is not None:
                    harga_rp = f"Rp {harga * kurs:,.0f}".replace(",", ".")
                    st.metric(
                        "Batas anggaran",
                        f"€ {harga:,.0f}",
                        delta=f"≈ {harga_rp}",
                        delta_color="off"
                    )
                else:
                    st.metric(
                        "Batas anggaran",
                        "Tidak dibatasi"
                    )

            st.write("")

            # Laptop terbaik
            st.markdown("""
            <div class="info-card">
                <h3>⭐ Rekomendasi Utama</h3>
                <p>
                Laptop pada peringkat pertama merupakan alternatif
                dengan nilai preferensi TOPSIS tertinggi berdasarkan
                perhitungan sistem.
                </p>
            </div>
            """, unsafe_allow_html=True)

            st.dataframe(
                rek.head(1),
                hide_index=True,
                use_container_width=True
            )

            # Semua hasil
            st.markdown('<div class="group-title">📋 Daftar Rekomendasi</div>', unsafe_allow_html=True)

            st.dataframe(
                rek,
                hide_index=True,
                use_container_width=True
            )

            # Download
            st.download_button(
                label="⬇️ Unduh Hasil Rekomendasi",
                data=rek.to_csv(index=False).encode("utf-8"),
                file_name="hasil_rekomendasi_laptop.csv",
                mime="text/csv",
                use_container_width=True
            )

            if len(rek) < top_n:

                st.info(
                    "Jumlah laptop yang ditemukan lebih sedikit "
                    "dari jumlah yang diminta karena batas harga."
                )

        else:

            st.warning(
                "Tidak ditemukan laptop yang sesuai dengan kriteria. "
                "Silakan ubah preferensi atau batas harga."
            )


# =====================================================
# TAB 2: PANDUAN
# =====================================================

with tab_panduan:

    st.markdown("""
    <div class="section-header-box">
        <div class="section-title">📖 Panduan Penggunaan</div>
        <p class="section-desc">
            Ikuti langkah berikut untuk mendapatkan rekomendasi laptop.
        </p>
    </div>
    """, unsafe_allow_html=True)

    panduan = [
        (
            "01",
            "🎯 Pilih Prioritas Kriteria",
            "Atur tingkat kepentingan setiap kriteria laptop "
            "menggunakan skala 1 sampai 5."
        ),
        (
            "02",
            "💰 Tentukan Anggaran",
            "Pilih jumlah rekomendasi laptop dan aktifkan "
            "batas harga jika diperlukan."
        ),
        (
            "03",
            "🔍 Cari Rekomendasi",
            "Tekan tombol Cari Laptop Terbaik untuk memulai "
            "proses perhitungan sistem."
        ),
        (
            "04",
            "🏆 Lihat Hasil",
            "Sistem menampilkan alternatif laptop berdasarkan "
            "urutan nilai preferensi TOPSIS."
        ),
        (
            "05",
            "⬇️ Unduh Hasil",
            "Simpan daftar rekomendasi dalam format CSV "
            "jika diperlukan."
        )
    ]

    for nomor, judul, deskripsi in panduan:

        st.markdown(f"""
        <div class="info-card">
            <h3><span class="step-badge">STEP {nomor}</span> {judul}</h3>
            <p>{deskripsi}</p>
        </div>
        """, unsafe_allow_html=True)


# =====================================================
# TAB 3: TENTANG SISTEM
# =====================================================

with tab_tentang:

    st.markdown("""
    <div class="section-header-box">
        <div class="section-title">ℹ️ Tentang LaptopKu</div>
        <p class="section-desc">
            Kenali sistem pendukung keputusan pemilihan laptop.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <h3>💻 Sistem Pendukung Keputusan Pemilihan Laptop</h3>
        <p>
        LaptopKu merupakan aplikasi sistem pendukung keputusan
        yang membantu mahasiswa memilih laptop berdasarkan
        kebutuhan, prioritas kriteria, dan anggaran pembelian.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="group-title">🧠 Metode yang Digunakan</div>', unsafe_allow_html=True)

    m1, m2 = st.columns(2)

    with m1:
        st.markdown("""
        <div class="info-card">
            <h3>1. K-Means Clustering</h3>
            <p>
            Digunakan untuk mengelompokkan preferensi pengguna
            berdasarkan tingkat kepentingan kriteria.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with m2:
        st.markdown("""
        <div class="info-card">
            <h3>2. TOPSIS</h3>
            <p>
            Digunakan untuk menentukan peringkat alternatif laptop
            berdasarkan bobot kriteria dan nilai preferensi.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="group-title">🎯 Tujuan Sistem</div>', unsafe_allow_html=True)

    st.markdown("""
    <div class="info-card">
        <p>✓ Membantu mahasiswa memilih laptop sesuai kebutuhan.</p>
        <p>✓ Mempermudah perbandingan berbagai alternatif laptop.</p>
        <p>✓ Memberikan rekomendasi berdasarkan preferensi pengguna.</p>
        <p>✓ Membantu mempertimbangkan anggaran pembelian.</p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "Hasil rekomendasi merupakan hasil perhitungan sistem "
        "berdasarkan data laptop dan preferensi pengguna."
    )


# =====================================================
# 8. FOOTER
# =====================================================

st.markdown("""
<hr>
<div class="footer">
    <div class="footer-card">
        <b>LaptopKu</b> · Smart Laptop Recommendation
        <br>
        Sistem Pendukung Keputusan Pemilihan Laptop
        <br>
        K-Means Clustering + TOPSIS Adaptif
        <br>
        Teknik Komputer · Universitas Negeri Makassar
    </div>
</div>
""", unsafe_allow_html=True)