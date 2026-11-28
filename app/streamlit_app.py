"""SentimJKN: dasbor analisis sentimen ulasan mobileJKN (dataset IGAR), bagian 4.4 artikel.

Aplikasi hanya MEMBACA hasil skrip di src/ (tidak melatih model):
- data/processed/mobilejkn_clean.csv  (preprocess.py)
- data/processed/mobilejkn_text_pred.csv (version_trend.py; prediksi teks lintas lipat)
- reports/*.csv dan *.png (eda.py, label_check.py, train_eval.py, version_trend.py)

Aturan angka: bila filter waktu dan versi dalam keadaan bawaan (rentang penuh, semua versi),
tabel tren tahun/kuartal dan tabel versi diambil langsung dari reports/. Bila filter diubah,
angka dihitung ulang dari data dengan cara yang sama (proporsi dan interval Wilson), dan
asal angka selalu ditulis di bawah tabel/grafik. Tab "Korpus dan Metode" memeriksa bahwa
hitungan ulang tanpa filter sama dengan reports/.

Privasi (NF-05): tidak ada nama atau id pengguna yang ditampilkan atau diekspor.

Jalankan dari akar repo: streamlit run app/streamlit_app.py
"""
import re
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from scipy import stats
from sklearn.feature_extraction.text import CountVectorizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402  (satu sumber jalur, seed, dan ambang)

st.set_page_config(page_title="SentimJKN", page_icon=":bar_chart:", layout="wide")

# ---------------------------------------------------------------------------
# Konstanta tampilan
# ---------------------------------------------------------------------------
COL_ID = "id_baris"           # indeks baris IGAR; dipakai internal untuk menggabung, tidak ditampilkan
COL_PRED = "pred_teks"
COL_TGL = "tanggal"
COL_UNIT = "unit_versi"
TANPA_VERSI = "(tanpa appVersion)"
SERI = {"rating": C.COL_LABEL, "teks": COL_PRED}
NAMA_SERI = {"rating": "Label Rating (labelScoreBase)", "teks": "Prediksi Model Teks (TF-IDF + LR)"}
KELAS_ID = {"Negative": "Negatif", "Neutral": "Netral", "Positive": "Positif"}
URUT_TAMPIL = ["Positive", "Neutral", "Negative"]
WARNA = {"Positif": "#16a34a", "Netral": "#6b7280", "Negatif": "#dc2626"}
SKALA_WARNA = alt.Scale(domain=list(WARNA), range=list(WARNA.values()))
Z_CI = stats.norm.ppf(1 - (1 - C.CI_LEVEL) / 2)

# Berkas reports/ yang dipakai beserta skrip pembuatnya (untuk pesan bila hilang)
LAPORAN = {
    "eda": (C.EDA_SUMMARY_CSV, "src/eda.py"),
    "versi": (C.TREND_BY_VERSION_CSV, "src/version_trend.py"),
    "tahun": (C.TREND_BY_YEAR_CSV, "src/version_trend.py"),
    "uji_versi": (C.VERSION_TESTS_CSV, "src/version_trend.py"),
    "syarat_sah": (C.VALIDITY_CHECK_CSV, "src/version_trend.py"),
    "model": (C.MODEL_COMPARISON_CSV, "src/train_eval.py"),
    "per_kelas": (C.PER_CLASS_METRICS_CSV, "src/train_eval.py"),
    "kappa": (C.AGREEMENT_KAPPA_CSV, "src/label_check.py (setelah anotasi terisi)"),
    "vader": (C.RATING_VS_VADER_CSV, "src/label_check.py"),
}
GAMBAR = {"cm": C.CONFUSION_MATRIX_PNG, "tren": C.TREND_PLOT_PNG}


def pct(x, d=1):
    """Format proporsi 0-1 menjadi persen bergaya Indonesia (koma desimal)."""
    if x is None or pd.isna(x):
        return "-"
    return f"{x * 100:.{d}f}%".replace(".", ",")


def angka(x):
    """Format bilangan bulat dengan titik ribuan."""
    return f"{int(x):,}".replace(",", ".")


def desimal(x, d=4):
    if x is None or pd.isna(x):
        return "-"
    return f"{x:.{d}f}".replace(".", ",")


def kunci_versi(v):
    """Urutan versi per bagian angka (1.9 < 1.10), sama dengan version_trend.version_key."""
    return tuple(int(x) for x in str(v).split("."))


def info_hilang(kunci):
    path, skrip = LAPORAN[kunci]
    st.info(f"Bagian ini nonaktif: berkas `{path.relative_to(ROOT)}` belum ada. "
            f"Jalankan `.venv/bin/python {skrip}` dari akar repo, lalu muat ulang halaman.")


# ---------------------------------------------------------------------------
# Pemuatan data (F-01)
# ---------------------------------------------------------------------------
def cek_data_wajib():
    hilang = [p for p in (C.CLEAN_CSV, C.TEXT_PRED_CSV) if not p.exists()]
    if not hilang:
        return
    st.title("SentimJKN")
    st.error("Berkas data belum tersedia, aplikasi tidak dapat dimuat:\n\n"
             + "\n".join(f"- `{p.relative_to(ROOT)}`" for p in hilang))
    st.markdown(
        "Data tidak ikut di repo. Langkah menyiapkan (dari akar repo, lihat `README.md`):\n"
        "1. Unduh dataset IGAR dan letakkan di `data/raw/IGAR Indonesian Government App Review Dataset/`.\n"
        "2. `.venv/bin/python src/eda.py`\n"
        "3. `.venv/bin/python src/preprocess.py` (membuat `mobilejkn_clean.csv`)\n"
        "4. `.venv/bin/python src/label_check.py` dan `.venv/bin/python src/train_eval.py`\n"
        "5. `.venv/bin/python src/version_trend.py` (membuat `mobilejkn_text_pred.csv` dan tren)")
    st.stop()


def mtime(path):
    return path.stat().st_mtime if path.exists() else 0.0


@st.cache_data(show_spinner=False)
def baca_csv(path_str, _mtime):
    return pd.read_csv(path_str)


def laporan(kunci):
    path = LAPORAN[kunci][0]
    if not path.exists():
        return None
    return baca_csv(str(path), mtime(path))


@st.cache_data(show_spinner="Memuat data ulasan ...")
def muat_data(_m1, _m2, _m3):
    clean = pd.read_csv(C.CLEAN_CSV, keep_default_na=False, na_values={C.COL_VERSION: [""]},
                        dtype={C.COL_VERSION: str})
    clean = clean.rename(columns={"Unnamed: 0": COL_ID})
    pred = pd.read_csv(C.TEXT_PRED_CSV)
    info = {"n_bersih": len(clean),
            "n_tanpa_teks": int(clean[C.COL_TEXT_EMPTY].sum()),
            "pct_versi_kosong": clean[C.COL_VERSION].isna().mean() * 100,
            "n_versi_asli": int(clean[C.COL_VERSION].nunique()),
            "kolom_csv": list(clean.columns),
            "n_pred": len(pred)}
    # Kedua seri dibandingkan pada baris yang sama: baris bertek bermakna (sama dengan version_trend.py)
    df = clean[~clean[C.COL_TEXT_EMPTY]].merge(pred, on=COL_ID, how="inner", validate="one_to_one")
    df[COL_TGL] = pd.to_datetime(df[C.COL_DATE])
    df = df[[COL_ID, COL_TGL, C.COL_VERSION, C.COL_SCORE, C.COL_LABEL, COL_PRED,
             C.COL_TEXT, "translation", C.COL_CLEAN]].reset_index(drop=True)

    # Satuan versi: dari reports/trend_by_version.csv (kolom anggota_versi) bila ada; bila tidak,
    # aturan yang sama dengan version_trend.version_units (versi < AMBANG_MINIMAL digabung per mayor)
    if C.TREND_BY_VERSION_CSV.exists():
        tv = pd.read_csv(C.TREND_BY_VERSION_CSV, dtype={"anggota_versi": str})
        peta = {v.strip(): r.unit_versi for r in tv.itertuples() for v in r.anggota_versi.split(";")}
        urutan = list(tv["unit_versi"])
    else:
        n = df[C.COL_VERSION].value_counts()
        peta = {v: (v if k >= C.AMBANG_MINIMAL else f"{kunci_versi(v)[0]}.x gabungan (<{C.AMBANG_MINIMAL})")
                for v, k in n.items()}
        anggota = {}
        for v, u in peta.items():
            anggota.setdefault(u, []).append(v)
        urutan = sorted(anggota, key=lambda u: min(kunci_versi(v) for v in anggota[u]))
    df[COL_UNIT] = df[C.COL_VERSION].map(peta).fillna(TANPA_VERSI)
    info["versi_tak_terpetakan"] = sorted(set(df.loc[df[C.COL_VERSION].notna() & (df[COL_UNIT] == TANPA_VERSI),
                                                     C.COL_VERSION]))
    info["urutan_unit"] = urutan
    return df, info


@st.cache_resource(show_spinner="Menyiapkan indeks kata ...")
def indeks_kata(_df, kunci):
    """Matriks dokumen-kata biner atas clean_text (untuk tab Kata Kunci, F-06)."""
    vec = CountVectorizer(binary=True, min_df=5, token_pattern=r"(?u)\b[a-z]{2,}\b")
    X = vec.fit_transform(_df[C.COL_CLEAN]).tocsr()
    return X, np.array(vec.get_feature_names_out())


# ---------------------------------------------------------------------------
# Ringkasan proporsi (cara sama dengan version_trend.class_columns)
# ---------------------------------------------------------------------------
def wilson(k, n):
    k, n = np.asarray(k, float), np.asarray(n, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        den = 1 + Z_CI ** 2 / n
        mid = (p + Z_CI ** 2 / (2 * n)) / den
        half = Z_CI * np.sqrt(p * (1 - p) / n + Z_CI ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def ringkas(d, kunci):
    """Tabel per kelompok berskema sama dengan reports/trend_by_*.csv (n, prop, CI per seri)."""
    out = pd.DataFrame({"n_ulasan": kunci.value_counts()})
    for seri, col in SERI.items():
        ct = pd.crosstab(kunci, d[col]).reindex(columns=C.LABEL_ORDER, fill_value=0).reindex(out.index).fillna(0)
        for c in C.LABEL_ORDER:
            lo, hi = wilson(ct[c], out["n_ulasan"])
            out[f"{seri}_n_{c}"] = ct[c].astype(int)
            out[f"{seri}_prop_{c}"] = ct[c] / out["n_ulasan"]
            out[f"{seri}_ci_bawah_{c}"] = lo
            out[f"{seri}_ci_atas_{c}"] = hi
    return out.sort_index()


def kunci_periode(tgl, jenis):
    if jenis == "Tahunan":
        return tgl.dt.year.astype(str)
    if jenis == "Kuartalan":
        return tgl.dt.year.astype(str) + "Q" + tgl.dt.quarter.astype(str)
    if jenis == "Bulanan":
        return tgl.dt.strftime("%Y-%m")
    return tgl.dt.to_period("W-SUN").dt.start_time.dt.strftime("%Y-%m-%d")  # minggu Senin-Minggu


def periode_ke_tanggal(s, jenis):
    s = s.astype(str)
    if jenis == "Tahunan":
        return pd.to_datetime(s + "-01-01")
    if jenis == "Kuartalan":
        return pd.PeriodIndex(s, freq="Q").start_time
    if jenis == "Bulanan":
        return pd.to_datetime(s + "-01")
    return pd.to_datetime(s)


def ke_panjang(t, seri, x_col):
    """Ubah tabel lebar (prop, CI per kelas) menjadi bentuk panjang untuk Altair."""
    rows = []
    for c in C.LABEL_ORDER:
        rows.append(pd.DataFrame({
            x_col: t[x_col].values, "Kelas": KELAS_ID[c], "n_ulasan": t["n_ulasan"].values,
            "Proporsi": t[f"{seri}_prop_{c}"].values,
            "CI bawah": t[f"{seri}_ci_bawah_{c}"].values, "CI atas": t[f"{seri}_ci_atas_{c}"].values}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
# Mulai
# ---------------------------------------------------------------------------
cek_data_wajib()
DF, INFO = muat_data(mtime(C.CLEAN_CSV), mtime(C.TEXT_PRED_CSV), mtime(C.TREND_BY_VERSION_CSV))
TV, TY, VT, VC = laporan("versi"), laporan("tahun"), laporan("uji_versi"), laporan("syarat_sah")
MC, PCM, KP, RV, EDA = laporan("model"), laporan("per_kelas"), laporan("kappa"), laporan("vader"), laporan("eda")
UNIT_URUT = INFO["urutan_unit"]
TGL_MIN, TGL_MAX = DF[COL_TGL].min().date(), DF[COL_TGL].max().date()
OPSI_VERSI = UNIT_URUT + ([TANPA_VERSI] if (DF[COL_UNIT] == TANPA_VERSI).any() else [])

# Status filter yang sudah diterapkan (terpisah dari isian form sampai tombol Terapkan ditekan)
BAWAAN = {"tgl": (TGL_MIN, TGL_MAX), "versi": [], "sentimen": []}
if "terapan" not in st.session_state:
    st.session_state["terapan"] = dict(BAWAAN)
    st.session_state["w_tgl"] = BAWAAN["tgl"]
    st.session_state["w_versi"] = []
    st.session_state["w_sentimen"] = []


def terapkan():
    tgl = st.session_state["w_tgl"]
    if not isinstance(tgl, (tuple, list)) or len(tgl) != 2:
        tgl = (tgl[0], tgl[0]) if isinstance(tgl, (tuple, list)) and tgl else BAWAAN["tgl"]
    st.session_state["terapan"] = {"tgl": tuple(tgl), "versi": list(st.session_state["w_versi"]),
                                   "sentimen": list(st.session_state["w_sentimen"])}


def reset():
    st.session_state["w_tgl"] = BAWAAN["tgl"]
    st.session_state["w_versi"] = []
    st.session_state["w_sentimen"] = []
    st.session_state["terapan"] = dict(BAWAAN)


# ---------------------------------------------------------------------------
# Header: judul, sakelar label (F-03, F-09), ekspor (F-07)
# ---------------------------------------------------------------------------
h1, h2, h3 = st.columns([3, 3, 1.4], vertical_alignment="center")
with h1:
    st.markdown("### :material/monitoring: SentimJKN")
    st.caption("Analisis sentimen ulasan mobileJKN (dataset IGAR)")
with h2:
    MODE = st.segmented_control("Sumber label sentimen", options=list(SERI), format_func=NAMA_SERI.get,
                                default="rating", required=True, key="mode", label_visibility="collapsed")
    MODE = MODE or "rating"
    LAB = SERI[MODE]
EKSPOR_HEADER = h3.container()

st.caption("EVALUASI LAYANAN DIGITAL  ·  MOBILEJKN DATASET IGAR")
t1, t2 = st.columns([4, 1.6], vertical_alignment="bottom")
t1.markdown("## Dasbor Analisis Sentimen")
t1.write("Persepsi pengguna mobileJKN berdasarkan ulasan pada dataset IGAR.")
n_unit_berversi = len(UNIT_URUT)
t2.markdown(f"<div style='text-align:right'><small>Validasi Korpus</small><br>"
            f"<b>{INFO['n_versi_asli']} versi asli ({n_unit_berversi} satuan) · {angka(len(DF))} ulasan bertek</b>"
            f"</div>", unsafe_allow_html=True)

# Peringatan keterbatasan (angka dibaca dari reports/, bukan diketik)
butir = []
if TV is not None:
    tv_tunggal = TV[~TV["digabung"]]
    r = tv_tunggal["teks_prop_Negative"].corr(tv_tunggal["rating_prop_Negative"])
    butir.append(f"**Tren teks nyaris sama dengan tren rating:** korelasi proporsi Negatif per versi "
                 f"teks vs rating = {desimal(r, 3)} ({len(tv_tunggal)} versi tunggal, `trend_by_version.csv`).")
if VC is not None:
    a = VC[VC["bagian"] == "acak"].set_index("pembanding")
    s = a.loc["selisih_kappa_model_minus_rating"]
    butir.append(f"**Keunggulan teks atas rating tidak terbukti:** pada 200 ulasan anotasi acak, kappa model vs "
                 f"anotasi {desimal(a.loc['model_vs_anotasi', 'cohen_kappa'])} dan rating vs anotasi "
                 f"{desimal(a.loc['rating_vs_anotasi', 'cohen_kappa'])}; selisih {desimal(s['cohen_kappa'])}, "
                 f"CI 95% {desimal(s['selisih_ci_bawah_bootstrap'], 3)} s.d. {desimal(s['selisih_ci_atas_bootstrap'], 3)} "
                 f"(`validity_check.csv`).")
if PCM is not None:
    rn = PCM[(PCM["model"] == C.MAIN_MODEL) & (PCM["evaluasi"] == "uji") & (PCM["kelas"] == "Neutral")]["recall"]
    if len(rn):
        butir.append(f"**Kelas Netral lemah:** recall Netral model pada data uji hanya {desimal(rn.iloc[0], 2)}, "
                     f"jadi proporsi Netral seri teks tidak boleh dibaca kuat (`per_class_metrics.csv`).")
butir.append(f"**appVersion kosong {desimal(INFO['pct_versi_kosong'], 2)}%** dari data bersih; baris ini tidak "
             f"masuk analisis versi, tetapi masuk analisis waktu. Ulasan juga sering menyasar versi lama.")
butir.append("**Asosiasi, bukan sebab:** perbedaan antar-versi atau antar-waktu tidak membuktikan rilis "
             "menyebabkan perubahan sentimen.")
butir.append("**Label teks adalah prediksi model** (TF-IDF + Logistic Regression, prediksi lintas lipat, "
             "dilatih dari label rating), bukan label manual.")
with st.expander(":material/warning: Keterbatasan yang wajib dibaca sebelum menafsirkan dasbor", expanded=True):
    st.markdown("\n".join(f"- {b}" for b in butir))

# ---------------------------------------------------------------------------
# Filter (F-04): rentang waktu, versi, kategori sentimen; Reset dan Terapkan
# ---------------------------------------------------------------------------
with st.container(border=True):
    with st.form("form_filter", border=False):
        f1, f2, f3 = st.columns([1.2, 2, 1.4])
        f1.date_input("Rentang Waktu", key="w_tgl", min_value=TGL_MIN, max_value=TGL_MAX, format="DD/MM/YYYY")
        f2.multiselect("Versi Aplikasi (satuan versi)", OPSI_VERSI, key="w_versi",
                       placeholder=f"Semua versi ({len(OPSI_VERSI)} pilihan)")
        f3.multiselect("Kategori Sentimen", C.LABEL_ORDER, key="w_sentimen", format_func=KELAS_ID.get,
                       placeholder="Semua (Positif, Netral, Negatif)")
        b1, b2, b3 = st.columns([5, 1, 1.4], vertical_alignment="center")
        b2.form_submit_button("Reset", icon=":material/refresh:", on_click=reset)
        b3.form_submit_button("Terapkan Filter", icon=":material/check:", type="primary", on_click=terapkan)
    F = st.session_state["terapan"]
    tgl0, tgl1 = F["tgl"]
    m = (DF[COL_TGL].dt.date >= tgl0) & (DF[COL_TGL].dt.date <= tgl1)
    if F["versi"]:
        m &= DF[COL_UNIT].isin(F["versi"])
    DFW = DF[m]                                                   # dasar proporsi (waktu + versi)
    DFS = DFW[DFW[LAB].isin(F["sentimen"])] if F["sentimen"] else DFW  # + kategori sentimen
    BAWAAN_AKTIF = (tuple(F["tgl"]) == BAWAAN["tgl"]) and not F["versi"]
    b1.caption(f"Cakupan: {angka(len(DFW))} ulasan bertek · {tgl0:%d/%m/%Y} s.d. {tgl1:%d/%m/%Y} · "
               f"{'semua versi' if not F['versi'] else str(len(F['versi'])) + ' satuan versi'}"
               + (f" · sentimen: {', '.join(KELAS_ID[s] for s in F['sentimen'])} (hanya untuk Detail Ulasan, "
                  f"Kata Kunci, dan ekspor ulasan)" if F["sentimen"] else ""))

if DFW.empty:
    st.warning("Tidak ada ulasan pada kombinasi filter ini. Ubah filter atau tekan Reset.")
    st.stop()

# ---------------------------------------------------------------------------
# Kartu ringkasan (NF-01) dengan perubahan terhadap periode sebelumnya
# ---------------------------------------------------------------------------
def proporsi(d, kelas):
    return (d[LAB] == kelas).mean() if len(d) else np.nan


durasi = pd.Timestamp(tgl1) - pd.Timestamp(tgl0) + pd.Timedelta(days=1)
awal_prev = pd.Timestamp(tgl0) - durasi
m_prev = (DF[COL_TGL] >= awal_prev) & (DF[COL_TGL] < pd.Timestamp(tgl0))
if F["versi"]:
    m_prev &= DF[COL_UNIT].isin(F["versi"])
DFP = DF[m_prev]
ket_prev = (f"vs periode sebelumnya ({awal_prev:%d/%m/%Y} s.d. {pd.Timestamp(tgl0) - pd.Timedelta(days=1):%d/%m/%Y}, "
            f"{angka(len(DFP))} ulasan)" if len(DFP) else "tidak ada data periode sebelumnya untuk dibandingkan")

k1, k2, k3 = st.columns(3)
k1.metric("Total Ulasan", angka(len(DFW)), border=True,
          delta=(f"{(len(DFW) - len(DFP)) / len(DFP) * 100:+.1f}% jumlah".replace(".", ",") if len(DFP) else None),
          delta_color="off", delta_description=ket_prev if len(DFP) else None,
          help=f"Baris bertek bermakna. Data bersih {angka(INFO['n_bersih'])} baris; {angka(INFO['n_tanpa_teks'])} "
               f"baris tanpa teks bermakna tidak punya prediksi teks sehingga tidak dihitung di dasbor.")
for kol, kelas, dc, ikon in ((k2, "Positive", "normal", ":material/thumb_up:"),
                             (k3, "Negative", "inverse", ":material/thumb_down:")):
    p_now, p_prev = proporsi(DFW, kelas), proporsi(DFP, kelas)
    judul = f"Sentimen {KELAS_ID[kelas]} " + ("(score " + ("4-5)" if kelas == "Positive" else "1-2)")
                                              if MODE == "rating" else "(prediksi teks)")
    kol.metric(judul, f"{angka((DFW[LAB] == kelas).sum())}  ({pct(p_now)})", border=True, icon=ikon,
               delta=(f"{(p_now - p_prev) * 100:+.1f} poin persen".replace(".", ",") if len(DFP) else None),
               delta_color=dc, delta_description=ket_prev if len(DFP) else None)
if not len(DFP):
    st.caption(f"Indikator perubahan: {ket_prev}.")

# ---------------------------------------------------------------------------
# Tren waktu (F-05) dan donut distribusi
# ---------------------------------------------------------------------------
def fase_mayor():
    """Tanggal ulasan pertama yang mencantumkan tiap versi mayor (penanda Fase, bukan tanggal rilis)."""
    if TV is not None:
        t = TV.assign(mayor=TV["unit_versi"].str.split(".").str[0], tgl=pd.to_datetime(TV["tanggal_awal"]))
    else:
        d = DF[DF[COL_UNIT] != TANPA_VERSI]
        t = pd.DataFrame({"mayor": d[COL_UNIT].str.split(".").str[0], "tgl": d[COL_TGL]})
    return t.groupby("mayor")["tgl"].min().reset_index().assign(label=lambda x: "Fase v" + x["mayor"] + ".x")


def tabel_periode(jenis):
    """Tabel tren per periode; dari reports/trend_by_year.csv bila filter bawaan, selain itu dihitung."""
    if BAWAAN_AKTIF and TY is not None and jenis in ("Tahunan", "Kuartalan"):
        t = TY[TY["jenis_periode"] == ("tahun" if jenis == "Tahunan" else "kuartal")].copy()
        sumber = f"`reports/{C.TREND_BY_YEAR_CSV.name}`"
    else:
        t = ringkas(DFW, kunci_periode(DFW[COL_TGL], jenis)).rename_axis("periode").reset_index()
        sumber = "dihitung dari data sesuai filter (cara sama dengan `version_trend.py`)"
    t["periode"] = t["periode"].astype(str)
    t["Tanggal"] = periode_ke_tanggal(t["periode"], jenis)
    return t, sumber


g1, g2 = st.columns([2, 1])
with g1, st.container(border=True):
    a1, a2 = st.columns([2, 1.3], vertical_alignment="center")
    a1.markdown("**Tren Sentimen dari Waktu ke Waktu**")
    jenis = a2.segmented_control("Periode", ["Tahunan", "Kuartalan", "Bulanan", "Mingguan"], default="Tahunan",
                                 required=True, key="jenis_periode", label_visibility="collapsed") or "Tahunan"
    TP, sumber_tp = tabel_periode(jenis)
    a1.caption(f"Proporsi tiap kelas per periode, {NAMA_SERI[MODE]}; pita = interval Wilson 95%.")
    pj = ke_panjang(TP, MODE, "Tanggal").assign(Periode=lambda x: x["Tanggal"].dt.strftime(
        {"Tahunan": "%Y", "Kuartalan": "%Y-%m", "Bulanan": "%Y-%m", "Mingguan": "%Y-%m-%d"}[jenis]))
    x = alt.X("Tanggal:T", title=None)
    y = alt.Y("Proporsi:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1]), title=None)
    warna = alt.Color("Kelas:N", scale=SKALA_WARNA, legend=alt.Legend(orient="bottom", title=None, labelLimit=0))
    tip = ["Periode:N", "Kelas:N", alt.Tooltip("Proporsi:Q", format=".1%"), alt.Tooltip("n_ulasan:Q", format=",")]
    pita = alt.Chart(pj).mark_area(opacity=0.15).encode(x=x, y="CI bawah:Q", y2="CI atas:Q", color=warna)
    garis = alt.Chart(pj).mark_line(point=jenis in ("Tahunan", "Kuartalan")).encode(x=x, y=y, color=warna,
                                                                                    tooltip=tip)
    fz = fase_mayor()
    fz = fz[(fz["tgl"] >= pj["Tanggal"].min()) & (fz["tgl"] <= pj["Tanggal"].max() + pd.Timedelta(days=366))]
    aturan = alt.Chart(fz).mark_rule(strokeDash=[4, 4], color="#94a3b8").encode(x="tgl:T")
    teks_fase = alt.Chart(fz).mark_text(align="left", dx=3, dy=-4, color="#475569", fontSize=11).encode(
        x="tgl:T", y=alt.value(8), text="label:N")
    st.altair_chart((pita + garis + aturan + teks_fase).properties(height=330), width="stretch")
    st.caption(f"Sumber: {sumber_tp}. Penanda Fase = tanggal ulasan pertama yang mencantumkan versi mayor itu "
               f"(bukan tanggal rilis resmi). Periode dengan n < {C.VERSI_N_KECIL} ulasan bertanda n kecil: "
               f"{', '.join(TP.loc[TP['n_ulasan'] < C.VERSI_N_KECIL, 'periode']) or 'tidak ada'}."
               + (" Netral pada seri teks tidak boleh dibaca kuat (recall Netral rendah)." if MODE == "teks" else ""))
    with st.expander("Proporsi Negatif: prediksi teks vs rating (RQ3)"):
        neg = pd.concat([pd.DataFrame({"Tanggal": TP["Tanggal"], "Seri": NAMA_SERI[s],
                                       "Proporsi Negatif": TP[f"{s}_prop_Negative"],
                                       "CI bawah": TP[f"{s}_ci_bawah_Negative"],
                                       "CI atas": TP[f"{s}_ci_atas_Negative"]}) for s in SERI])
        cs = alt.Color("Seri:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=0),
                       scale=alt.Scale(range=["#1d4ed8", "#f59e0b"]))
        st.altair_chart((alt.Chart(neg).mark_area(opacity=0.15).encode(x="Tanggal:T", y="CI bawah:Q", y2="CI atas:Q",
                                                                        color=cs)
                         + alt.Chart(neg).mark_line(point=True).encode(
                             x=alt.X("Tanggal:T", title=None),
                             y=alt.Y("Proporsi Negatif:Q", axis=alt.Axis(format="%")), color=cs,
                             tooltip=["Seri:N", "Tanggal:T", alt.Tooltip("Proporsi Negatif:Q", format=".1%")]))
                        .properties(height=240), width="stretch", height=320)
        st.caption(f"Sumber: {sumber_tp}. Selisih mutlak rata-rata proporsi Negatif teks vs rating pada periode "
                   f"ini: {desimal((TP['teks_prop_Negative'] - TP['rating_prop_Negative']).abs().mean(), 3)}.")

with g2, st.container(border=True):
    st.markdown(f"**Distribusi Sentimen: {'Label Rating' if MODE == 'rating' else 'Prediksi Teks'}**")
    st.caption("Sentimen dari score pengguna (1-2 Negatif, 3 Netral, 4-5 Positif)" if MODE == "rating"
               else "Sentimen dari prediksi model teks lintas lipat")
    dist = DFW[LAB].value_counts().reindex(URUT_TAMPIL, fill_value=0).rename("n").reset_index()
    dist["Kelas"] = dist[LAB].map(KELAS_ID)
    dist["Persen"] = dist["n"] / dist["n"].sum()
    donut = alt.Chart(dist).mark_arc(innerRadius=70, outerRadius=110).encode(
        theta="n:Q", color=alt.Color("Kelas:N", scale=SKALA_WARNA, legend=None),
        order=alt.Order("urutan:Q"),
        tooltip=["Kelas:N", alt.Tooltip("n:Q", format=","), alt.Tooltip("Persen:Q", format=".1%")]
    ).transform_calculate(urutan="datum.Kelas == 'Positif' ? 0 : (datum.Kelas == 'Netral' ? 1 : 2)")
    pusat = alt.Chart(pd.DataFrame({"t": [angka(len(DFW))]})).mark_text(fontSize=20, fontWeight="bold").encode(
        text="t:N")
    st.altair_chart((donut + pusat).properties(height=240), width="stretch")
    for r in dist.itertuples():
        kecil = " (baca hati-hati)" if (MODE == "teks" and r.Kelas == "Netral") else ""
        st.markdown(f"<span style='color:{WARNA[r.Kelas]}'>●</span> **{r.Kelas}**{kecil} "
                    f"<span style='float:right'>{angka(r.n)} · {pct(r.Persen)}</span>", unsafe_allow_html=True)
    if MODE == "rating":
        st.info("Label rating adalah pemetaan deterministik dari score (1-2 Negatif, 3 Netral, 4-5 Positif). "
                "Label ini dipakai sebagai acuan latih, tetapi bukan kebenaran mutlak: lihat tab Validasi Label.",
                icon=":material/info:")
    else:
        st.info("Prediksi model TF-IDF + Logistic Regression (class_weight=balanced), tiap ulasan diprediksi "
                "oleh model yang tidak melihat ulasan itu saat dilatih (prediksi lintas lipat).",
                icon=":material/info:")

# ---------------------------------------------------------------------------
# Tabel per versi (F-04): dari reports/ bila filter bawaan, selain itu dihitung
# ---------------------------------------------------------------------------
def tabel_versi():
    if BAWAAN_AKTIF and TV is not None:
        return TV.copy(), f"`reports/{C.TREND_BY_VERSION_CSV.name}`"
    d = DFW[DFW[COL_UNIT] != TANPA_VERSI]
    t = ringkas(d, d[COL_UNIT]).rename_axis("unit_versi").reset_index()
    t["urutan"] = t["unit_versi"].map({u: i for i, u in enumerate(UNIT_URUT, start=1)})
    anggota = (DF[DF[COL_UNIT] != TANPA_VERSI].groupby(COL_UNIT)[C.COL_VERSION]
               .agg(lambda s: "; ".join(sorted(s.unique(), key=kunci_versi))))
    t["anggota_versi"] = t["unit_versi"].map(anggota)
    t["digabung"] = t["unit_versi"].str.contains("gabungan")
    t["di_bawah_ambang"] = t["n_ulasan"] < C.AMBANG_MINIMAL
    t["n_kecil"] = t["n_ulasan"] < C.VERSI_N_KECIL
    tg = d.groupby(COL_UNIT)[COL_TGL].agg(["min", "median", "max"])
    for a, b in (("tanggal_awal", "min"), ("tanggal_median", "median"), ("tanggal_akhir", "max")):
        t[a] = t["unit_versi"].map(tg[b]).dt.strftime("%Y-%m-%d")
    return t.sort_values("urutan").reset_index(drop=True), "dihitung dari data sesuai filter"


TVF, sumber_tv = tabel_versi()
TPF_TAHUN, _ = tabel_periode("Tahunan")
KOLOM_EKSPOR_VERSI = ["urutan", "unit_versi", "anggota_versi", "digabung", "n_ulasan", "di_bawah_ambang", "n_kecil",
                      "tanggal_awal", "tanggal_median", "tanggal_akhir"] + \
                     [f"{s}_{j}_{c}" for s in ("teks", "rating") for c in C.LABEL_ORDER
                      for j in ("n", "prop", "ci_bawah", "ci_atas")]
KOLOM_EKSPOR_PERIODE = ["periode", "n_ulasan"] + [f"{s}_{j}_{c}" for s in ("teks", "rating")
                                                  for c in C.LABEL_ORDER for j in ("n", "prop", "ci_bawah", "ci_atas")]
KOLOM_ULASAN = {COL_TGL: "tanggal", C.COL_VERSION: "appVersion", COL_UNIT: "satuan_versi", C.COL_SCORE: "score",
                C.COL_LABEL: "label_rating", COL_PRED: "prediksi_teks", C.COL_TEXT: "content"}


def csv_bytes(t):
    return t.to_csv(index=False).encode("utf-8")


def tombol_ekspor(akhiran):
    """Tombol unduh ringkasan per versi, per tahun, dan ulasan terfilter (F-07). Tanpa identitas pengguna."""
    catatan = "filter_bawaan" if BAWAAN_AKTIF else "terfilter"
    st.download_button("Ringkasan per versi (CSV)", csv_bytes(TVF[[c for c in KOLOM_EKSPOR_VERSI if c in TVF]]),
                       f"sentimjkn_ringkasan_versi_{catatan}.csv", "text/csv", icon=":material/download:",
                       key=f"dl_versi_{akhiran}", width="stretch")
    st.download_button("Ringkasan per tahun (CSV)",
                       csv_bytes(TPF_TAHUN[[c for c in KOLOM_EKSPOR_PERIODE if c in TPF_TAHUN]]),
                       f"sentimjkn_ringkasan_tahun_{catatan}.csv", "text/csv", icon=":material/download:",
                       key=f"dl_tahun_{akhiran}", width="stretch")
    ul = DFS[list(KOLOM_ULASAN)].rename(columns=KOLOM_ULASAN).sort_values("tanggal")
    st.download_button(f"Ulasan terfilter, {angka(len(ul))} baris (CSV)", csv_bytes(ul),
                       f"sentimjkn_ulasan_{catatan}.csv", "text/csv", icon=":material/download:",
                       key=f"dl_ulasan_{akhiran}", width="stretch")
    st.caption("Kolom ringkasan sama dengan `reports/trend_by_*.csv` (kedua seri). Ulasan diekspor tanpa nama "
               "atau id pengguna.")


with EKSPOR_HEADER, st.popover("Ekspor Hasil", icon=":material/download:", type="primary", width="stretch"):
    tombol_ekspor("header")

# ---------------------------------------------------------------------------
# Tab
# ---------------------------------------------------------------------------
st.write("")
tab_versi, tab_kata, tab_detail, tab_validasi, tab_model, tab_korpus = st.tabs([
    ":material/verified: Analisis Versi", ":material/key: Kata Kunci / Topik", ":material/rate_review: Detail Ulasan",
    ":material/fact_check: Validasi Label", ":material/model_training: Model Klasifikasi",
    ":material/dataset: Korpus dan Metode"])

# --- Analisis Versi (F-04, F-05, uji antar-versi) -------------------------------------------
with tab_versi:
    v1, v2 = st.columns([4, 1.3], vertical_alignment="center")
    v1.markdown(f"**Analisis Sentimen per Versi / Version Group** · {NAMA_SERI[MODE]}")
    with v2.popover("Ekspor Hasil", icon=":material/download:", width="stretch"):
        tombol_ekspor("versi")
    gab = TVF[TVF["digabung"]]
    st.warning(f"Versi dengan < {C.AMBANG_MINIMAL} ulasan bertek dikelompokkan ke versi mayornya: "
               + ("; ".join(f"{r.unit_versi} = {r.anggota_versi} (n={r.n_ulasan})" for r in gab.itertuples())
                  or "tidak ada pada filter ini")
               + f". Satuan dengan n < {C.VERSI_N_KECIL} bertanda n kecil. Baris tanpa appVersion "
                 f"({angka((DFW[COL_UNIT] == TANPA_VERSI).sum())} pada filter ini) tidak masuk tabel ini.",
               icon=":material/warning:")
    if TVF.empty:
        st.info("Tidak ada baris berversi pada filter ini.")
    else:
        tampil = pd.DataFrame({
            "Versi / Grup": TVF["unit_versi"],
            "Tanda": np.where(TVF["digabung"], "grup gabungan", np.where(TVF["n_kecil"], "n kecil", "")),
            "Total ulasan": TVF["n_ulasan"],
            "Positif": TVF[f"{MODE}_prop_Positive"], "Netral": TVF[f"{MODE}_prop_Neutral"],
            "Negatif": TVF[f"{MODE}_prop_Negative"],
            "CI 95% Negatif": [f"{pct(a)} - {pct(b)}" for a, b in
                               zip(TVF[f"{MODE}_ci_bawah_Negative"], TVF[f"{MODE}_ci_atas_Negative"])],
            "Tanggal median": TVF["tanggal_median"]})
        tv1, tv2 = st.columns([2.3, 1])
        with tv1:
            sel = st.dataframe(
                tampil, hide_index=True, height=420, on_select="rerun", selection_mode="single-row", key="tabel_versi",
                column_config={
                    "Total ulasan": st.column_config.NumberColumn(format="localized"),
                    "Positif": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1,
                                                               color="green"),
                    "Netral": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1,
                                                              color="gray"),
                    "Negatif": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1,
                                                               color="red")})
            st.caption(f"Sumber: {sumber_tv}. Urutan versi menurut angka per bagian (1.9 < 1.10), belum tentu "
                       f"sama dengan urutan rilis. Klik satu baris untuk membuka Panel Detail.")
        with tv2, st.container(border=True):
            pilih = sel.selection.rows if sel is not None else []
            if not pilih:
                st.markdown("**Panel Detail Versi**")
                st.caption("Klik salah satu baris tabel untuk melihat rincian versi, uji terhadap versi sebelumnya, "
                           "dan contoh ulasan.")
            else:
                rv = TVF.iloc[pilih[0]]
                st.markdown(f"**Panel Detail: versi {rv['unit_versi']}**")
                st.markdown(f"- Anggota versi: {rv['anggota_versi']}\n- Ulasan: {angka(rv['n_ulasan'])}\n"
                            f"- Tanggal ulasan: {rv['tanggal_awal']} s.d. {rv['tanggal_akhir']} "
                            f"(median {rv['tanggal_median']})")
                st.markdown("Proporsi Negatif (CI 95%):\n" + "\n".join(
                    f"- {NAMA_SERI[s]}: {pct(rv[f'{s}_prop_Negative'])} ({pct(rv[f'{s}_ci_bawah_Negative'])} - "
                    f"{pct(rv[f'{s}_ci_atas_Negative'])})" for s in SERI))
                if VT is not None and BAWAAN_AKTIF:
                    u = VT[(VT["seri"] == MODE) & (VT["versi_sesudah"].astype(str) == str(rv["unit_versi"]))]
                    if len(u):
                        u = u.iloc[0]
                        st.markdown(f"Uji vs versi sebelumnya ({u['versi_sebelum']}): selisih Negatif "
                                    f"{u['selisih_prop_neg'] * 100:+.1f} poin persen, p Holm "
                                    f"{desimal(u['p_holm'], 4)}, Cohen's h {desimal(u['cohen_h'], 3)}, "
                                    f"{'signifikan' if u['signifikan_holm'] else 'tidak signifikan'} (α {u['alpha']}).")
                    else:
                        st.caption("Tidak ada uji terhadap versi sebelumnya untuk satuan ini.")
                contoh = DFW[DFW[COL_UNIT] == rv["unit_versi"]]
                contoh = contoh.sample(min(3, len(contoh)), random_state=C.SEED)
                st.markdown("Contoh ulasan (acak, seed tetap):")
                for r in contoh.itertuples():
                    st.markdown(f"> {r.content[:280]}{'...' if len(r.content) > 280 else ''}  \n"
                                f"<small>{r.tanggal:%d/%m/%Y} · score {r.score} · rating "
                                f"{KELAS_ID[r.label]} · teks {KELAS_ID[r.pred_teks]}</small>", unsafe_allow_html=True)

        # Grafik batang bertumpuk distribusi per versi
        pv = ke_panjang(TVF.rename(columns={"unit_versi": "Versi"}), MODE, "Versi")
        st.altair_chart(alt.Chart(pv).mark_bar().encode(
            x=alt.X("Versi:N", sort=list(TVF["unit_versi"]), title=None, axis=alt.Axis(labelAngle=-60, labelLimit=90)),
            y=alt.Y("Proporsi:Q", stack="normalize", axis=alt.Axis(format="%"), title=None),
            color=alt.Color("Kelas:N", scale=SKALA_WARNA, legend=alt.Legend(orient="bottom", title=None, labelLimit=0)),
            order=alt.Order("urut:Q"),
            tooltip=["Versi:N", "Kelas:N", alt.Tooltip("Proporsi:Q", format=".1%"),
                     alt.Tooltip("n_ulasan:Q", format=",")]
        ).transform_calculate(urut="datum.Kelas == 'Positif' ? 0 : (datum.Kelas == 'Netral' ? 1 : 2)")
            .properties(height=260, title="Distribusi sentimen per versi"), width="stretch", height=400)

        # Negatif teks vs rating per versi (RQ3)
        st.markdown("**Proporsi Negatif per versi: prediksi teks vs rating (RQ3)**")
        nv = pd.concat([pd.DataFrame({"Versi": TVF["unit_versi"], "Seri": NAMA_SERI[s],
                                      "Proporsi Negatif": TVF[f"{s}_prop_Negative"],
                                      "CI bawah": TVF[f"{s}_ci_bawah_Negative"], "CI atas": TVF[f"{s}_ci_atas_Negative"],
                                      "n": TVF["n_ulasan"]}) for s in SERI])
        xs = alt.X("Versi:N", sort=list(TVF["unit_versi"]), title=None, axis=alt.Axis(labelAngle=-60, labelLimit=90))
        cs = alt.Color("Seri:N", legend=alt.Legend(orient="bottom", title=None, labelLimit=0),
                       scale=alt.Scale(range=["#1d4ed8", "#f59e0b"]))
        st.altair_chart((alt.Chart(nv).mark_errorbar(opacity=0.5).encode(
            x=xs, y=alt.Y("CI bawah:Q", title=None, axis=alt.Axis(format="%")), y2="CI atas:Q", color=cs,
            xOffset="Seri:N")
            + alt.Chart(nv).mark_point(filled=True).encode(
                x=xs, y="Proporsi Negatif:Q", color=cs, xOffset="Seri:N",
                tooltip=["Versi:N", "Seri:N", alt.Tooltip("Proporsi Negatif:Q", format=".1%"),
                         alt.Tooltip("n:Q", format=",")])).properties(height=260), width="stretch", height=380)
        tunggal = TVF[~TVF["digabung"]]
        if len(tunggal) > 2:
            beda = (tunggal["teks_prop_Negative"] - tunggal["rating_prop_Negative"])
            top = tunggal.assign(b=beda.abs()).nlargest(3, "b")
            st.caption(f"Sumber: {sumber_tv}. Korelasi teks vs rating (versi tunggal, n={len(tunggal)}): "
                       f"{desimal(tunggal['teks_prop_Negative'].corr(tunggal['rating_prop_Negative']), 3)}; "
                       f"selisih mutlak rata-rata {desimal(beda.abs().mean(), 3)}; selisih terbesar: "
                       + ", ".join(f"{r.unit_versi} ({desimal(r.b, 3)})" for r in top.itertuples()) + ".")

        # Uji antar-versi berurutan
        st.markdown("**Uji perbedaan proporsi Negatif antar-versi berurutan**")
        if VT is None:
            info_hilang("uji_versi")
        elif not BAWAAN_AKTIF:
            st.info("Hasil uji berasal dari `reports/version_tests.csv` untuk seluruh data, sehingga hanya "
                    "ditampilkan saat filter waktu dan versi dalam keadaan bawaan (tekan Reset).")
        else:
            pas = VT[VT["uji"] == "dua_proporsi_berurutan"]
            omni = VT[VT["uji"] == "chi2_omnibus_semua_versi"].set_index("seri")
            sig = pas.groupby("seri")["signifikan_holm"].sum()
            gabung = pas.pivot_table(index=["versi_sebelum", "versi_sesudah"], columns="seri",
                                     values="signifikan_holm", aggfunc="first").dropna()
            st.caption(
                "Uji z dua proporsi (pooled), koreksi Holm per seri, ukuran efek Cohen's h. Signifikan setelah Holm: "
                + "; ".join(f"{NAMA_SERI[s]} {int(sig.get(s, 0))} dari {int((pas['seri'] == s).sum())} pasangan"
                            for s in SERI)
                + f"; keputusan berbeda antara kedua seri pada {int((gabung['teks'] != gabung['rating']).sum())} "
                  f"dari {len(gabung)} pasangan. Chi-square omnibus seri {MODE}: "
                + (f"χ² = {desimal(omni.loc[MODE, 'chi2_omnibus'], 1)}, df = {int(omni.loc[MODE, 'df_omnibus'])}, "
                   f"Cramér's V = {desimal(omni.loc[MODE, 'cramers_v'], 3)}." if MODE in omni.index else "-")
                + " Sumber: `reports/version_tests.csv`. Asosiasi, bukan sebab.")
            ut = pas[pas["seri"] == MODE][["versi_sebelum", "versi_sesudah", "n_sebelum", "n_sesudah",
                                           "prop_neg_sebelum", "prop_neg_sesudah", "selisih_prop_neg", "cohen_h",
                                           "p_holm", "signifikan_holm", "n_kecil_terlibat"]]
            st.dataframe(ut, hide_index=True, height=300, column_config={
                "prop_neg_sebelum": st.column_config.NumberColumn(format="percent"),
                "prop_neg_sesudah": st.column_config.NumberColumn(format="percent"),
                "selisih_prop_neg": st.column_config.NumberColumn(format="%.3f"),
                "cohen_h": st.column_config.NumberColumn(format="%.3f"),
                "p_holm": st.column_config.NumberColumn(format="%.4f"),
                "n_sesudah": st.column_config.NumberColumn(format="%d")})
        st.caption(f"Status syarat sah seri teks (`reports/`): "
                   f"{TVF['status_syarat_sah'].iloc[0] if 'status_syarat_sah' in TVF else (VC['status_syarat_sah'].iloc[0] if VC is not None else '-')}")

# --- Kata Kunci / Topik (F-06) ---------------------------------------------------------------
with tab_kata:
    st.markdown(f"**Kata kunci per kategori sentimen dan versi** · {NAMA_SERI[MODE]}")
    X, KOSAKATA = indeks_kata(DF, (mtime(C.CLEAN_CSV), mtime(C.TEXT_PRED_CSV)))
    kk1, kk2, kk3 = st.columns([2, 1.5, 1])
    unit_kk = kk1.selectbox("Satuan versi", ["Semua versi pada filter"] + OPSI_VERSI, key="kk_versi")
    kelas_kk = kk2.selectbox("Kategori sentimen", C.LABEL_ORDER, index=0, format_func=KELAS_ID.get, key="kk_kelas")
    top_k = kk3.number_input("Jumlah kata", 5, 40, 15, key="kk_top")
    dasar = DFW if unit_kk == "Semua versi pada filter" else DFW[DFW[COL_UNIT] == unit_kk]
    m_in = (dasar[LAB] == kelas_kk).to_numpy()
    idx_in, idx_out = dasar.index.to_numpy()[m_in], dasar.index.to_numpy()[~m_in]
    if len(idx_in) < 10:
        st.info(f"Hanya {len(idx_in)} ulasan {KELAS_ID[kelas_kk]} pada pilihan ini; terlalu sedikit untuk kata kunci.")
    else:
        df_in = np.asarray(X[idx_in].sum(axis=0)).ravel()
        df_out = np.asarray(X[idx_out].sum(axis=0)).ravel() if len(idx_out) else np.zeros_like(df_in)
        p_in = df_in / len(idx_in)
        p_out = (df_out + 0.5) / (len(idx_out) + 1)
        sering = pd.DataFrame({"Kata": KOSAKATA, "Ulasan memuat": df_in, "Persen ulasan": p_in}) \
            .nlargest(int(top_k), "Ulasan memuat")
        min_df = max(5, int(0.005 * len(idx_in)))
        khas = pd.DataFrame({"Kata": KOSAKATA, "Ulasan memuat": df_in, "Persen ulasan": p_in,
                             "Persen di kelas lain": df_out / max(len(idx_out), 1),
                             "Rasio (log2)": np.log2((df_in + 0.5) / (len(idx_in) + 1) / p_out)})
        khas = khas[khas["Ulasan memuat"] >= min_df].nlargest(int(top_k), "Rasio (log2)")
        c1, c2 = st.columns(2)
        warna_k = WARNA[KELAS_ID[kelas_kk]]
        with c1:
            st.markdown(f"Kata paling sering pada {angka(len(idx_in))} ulasan {KELAS_ID[kelas_kk]}")
            st.altair_chart(alt.Chart(sering).mark_bar(color=warna_k).encode(
                x=alt.X("Persen ulasan:Q", axis=alt.Axis(format="%"), title="% ulasan memuat kata"),
                y=alt.Y("Kata:N", sort="-x", title=None),
                tooltip=["Kata", alt.Tooltip("Ulasan memuat:Q", format=","),
                         alt.Tooltip("Persen ulasan:Q", format=".1%")]).properties(height=22 * len(sering) + 30),
                width="stretch", height=22 * len(sering) + 90)
        with c2:
            st.markdown(f"Kata khas {KELAS_ID[kelas_kk]} dibanding kelas lain (minimal {min_df} ulasan)")
            st.dataframe(khas, hide_index=True, height=22 * len(khas) + 60, column_config={
                "Persen ulasan": st.column_config.NumberColumn(format="percent"),
                "Persen di kelas lain": st.column_config.NumberColumn(format="percent"),
                "Rasio (log2)": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Dihitung dari `clean_text` sesuai filter waktu dan versi (bukan dari reports/). Stopword dan "
                   "normalisasi slang belum aktif (kamus belum tersedia), sehingga kata fungsi seperti 'yang' bisa "
                   "muncul di daftar paling sering; daftar kata khas mengurangi efek ini. Rasio = log2 dari proporsi "
                   "ulasan memuat kata di kelas ini dibagi di kelas lain pada pilihan versi yang sama "
                   "(penghalusan 0,5).")

    st.markdown("**Pelacakan kata kunci per versi**")
    kata_in = st.text_input("Kata kunci (pisahkan dengan koma)", "update, login, gagal", key="kk_lacak")
    kata = [w.strip().lower() for w in kata_in.split(",") if w.strip()]
    pos = {w: i for i, w in enumerate(KOSAKATA)}
    ada = [w for w in kata if w in pos]
    if set(kata) - set(ada):
        st.caption(f"Tidak ada di kosakata (muncul < 5 ulasan atau bukan satu kata huruf): "
                   f"{', '.join(sorted(set(kata) - set(ada)))}")
    dv = DFW[DFW[COL_UNIT] != TANPA_VERSI]
    if ada and len(dv):
        sub = X[dv.index.to_numpy()][:, [pos[w] for w in ada]].toarray().astype(bool)
        rows = []
        for j, w in enumerate(ada):
            memuat = pd.Series(sub[:, j], index=dv.index)
            g = pd.DataFrame({"u": dv[COL_UNIT], "m": memuat, "neg": dv[LAB] == "Negative"}).groupby("u")
            t = pd.DataFrame({"n": g.size(), "n_memuat": g["m"].sum()})
            t["neg_memuat"] = pd.DataFrame({"u": dv[COL_UNIT], "x": memuat & (dv[LAB] == "Negative")}).groupby("u")["x"].sum()
            t["Kata"] = w
            rows.append(t.reset_index())
        lk = pd.concat(rows, ignore_index=True)
        lk["% ulasan memuat"] = lk["n_memuat"] / lk["n"]
        lk["% Negatif di antara yang memuat"] = np.where(lk["n_memuat"] > 0, lk["neg_memuat"] / lk["n_memuat"].clip(lower=1),
                                                         np.nan)
        urut_v = [u for u in UNIT_URUT if u in set(lk["u"])]
        st.altair_chart(alt.Chart(lk).mark_line(point=True).encode(
            x=alt.X("u:N", sort=urut_v, title=None, axis=alt.Axis(labelAngle=-60, labelLimit=90)), y=alt.Y("% ulasan memuat:Q", axis=alt.Axis(format="%")),
            color=alt.Color("Kata:N", legend=alt.Legend(orient="bottom")),
            tooltip=["u:N", "Kata:N", alt.Tooltip("% ulasan memuat:Q", format=".1%"), "n_memuat:Q", "n:Q",
                     alt.Tooltip("% Negatif di antara yang memuat:Q", format=".1%")]).properties(height=260),
            width="stretch", height=380)
        st.caption("Deskriptif saja: persentase ulasan tiap versi yang memuat kata. Uji kuantitatif kata kunci "
                   "terhadap appVersion belum dihasilkan oleh `version_trend.py` [BELUM DIKETAHUI], jadi tidak "
                   "ditampilkan. Asosiasi, bukan sebab.")

# --- Detail Ulasan (penelusuran data, NF-05) ----------------------------------------------------
with tab_detail:
    d1, d2, d3 = st.columns([2, 1, 1])
    cari = d1.text_input("Cari kata dalam ulasan", key="cari", placeholder="mis. antrean, login")
    urut = d2.selectbox("Urutan", ["Acak (seed tetap)", "Terbaru", "Terlama"], key="urut_detail")
    n_tampil = d3.number_input("Jumlah ditampilkan", 5, 500, 20, step=5, key="n_detail")
    dd = DFS
    if cari.strip():
        dd = dd[dd[C.COL_TEXT].str.contains(re.escape(cari.strip()), case=False, na=False)]
    if urut == "Terbaru":
        dd = dd.sort_values(COL_TGL, ascending=False)
    elif urut == "Terlama":
        dd = dd.sort_values(COL_TGL)
    else:
        dd = dd.sample(frac=1, random_state=C.SEED)
    st.caption(f"{angka(len(dd))} ulasan cocok dengan filter; ditampilkan {min(int(n_tampil), len(dd))}. "
               f"Tidak ada nama atau id pengguna (NF-05). Klik satu baris untuk membuka Panel Detail.")
    dd = dd.head(int(n_tampil))
    tb = pd.DataFrame({"Tanggal": dd[COL_TGL].dt.strftime("%Y-%m-%d"),
                       "appVersion": dd[C.COL_VERSION].fillna("(kosong)"),
                       "Score": dd[C.COL_SCORE], "Label rating": dd[C.COL_LABEL].map(KELAS_ID),
                       "Prediksi teks": dd[COL_PRED].map(KELAS_ID),
                       "Sama": np.where(dd[C.COL_LABEL] == dd[COL_PRED], "ya", "tidak"),
                       "Ulasan": dd[C.COL_TEXT]})
    e1, e2 = st.columns([2.3, 1])
    with e1:
        sd = st.dataframe(tb, hide_index=True, height=460, on_select="rerun", selection_mode="single-row",
                          key="tabel_detail", column_config={
                              "Score": st.column_config.NumberColumn(format="%d ★"),
                              "Ulasan": st.column_config.TextColumn(width="large")})
    with e2, st.container(border=True):
        st.markdown("**Detail Ulasan Pengguna**")
        ps = sd.selection.rows if sd is not None else []
        if not ps:
            st.caption("Pilih satu baris di tabel.")
        else:
            r = dd.iloc[ps[0]]
            lab_aktif = KELAS_ID[r[LAB]]
            st.markdown(f"<span style='background:{WARNA[lab_aktif]}22;color:{WARNA[lab_aktif]};padding:2px 8px;"
                        f"border-radius:8px'><b>{lab_aktif}</b></span> &nbsp;<small>Sumber: "
                        f"{'labelScoreBase' if MODE == 'rating' else 'prediksi model teks'}</small>",
                        unsafe_allow_html=True)
            st.markdown(f"> {r[C.COL_TEXT]}")
            st.markdown(f"{'★' * int(r[C.COL_SCORE])}{'☆' * (5 - int(r[C.COL_SCORE]))} ({r[C.COL_SCORE]}) · "
                        f"app: mobileJKN")
            st.markdown(f"| | |\n|---|---|\n| Tanggal (at) | {r[COL_TGL]:%d/%m/%Y %H:%M} |\n"
                        f"| Versi Aplikasi (appVersion) | {r[C.COL_VERSION] if pd.notna(r[C.COL_VERSION]) else '(kosong)'} |\n"
                        f"| Rating numerik (score) | {r[C.COL_SCORE]} / 5 |\n"
                        f"| Label rating | {KELAS_ID[r[C.COL_LABEL]]} |\n| Prediksi teks | {KELAS_ID[r[COL_PRED]]} |")
            if isinstance(r["translation"], str) and r["translation"]:
                with st.expander("Terjemahan Inggris (kolom translation dari dataset)"):
                    st.write(r["translation"])

# --- Validasi Label (F-09) ---------------------------------------------------------------------
with tab_validasi:
    st.markdown("**Keselarasan label: rating vs VADER vs anotasi manual (RQ1)**")
    st.caption("Ringkasan dari `reports/`, tidak terpengaruh filter. VADER adalah leksikon bahasa Inggris dan "
               "hanya pembanding; anotasi manual yang menjadi acuan.")
    w1, w2 = st.columns(2)
    with w1, st.container(border=True):
        st.markdown("Rating vs VADER (seluruh data)")
        if RV is None:
            info_hilang("vader")
        else:
            ring = RV[RV["metrik"].isin(["n", "persen_sepakat", "cohen_kappa"])].pivot_table(
                index="cakupan", columns="metrik", values="nilai", aggfunc="first")
            for cak, r in ring.iterrows():
                st.markdown(f"- `{cak}`: n {angka(r['n'])}, sepakat {desimal(r['persen_sepakat'], 2)}%, "
                            f"kappa {desimal(r['cohen_kappa'])}")
            mat = RV[(RV["metrik"] == "jumlah") & (RV["cakupan"] == "data_bersih")].copy()
            mat["Rating"] = mat["label_rating"].map(KELAS_ID)
            mat["VADER"] = mat["label_vader"].map(KELAS_ID)
            urut3 = ["Negatif", "Netral", "Positif"]
            st.altair_chart((alt.Chart(mat).mark_rect().encode(
                x=alt.X("VADER:N", sort=urut3), y=alt.Y("Rating:N", sort=urut3),
                color=alt.Color("nilai:Q", scale=alt.Scale(scheme="blues"), legend=None))
                + alt.Chart(mat).mark_text().encode(x=alt.X("VADER:N", sort=urut3), y=alt.Y("Rating:N", sort=urut3),
                                                    text=alt.Text("nilai:Q", format=",")))
                .properties(height=200, title="Matriks rating x VADER (data_bersih)"), width="stretch", height=300)
    with w2, st.container(border=True):
        st.markdown("Kesepakatan dengan anotasi manual (400 ulasan dari data uji)")
        if KP is None:
            info_hilang("kappa")
        else:
            st.dataframe(KP, hide_index=True, column_config={
                "persen_sepakat": st.column_config.NumberColumn(format="%.2f"),
                "cohen_kappa": st.column_config.NumberColumn(format="%.4f")})
            st.caption("Bagian `acak` (200) adalah estimasi tak bias; bagian `terarah` sengaja memuat kasus "
                       "konflik dan bukan estimasi populasi. Anotator adalah anggota tim.")
    with st.container(border=True):
        st.markdown("Syarat sah seri teks: model vs anotasi dibanding rating vs anotasi")
        if VC is None:
            info_hilang("syarat_sah")
        else:
            st.markdown(f"Status: **{VC['status_syarat_sah'].iloc[0]}**")
            st.dataframe(VC[["pembanding", "bagian", "n", "persen_sepakat", "cohen_kappa", "macro_f1_terhadap_anotasi",
                             "recall_Negative_terhadap_anotasi", "recall_Neutral_terhadap_anotasi",
                             "recall_Positive_terhadap_anotasi", "selisih_ci_bawah_bootstrap",
                             "selisih_ci_atas_bootstrap", "peran"]], hide_index=True)
            st.caption("Sumber: `reports/validity_check.csv`. Kriteria resmi pada bagian acak; selisih kappa "
                       "dengan interval bootstrap berpasangan 95%.")

# --- Model Klasifikasi (F-03) ------------------------------------------------------------------
with tab_model:
    st.markdown("**Perbandingan model klasifikasi teks (TF-IDF + ML klasik)**")
    if MC is None:
        info_hilang("model")
    else:
        mt = MC[["model", "peran", "deskripsi", "cv_macro_f1_mean", "cv_macro_f1_sd", "uji_macro_f1", "uji_accuracy",
                 "uji_recall_Negative", "uji_recall_Neutral", "uji_recall_Positive", "p_value_vs_acuan",
                 "cohen_dz_vs_acuan", "catatan_uji"]]
        fmt = {c: st.column_config.NumberColumn(format="%.4f") for c in mt.columns if mt[c].dtype.kind == "f"}
        st.dataframe(mt, hide_index=True, column_config=fmt)
        st.caption("Sumber: `reports/model_comparison.csv`. Model utama: "
                   f"`{C.MAIN_MODEL}`. Metrik utama Macro-F1 (akurasi menyesatkan karena kelas tidak seimbang). "
                   "Lipat validasi silang tidak independen, p-value hanya indikatif. IndoBERT opsional dan belum "
                   "dikerjakan bila barisnya kosong.")
    m1, m2 = st.columns(2)
    with m1:
        st.markdown("Metrik per kelas model utama pada data uji")
        if PCM is None:
            info_hilang("per_kelas")
        else:
            pk = PCM[(PCM["model"] == C.MAIN_MODEL) & (PCM["evaluasi"] == "uji")].copy()
            pk["kelas"] = pk["kelas"].map(KELAS_ID)
            st.dataframe(pk[["kelas", "precision", "recall", "f1", "support"]], hide_index=True, column_config={
                c: st.column_config.NumberColumn(format="%.4f") for c in ("precision", "recall", "f1")})
            st.caption("Sumber: `reports/per_class_metrics.csv`. Recall Netral rendah: prediksi Netral tidak boleh "
                       "dibaca kuat.")
    with m2:
        st.markdown("Matriks kebingungan")
        if GAMBAR["cm"].exists():
            st.image(str(GAMBAR["cm"]), caption=f"reports/{GAMBAR['cm'].name}")
        else:
            st.info(f"`reports/{GAMBAR['cm'].name}` belum ada; jalankan `.venv/bin/python src/train_eval.py`.")

# --- Korpus dan Metode (F-01, F-02, konsistensi dengan reports/) --------------------------------
with tab_korpus:
    q1, q2 = st.columns(2)
    with q1, st.container(border=True):
        st.markdown("**Cakupan korpus (F-01)**")
        st.markdown(
            f"- Data bersih mobileJKN: {angka(INFO['n_bersih'])} baris\n"
            f"- Baris bertek bermakna (dipakai dasbor, kedua seri): {angka(len(DF))}\n"
            f"- Baris tanpa teks bermakna (tidak punya prediksi teks): {angka(INFO['n_tanpa_teks'])}\n"
            f"- Versi asli: {INFO['n_versi_asli']}; satuan versi setelah gabung (< {C.AMBANG_MINIMAL} ulasan): "
            f"{len(UNIT_URUT)}\n"
            f"- Rentang tanggal: {TGL_MIN:%d/%m/%Y} s.d. {TGL_MAX:%d/%m/%Y}\n"
            f"- appVersion kosong: {desimal(INFO['pct_versi_kosong'], 2)}% dari data bersih")
        if INFO["versi_tak_terpetakan"]:
            st.warning(f"Versi di data yang tidak ada di trend_by_version.csv: {INFO['versi_tak_terpetakan']}")
        if EDA is not None:
            e = EDA.set_index("metrik")["nilai"]
            st.caption(f"Pembanding `reports/eda_summary.csv`: jumlah_versi_unik_bersih = "
                       f"{e.get('jumlah_versi_unik_bersih', '-')}, appversion_kosong_pct_bersih = "
                       f"{e.get('appversion_kosong_pct_bersih', '-')}.")
    with q2, st.container(border=True):
        st.markdown("**Status verifikasi skema IGAR**")
        skema = [C.COL_APP, C.COL_TEXT, "translation", C.COL_SCORE, C.COL_DATE, C.COL_VERSION, C.COL_LABEL_RAW]
        kurang = [k for k in skema if k not in INFO["kolom_csv"]]
        if kurang:
            st.error(f"Kolom tidak ditemukan di data bersih: {kurang}")
        else:
            st.success("Skema terverifikasi: " + ", ".join(skema), icon=":material/check_circle:")
        st.caption("Dataset IGAR tidak memuat nama pengguna; dasbor juga tidak menampilkan indeks baris (NF-05).")
    with st.container(border=True):
        st.markdown("**Pipeline (F-02, F-03, NF-03)**")
        st.markdown(
            f"1. `src/preprocess.py`: buang content kosong dan duplikat, pembersihan teks (huruf kecil, URL, angka, "
            f"tanda baca, huruf berulang), label dari rating, split 80:20 berstrata dan berkelompok menurut teks "
            f"bersih. Normalisasi slang: {'kamus tersedia' if C.SLANG_DICT_PATH.exists() else 'belum aktif (kamus belum tersedia)'}; "
            f"stopword: {'daftar tersedia' if C.STOPWORD_PATH.exists() else 'belum aktif (daftar belum tersedia)'}.\n"
            f"2. `src/train_eval.py`: TF-IDF uni+bigram + Logistic Regression class_weight=balanced (utama), "
            f"pembanding LinearSVC dan Naive Bayes.\n"
            f"3. `src/version_trend.py`: prediksi lintas lipat ({C.N_CV_FOLDS} lipat berkelompok) untuk seluruh baris "
            f"bertek, tren per versi dan waktu, uji antar-versi.\n"
            f"Seed tetap {C.SEED}; semua parameter di `src/config.py`. Aplikasi ini hanya membaca hasil tersebut.")
    with st.container(border=True):
        st.markdown("**Pemeriksaan konsistensi: hitungan ulang dari data (tanpa filter) vs reports/**")
        hasil = []
        if TV is not None:
            d = DF[DF[COL_UNIT] != TANPA_VERSI]
            hv = ringkas(d, d[COL_UNIT]).reindex(TV["unit_versi"])
            kol = [c for c in hv.columns if "_n_" in c or "_prop_" in c or c == "n_ulasan"]
            selisih = (hv[kol].to_numpy(float) - TV.set_index("unit_versi")[kol].to_numpy(float))
            hasil.append(("trend_by_version.csv", len(TV), float(np.nanmax(np.abs(selisih)))))
        if TY is not None:
            for jenis_r, jenis_a in (("tahun", "Tahunan"), ("kuartal", "Kuartalan")):
                ty = TY[TY["jenis_periode"] == jenis_r].set_index("periode")
                hy = ringkas(DF, kunci_periode(DF[COL_TGL], jenis_a)).reindex(ty.index.astype(str))
                kol = [c for c in hy.columns if "_n_" in c or "_prop_" in c or c == "n_ulasan"]
                selisih = hy[kol].to_numpy(float) - ty[kol].to_numpy(float)
                hasil.append((f"trend_by_year.csv ({jenis_r})", len(ty), float(np.nanmax(np.abs(selisih)))))
        if hasil:
            hk = pd.DataFrame(hasil, columns=["Berkas", "Baris", "Selisih maksimum"])
            hk["Status"] = np.where(hk["Selisih maksimum"] < 1e-9, "sama", "BERBEDA")
            st.dataframe(hk, hide_index=True)
            if (hk["Status"] != "sama").any():
                st.error("Data dan reports/ tidak sinkron. Jalankan ulang `src/version_trend.py`.")
        else:
            st.info("reports/ tren belum ada, pemeriksaan dilewati.")
        if GAMBAR["tren"].exists():
            with st.expander("Gambar tren teks vs rating dari reports/"):
                st.image(str(GAMBAR["tren"]), caption=f"reports/{GAMBAR['tren'].name}")

st.divider()
st.caption("SentimJKN · Proyek Sains Data Kelompok 01 Informatika Unud · Dataset IGAR (Mendeley Data). "
           "Hasil adalah asosiasi, bukan sebab. Label teks adalah prediksi model.")
