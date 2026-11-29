"""EDA dataset IGAR untuk mobileJKN.

Menghitung statistik dari CSV mentah, menyimpan reports/eda_summary.csv dan dua gambar,
lalu mencetak perbandingan tiap angka dengan nilai acuan.

Jalankan dari akar repo: .venv/bin/python src/eda.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import config as C

# Nilai acuan hanya untuk dibandingkan di konsol, tidak dipakai menghitung.
SUMBER = "acuan"

EXP_RATING_ROWS = 617722
EXP_VADER_ROWS = 617722
EXP_APP_COUNTS = {"JMO": 200000, "satusehat": 190696, "mobileJKN": 122103,
                  "pertamina": 96291, "KAI": 7311, "BMKG": 1321}
EXP_MJKN_ROWS_RAW = 122103
EXP_CONTENT_EMPTY = 1
EXP_DUPLICATES = 3
EXP_DUP_ALL_COLUMNS = 0
# 122.103 dikurangi 1 content kosong dan 3 duplikat; baris dengan clean_text kosong
# tetap ada dan ditandai text_empty oleh preprocess.py.
EXP_MJKN_ROWS_CLEAN = 122099
EXP_N_VERSIONS = 46
EXP_DATE_MIN = "2016-06-07"
EXP_DATE_MAX = "2021-11-05"
EXP_SPAN_DAYS = 1976
EXP_VERSION_EMPTY_PCT = 16.77
EXP_LABEL_PCT = {"Positive": 54.3, "Negative": 38.6, "Neutral": 7.0}
EXP_LABEL_COUNTS = {"Positive": 66325, "Negative": 47182, "Neutral": 8596}
EXP_LABEL_MATCH_MAP = 1.0
EXP_SCORE_COUNTS = {1: 39543, 2: 7639, 3: 8596, 4: 10372, 5: 55953}
EXP_YEAR_COUNTS = {2016: 834, 2017: 2455, 2018: 8655, 2019: 24568, 2020: 55262, 2021: 30329}
EXP_VADER_COUNTS = {"positive": 64860, "neutral": 34367, "negative": 22876}
EXP_MEAN_PER_VERSION = 2209.3
EXP_VERSIONS_BELOW_30 = 2
EXP_WORDS_MEDIAN = 4
EXP_WORDS_MEAN = 8.774778
EXP_WORDS_MIN = 1
EXP_WORDS_Q1 = 1
EXP_WORDS_Q3 = 12
EXP_WORDS_MAX = 283


def is_empty_text(s: pd.Series) -> pd.Series:
    """Content kosong = NaN atau hanya berisi spasi."""
    return s.isna() | (s.astype("string").str.strip() == "")


def drop_empty_and_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Buang content kosong, lalu buang duplikat.

    Duplikat = baris dengan content, at, dan score sama (C.DUP_SUBSET); kemunculan
    pertama disimpan. Duplikat "semua kolom" tidak dipakai karena kolom indeks
    'Unnamed: 0' selalu unik.
    """
    df = df[~is_empty_text(df[C.COL_TEXT])]
    return df.drop_duplicates(subset=C.DUP_SUBSET, keep="first")


def load_raw():
    """Baca Rating dan VADER CSV mentah."""
    rating = pd.read_csv(C.RATING_CSV)
    vader = pd.read_csv(C.VADER_CSV)
    return rating, vader


def load_mobilejkn_with_vader(rating: pd.DataFrame, vader: pd.DataFrame) -> pd.DataFrame:
    """Subset mobileJKN dari Rating CSV, ditambah vader_label dari VADER CSV.

    Kedua CSV disejajarkan per indeks baris; skrip memeriksa bahwa content
    dan at pada indeks yang sama identik sebelum menggabungkan.
    """
    m = rating[rating[C.COL_APP] == C.TARGET_APP].copy()
    v = vader.loc[m.index]
    same_text = (m[C.COL_TEXT].fillna("").to_numpy() == v[C.COL_TEXT].fillna("").to_numpy()).all()
    same_date = (m[C.COL_DATE].to_numpy() == v[C.COL_DATE].to_numpy()).all()
    if not (same_text and same_date):
        raise ValueError("Baris Rating dan VADER CSV tidak sejajar; penggabungan dibatalkan.")
    m[C.COL_VADER] = v[C.COL_VADER]
    return m


def version_sort_key(v: str):
    """Urutkan versi secara numerik (mis. 1.9 < 1.10 < 2.0.0)."""
    return tuple(int(p) if p.isdigit() else 0 for p in str(v).split("."))


def word_count(s: pd.Series) -> pd.Series:
    return s.dropna().astype(str).str.split().str.len()


def compute(rating: pd.DataFrame, vader: pd.DataFrame):
    """Hitung semua metrik; mengembalikan daftar (metrik, nilai, acuan, sumber, desimal)."""
    rows = []

    def add(name, value, expected=None, source="", ndigits=None):
        rows.append((name, value, expected, source, ndigits))

    add("rating_csv_baris", len(rating), EXP_RATING_ROWS, SUMBER)
    add("vader_csv_baris", len(vader), EXP_VADER_ROWS, SUMBER)
    for app, n in rating[C.COL_APP].value_counts().items():
        add(f"baris_app_{app}", int(n), EXP_APP_COUNTS.get(app), SUMBER)

    m = load_mobilejkn_with_vader(rating, vader)
    add("mobilejkn_baris_mentah", len(m), EXP_MJKN_ROWS_RAW, SUMBER)
    n_empty = int(is_empty_text(m[C.COL_TEXT]).sum())
    add("mobilejkn_content_kosong", n_empty, EXP_CONTENT_EMPTY, SUMBER)
    non_empty = m[~is_empty_text(m[C.COL_TEXT])]
    add("mobilejkn_duplikat_content_at_score", int(non_empty.duplicated(C.DUP_SUBSET).sum()),
        EXP_DUPLICATES, SUMBER)
    add("mobilejkn_duplikat_semua_kolom", int(m.duplicated().sum()), EXP_DUP_ALL_COLUMNS, SUMBER)
    other_cols = [c for c in m.columns if c not in ("Unnamed: 0", C.COL_VADER)]
    add("mobilejkn_duplikat_semua_kolom_tanpa_indeks", int(m.duplicated(other_cols).sum()))
    clean = drop_empty_and_duplicates(m)
    add("mobilejkn_baris_setelah_buang_kosong_duplikat", len(clean), EXP_MJKN_ROWS_CLEAN, SUMBER)

    # Statistik data mentah mobileJKN
    dates = pd.to_datetime(m[C.COL_DATE])
    add("tanggal_min", str(dates.min().date()), EXP_DATE_MIN, SUMBER)
    add("tanggal_max", str(dates.max().date()), EXP_DATE_MAX, SUMBER)
    add("rentang_hari", int((dates.max() - dates.min()).days), EXP_SPAN_DAYS, SUMBER)
    add("jumlah_versi_unik", int(m[C.COL_VERSION].nunique()), EXP_N_VERSIONS, SUMBER)
    add("appversion_kosong_pct", m[C.COL_VERSION].isna().mean() * 100, EXP_VERSION_EMPTY_PCT, SUMBER, 2)
    vc = m[C.COL_VERSION].value_counts()
    add("rata2_ulasan_per_versi_baris_berversi", vc.mean(), EXP_MEAN_PER_VERSION, SUMBER, 1)
    add(f"versi_kurang_dari_{C.AMBANG_MINIMAL}_ulasan", int((vc < C.AMBANG_MINIMAL).sum()),
        EXP_VERSIONS_BELOW_30 if C.AMBANG_MINIMAL == 30 else None, SUMBER)

    for s, n in m[C.COL_SCORE].value_counts().sort_index().items():
        add(f"score_{s}_jumlah", int(n), EXP_SCORE_COUNTS.get(int(s)), SUMBER)
    lab = m[C.COL_LABEL_RAW]
    for k in C.LABEL_ORDER:
        add(f"label_rating_{k}_jumlah_mentah", int((lab == k).sum()), EXP_LABEL_COUNTS.get(k), SUMBER)
    for k in C.LABEL_ORDER:
        add(f"label_rating_{k}_pct_mentah", (lab == k).mean() * 100, EXP_LABEL_PCT.get(k), SUMBER, 1)
    mapped = m[C.COL_SCORE].map(C.RATING_TO_LABEL)
    add("labelScoreBase_sama_dengan_peta_rating_proporsi",
        (mapped.str.lower() == lab.str.lower()).mean(), EXP_LABEL_MATCH_MAP, SUMBER, 6)

    for y, n in dates.dt.year.value_counts().sort_index().items():
        add(f"ulasan_tahun_{y}", int(n), EXP_YEAR_COUNTS.get(int(y)), SUMBER)

    for k, n in m[C.COL_VADER].value_counts().items():
        add(f"vader_{k}_jumlah_mentah", int(n), EXP_VADER_COUNTS.get(k), SUMBER)
    for k, p in m[C.COL_VADER].value_counts(normalize=True).items():
        add(f"vader_{k}_pct_mentah", p * 100, ndigits=1)

    wc = word_count(m[C.COL_TEXT])
    add("panjang_kata_mean_mentah", wc.mean(), EXP_WORDS_MEAN, SUMBER, 6)
    add("panjang_kata_min_mentah", int(wc.min()), EXP_WORDS_MIN, SUMBER)
    add("panjang_kata_q1_mentah", wc.quantile(0.25), EXP_WORDS_Q1, SUMBER, 1)
    add("panjang_kata_median_mentah", wc.median(), EXP_WORDS_MEDIAN, SUMBER, 1)
    add("panjang_kata_q3_mentah", wc.quantile(0.75), EXP_WORDS_Q3, SUMBER, 1)
    add("panjang_kata_max_mentah", int(wc.max()), EXP_WORDS_MAX, SUMBER)
    add("satu_kata_pct_mentah", (wc == 1).mean() * 100, ndigits=2)

    # Statistik setelah buang content kosong dan duplikat (tanpa acuan)
    lab_c = clean[C.COL_LABEL_RAW]
    for k in C.LABEL_ORDER:
        add(f"label_rating_{k}_pct_bersih", (lab_c == k).mean() * 100, ndigits=2)
    for k, p in clean[C.COL_VADER].value_counts(normalize=True).items():
        add(f"vader_{k}_pct_bersih", p * 100, ndigits=2)
    wc_c = word_count(clean[C.COL_TEXT])
    add("panjang_kata_median_bersih", wc_c.median(), ndigits=1)
    add("satu_kata_pct_bersih", (wc_c == 1).mean() * 100, ndigits=2)
    vc_c = clean[C.COL_VERSION].value_counts()
    add("jumlah_versi_unik_bersih", int(vc_c.size))
    add(f"versi_kurang_dari_{C.AMBANG_MINIMAL}_ulasan_bersih", int((vc_c < C.AMBANG_MINIMAL).sum()))
    add("appversion_kosong_pct_bersih", clean[C.COL_VERSION].isna().mean() * 100, ndigits=2)
    return rows, clean


def status(value, expected, ndigits):
    if expected is None:
        return "info (tanpa acuan)"
    if ndigits is not None:
        ok = round(float(value), ndigits) == round(float(expected), ndigits)
    else:
        ok = value == expected
    return "COCOK" if ok else "TIDAK COCOK"


def fmt(value, ndigits):
    if ndigits is not None and isinstance(value, float):
        return f"{value:.{ndigits}f}"
    return str(value)


def plot_label_distribution(clean: pd.DataFrame):
    """Proporsi label rating vs label VADER pada data bersih mobileJKN."""
    rat = clean[C.COL_LABEL_RAW].value_counts(normalize=True).reindex(C.LABEL_ORDER).fillna(0) * 100
    vad = (clean[C.COL_VADER].str.capitalize().value_counts(normalize=True)
           .reindex(C.LABEL_ORDER).fillna(0) * 100)
    x = range(len(C.LABEL_ORDER))
    w = 0.38
    fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
    b1 = ax.bar([i - w / 2 - 0.01 for i in x], rat.values, w, color="#2a78d6", label="Label rating")
    b2 = ax.bar([i + w / 2 + 0.01 for i in x], vad.values, w, color="#eb6834", label="Label VADER")
    for bars in (b1, b2):
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, color="#52514e", padding=2)
    ax.set_xticks(list(x), C.LABEL_ORDER)
    ax.set_ylabel("Persentase ulasan (%)")
    ax.set_title(f"Distribusi label mobileJKN (n = {len(clean):,})".replace(",", "."))
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e3", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.LABEL_DIST_PNG)
    plt.close(fig)


def plot_reviews_per_version(clean: pd.DataFrame):
    """Jumlah ulasan per versi (baris berversi) dengan garis AMBANG_MINIMAL."""
    vc = clean[C.COL_VERSION].value_counts()
    vc = vc.reindex(sorted(vc.index, key=version_sort_key))
    fig, ax = plt.subplots(figsize=(11, 4.5), dpi=150)
    ax.bar(range(len(vc)), vc.values, color="#2a78d6", width=0.8)
    ax.axhline(C.AMBANG_MINIMAL, color="#52514e", linestyle="--", linewidth=1,
               label=f"AMBANG_MINIMAL = {C.AMBANG_MINIMAL} ulasan")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(vc)), vc.index, rotation=90, fontsize=7)
    ax.set_xlim(-0.6, len(vc) - 0.4)
    ax.set_xlabel("appVersion")
    ax.set_ylabel("Jumlah ulasan (skala log)")
    ax.set_title(f"Ulasan per versi mobileJKN ({len(vc)} versi; appVersion kosong tidak ditampilkan)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e3", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(C.REVIEWS_PER_VERSION_PNG)
    plt.close(fig)


def main():
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rating, vader = load_raw()
    rows, clean = compute(rating, vader)

    pd.DataFrame(
        [(name, fmt(value, nd)) for name, value, _, _, nd in rows], columns=["metrik", "nilai"]
    ).to_csv(C.EDA_SUMMARY_CSV, index=False)
    plot_label_distribution(clean)
    plot_reviews_per_version(clean)

    width = max(len(r[0]) for r in rows)
    print(f"{'metrik':<{width}}  {'nilai':>12}  {'acuan':>12}  status  [sumber]")
    n_ok = n_bad = 0
    for name, value, expected, source, nd in rows:
        st = status(value, expected, nd)
        n_ok += st == "COCOK"
        n_bad += st == "TIDAK COCOK"
        exp_s = "-" if expected is None else fmt(float(expected) if nd else expected, nd)
        src = f"[{source}]" if source else ""
        print(f"{name:<{width}}  {fmt(value, nd):>12}  {exp_s:>12}  {st}  {src}")
    print(f"\nRingkasan: {n_ok} COCOK, {n_bad} TIDAK COCOK, "
          f"{sum(r[2] is None for r in rows)} info tanpa acuan.")
    print(f"Tersimpan: {C.EDA_SUMMARY_CSV.relative_to(C.ROOT)}, "
          f"{C.LABEL_DIST_PNG.relative_to(C.ROOT)}, {C.REVIEWS_PER_VERSION_PNG.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
