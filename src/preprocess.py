"""Pembersihan teks mobileJKN dan split latih/uji berstrata (bagian 3.2 artikel).

Urutan: buang content kosong dan duplikat (definisi sama dengan eda.py) ->
bersihkan teks -> beri label dari rating -> tandai clean_text kosong ->
split 80:20 berstrata pada label DAN berkelompok menurut clean_text
(program.md bagian 4, "Kebocoran teks kembar").
Tidak ada fit TF-IDF dan tidak ada oversampling di sini; keduanya dilakukan
nanti hanya pada data latih.

Jalankan dari akar repo: .venv/bin/python src/preprocess.py [--normalize-slang] [--no-stopwords]
"""
import argparse
import re
import warnings

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from eda import drop_empty_and_duplicates

RE_URL = re.compile(r"(https?://\S+|www\.\S+)")
RE_DIGIT = re.compile(r"\d+")
RE_NON_LETTER = re.compile(r"[^a-z\s]")
# Huruf yang sama berulang 3 kali atau lebih diringkas menjadi satu
# (mis. "bagusss" -> "bagus"). Keterbatasan: "maaaf" menjadi "maf".
RE_ELONG = re.compile(r"([a-z])\1{2,}")
RE_SPACE = re.compile(r"\s+")


def load_slang_dict(path):
    """Baca kamus slang dari berkas pengguna: CSV dua kolom (slang, baku) dengan header."""
    d = pd.read_csv(path, dtype=str).dropna()
    return dict(zip(d.iloc[:, 0].str.strip().str.lower(), d.iloc[:, 1].str.strip().str.lower()))


def load_stopwords(path):
    """Baca stopword dari berkas pengguna (satu kata per baris); kata negasi selalu dikeluarkan."""
    with open(path, encoding="utf-8") as f:
        words = {w.strip().lower() for w in f if w.strip()}
    return words - C.NEGATION_WORDS


def clean_text(text, slang=None, stopwords=None):
    """Bersihkan satu teks ulasan."""
    t = str(text).lower()
    t = RE_URL.sub(" ", t)
    # Semua deretan angka dibuang karena tidak membawa sentimen
    # (catatan: bentuk ulang "lama2" menjadi "lama")
    t = RE_DIGIT.sub(" ", t)
    # Tanda baca, emoji, dan karakter non-huruf lain dibuang
    t = RE_NON_LETTER.sub(" ", t)
    t = RE_ELONG.sub(r"\1", t)
    tokens = t.split()
    if slang:
        tokens = " ".join(slang.get(w, w) for w in tokens).split()
    if stopwords:
        tokens = [w for w in tokens if w not in stopwords]
    return RE_SPACE.sub(" ", " ".join(tokens)).strip()


def resolve_resources(normalize_slang, remove_stopwords):
    """Muat kamus slang dan stopword hanya jika berkas pengguna tersedia."""
    slang = None
    if normalize_slang:
        if C.SLANG_DICT_PATH.exists():
            slang = load_slang_dict(C.SLANG_DICT_PATH)
            print(f"Normalisasi slang AKTIF: {len(slang)} entri dari {C.SLANG_DICT_PATH.relative_to(C.ROOT)}")
        else:
            warnings.warn(f"Kamus slang tidak ditemukan di {C.SLANG_DICT_PATH.relative_to(C.ROOT)}; "
                          "normalisasi slang DILEWATI.")
    else:
        print("Normalisasi slang TIDAK AKTIF (normalize_slang=False).")

    stopwords = None
    if remove_stopwords:
        if C.STOPWORD_PATH.exists():
            stopwords = load_stopwords(C.STOPWORD_PATH)
            print(f"Stopword removal AKTIF: {len(stopwords)} kata (negasi dikecualikan) "
                  f"dari {C.STOPWORD_PATH.relative_to(C.ROOT)}")
        else:
            warnings.warn(f"Daftar stopword tidak ditemukan di {C.STOPWORD_PATH.relative_to(C.ROOT)}; "
                          "stopword removal DILEWATI.")
    else:
        print("Stopword removal TIDAK AKTIF.")
    return slang, stopwords


def build_clean(normalize_slang=False, remove_stopwords=True):
    """Data bersih mobileJKN: kolom asli + clean_text + label."""
    raw = pd.read_csv(C.RATING_CSV)
    m = raw[raw[C.COL_APP] == C.TARGET_APP]
    n_raw = len(m)
    m = drop_empty_and_duplicates(m).copy()
    print(f"mobileJKN: {n_raw} baris mentah -> {len(m)} baris setelah buang content kosong dan duplikat")

    slang, stopwords = resolve_resources(normalize_slang, remove_stopwords)
    m[C.COL_CLEAN] = m[C.COL_TEXT].map(lambda x: clean_text(x, slang, stopwords))
    m[C.COL_LABEL] = m[C.COL_SCORE].map(C.RATING_TO_LABEL)
    if m[C.COL_LABEL].isna().any():
        raise ValueError("Ada score di luar 1-5.")
    mismatch = (m[C.COL_LABEL].str.lower() != m[C.COL_LABEL_RAW].str.lower()).sum()
    print(f"Label dari peta rating berbeda dengan labelScoreBase: {mismatch} baris")
    # Baris dengan teks bersih kosong tetap disimpan di data bersih (untuk analisis rating),
    # tetapi ditandai dan tidak masuk split latih/uji
    m[C.COL_TEXT_EMPTY] = m[C.COL_CLEAN].str.strip() == ""
    print(f"Baris dengan clean_text kosong (disimpan, tidak masuk split): {int(m[C.COL_TEXT_EMPTY].sum())}")
    return m


def group_key(df):
    """Kunci kelompok = clean_text (huruf kecil, tanpa spasi tepi)."""
    return df[C.COL_CLEAN].str.lower().str.strip()


def split(df):
    """Split latih/uji berstrata pada label dan berkelompok menurut clean_text.

    Pilihan: StratifiedGroupKFold dengan N_SPLIT_FOLDS=5 lipat (shuffle, seed dari
    config), lalu lipat pertama dipakai sebagai uji sehingga rasio uji sekitar
    TEST_SIZE=0.2. Semua baris dengan clean_text sama berada di lipat yang sama,
    jadi tidak ada teks kembar di latih dan uji. Proporsi label dan rasio uji
    hanya mendekati target karena kelompok tidak dapat dipecah; angka
    sebenarnya dicatat di reports/split_check.csv.
    """
    sgkf = StratifiedGroupKFold(n_splits=C.N_SPLIT_FOLDS, shuffle=True, random_state=C.SEED)
    train_idx, test_idx = next(sgkf.split(df, df[C.COL_LABEL], groups=group_key(df)))
    return df.iloc[train_idx], df.iloc[test_idx]


def split_check(df, split_df, train, test):
    """Metrik pemeriksaan split untuk reports/split_check.csv."""
    g_train = set(group_key(train))
    g_test = group_key(test)
    labels_per_text = split_df.groupby(group_key(split_df))[C.COL_LABEL].nunique()
    labels_per_text_train = train.groupby(group_key(train))[C.COL_LABEL].nunique()
    rows = [
        ("baris_data_bersih", len(df)),
        ("baris_text_empty_tidak_masuk_split", int(df[C.COL_TEXT_EMPTY].sum())),
        ("baris_masuk_split", len(split_df)),
        ("baris_latih", len(train)),
        ("baris_uji", len(test)),
        ("rasio_uji_per_total_split", round(len(test) / len(split_df), 4)),
        ("clean_text_unik_split", int(group_key(split_df).nunique())),
        ("clean_text_unik_latih", len(g_train)),
        ("clean_text_unik_uji", int(g_test.nunique())),
        ("pct_baris_uji_clean_text_ada_di_latih", round(g_test.isin(g_train).mean() * 100, 4)),
        ("clean_text_dengan_lebih_dari_satu_label", int((labels_per_text > 1).sum())),
        ("clean_text_dengan_lebih_dari_satu_label_latih", int((labels_per_text_train > 1).sum())),
    ]
    for name, part in (("total_split", split_df), ("latih", train), ("uji", test)):
        pct = part[C.COL_LABEL].value_counts(normalize=True).reindex(C.LABEL_ORDER).fillna(0) * 100
        rows += [(f"pct_{k}_{name}", round(pct[k], 2)) for k in C.LABEL_ORDER]
    # dtype object agar bilangan bulat tidak ditulis sebagai desimal
    return pd.DataFrame(rows, columns=["metrik", "nilai"], dtype=object)


def describe_split(name, df):
    counts = df[C.COL_LABEL].value_counts().reindex(C.LABEL_ORDER)
    pct = counts / len(df) * 100
    parts = ", ".join(f"{k} {counts[k]} ({pct[k]:.2f}%)" for k in C.LABEL_ORDER)
    print(f"{name}: {len(df)} baris | {parts}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--normalize-slang", action="store_true",
                    help=f"aktifkan normalisasi slang (butuh {C.SLANG_DICT_PATH.relative_to(C.ROOT)})")
    ap.add_argument("--no-stopwords", action="store_true", help="matikan stopword removal")
    args = ap.parse_args()

    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = build_clean(normalize_slang=args.normalize_slang, remove_stopwords=not args.no_stopwords)
    split_df = df[~df[C.COL_TEXT_EMPTY]]
    train, test = split(split_df)
    df.to_csv(C.CLEAN_CSV, index=False)
    train.to_csv(C.SPLIT_TRAIN_CSV, index=False)
    test.to_csv(C.SPLIT_TEST_CSV, index=False)
    check = split_check(df, split_df, train, test)
    check.to_csv(C.SPLIT_CHECK_CSV, index=False)

    describe_split("Data bersih", df)
    describe_split("Masuk split", split_df)
    describe_split("Train", train)
    describe_split("Test", test)
    print("\nsplit_check:")
    print(check.to_string(index=False))
    print("Contoh pembersihan:")
    for raw_t, clean_t in df[[C.COL_TEXT, C.COL_CLEAN]].sample(5, random_state=C.SEED).itertuples(index=False):
        print(f"  {raw_t!r} -> {clean_t!r}")
    for p in (C.CLEAN_CSV, C.SPLIT_TRAIN_CSV, C.SPLIT_TEST_CSV, C.SPLIT_CHECK_CSV):
        print(f"Tersimpan: {p.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
