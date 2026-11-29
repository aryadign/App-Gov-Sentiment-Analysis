"""RQ1: keselarasan label rating dengan sentimen teks (bagian 4.1 artikel).

Tahap A (selalu jalan, tanpa anotasi):
  1. Silang label rating (3 kelas) vs label VADER (3 kelas) pada data bersih
     mobileJKN -> reports/rating_vs_vader.csv (matriks, persen kesepakatan,
     Cohen's kappa), untuk dua cakupan: semua baris bersih dan baris dengan
     clean_text tidak kosong (baris yang dipakai model).
  2. Sampel anotasi 400 ulasan dari split uji -> reports/annotation_sample.csv
     (untuk anotator: id_baris, content, anotator_1, anotator_2, final kosong;
     tanpa bagian, rating, dan VADER) dan reports/annotation_key.csv (kunci
     bagian, sub_bagian, rating, dan VADER, tidak dibagikan).
     - 200 "acak": acak berstrata menurut label rating, alokasi proporsional
       (largest remainder) terhadap proporsi label di split uji.
     - 200 "terarah": rating 3, rating 4-5 dengan VADER bukan positive, dan
       rating 1-2 dengan VADER bukan negative (kuota di config.py).
     Tidak ada clean_text kembar di dalam sampel: baris diambil berurutan dari
     urutan acak (seed tetap) dan baris yang clean_text-nya sudah terambil
     dilewati. Jadi peluang terambil mengikuti baris, bukan teks unik.

Tahap B (hanya bila anotasi sudah terisi):
  Tim mengisi kolom anotator_1, anotator_2, dan final (konflik diselesaikan
  diskusi; final boleh kosong bila kedua anotator sama) lalu menyimpan berkas
  terisi di jalur yang sama, reports/annotation_sample.csv. Skrip menghitung
  Cohen's kappa antar-anotator serta kappa dan persen kesepakatan final vs
  rating dan final vs VADER, terpisah untuk bagian acak, terarah, dan semua
  -> reports/agreement_kappa.csv. Bila berkas sudah terisi, tahap A tidak
  menimpanya; skrip hanya memeriksa bahwa id barisnya sama dengan sampel yang
  dibangun ulang.

Jalankan dari akar repo: .venv/bin/python src/label_check.py
"""
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import config as C
from preprocess import group_key

COL_ID = "id_baris"  # = kolom 'Unnamed: 0' (indeks baris di Rating_labeled.csv)
COL_BAGIAN = "bagian"
COL_SUBBAGIAN = "sub_bagian"
COL_A1, COL_A2, COL_FINAL = "anotator_1", "anotator_2", "final"
ANNOTATOR_COLS = [COL_A1, COL_A2]


def read_processed(path):
    """Baca CSV olahan tanpa mengubah teks seperti 'nan' atau 'null' menjadi NaN."""
    df = pd.read_csv(path, keep_default_na=False, na_values={C.COL_VERSION: [""]})
    return df.rename(columns={"Unnamed: 0": COL_ID})


def attach_vader(df, vader):
    """Tambah label VADER (huruf awal besar) ke baris data olahan.

    id_baris adalah posisi baris di Rating_labeled.csv; VADER_labeled.csv
    sejajar per posisi baris dengan berkas itu. Content dan tanggal diperiksa
    identik sebelum label dipakai.
    """
    v = vader.iloc[df[COL_ID].to_numpy()]
    same_text = (df[C.COL_TEXT].to_numpy() == v[C.COL_TEXT].fillna("").to_numpy()).all()
    same_date = (df[C.COL_DATE].to_numpy() == v[C.COL_DATE].to_numpy()).all()
    if not (same_text and same_date):
        raise ValueError("Baris data olahan dan VADER CSV tidak sejajar; penggabungan dibatalkan.")
    out = df.copy()
    out[C.COL_VADER] = v[C.COL_VADER].str.capitalize().to_numpy()
    if out[C.COL_VADER].isna().any() or not out[C.COL_VADER].isin(C.LABEL_ORDER).all():
        raise ValueError("Ada label VADER kosong atau di luar 3 kelas.")
    return out


# ---------------------------------------------------------------------------
# Tahap A.1: rating vs VADER
# ---------------------------------------------------------------------------
def crosstab_rows(cakupan, rating, vader):
    """Baris format panjang: matriks jumlah, n, persen sepakat, kappa."""
    cm = confusion_matrix(rating, vader, labels=C.LABEL_ORDER)
    rows = []
    for i, r in enumerate(C.LABEL_ORDER):
        for j, v in enumerate(C.LABEL_ORDER):
            rows.append((cakupan, "jumlah", r, v, int(cm[i, j])))
    rows.append((cakupan, "n", "", "", int(cm.sum())))
    rows.append((cakupan, "persen_sepakat", "", "", round(float(np.trace(cm) / cm.sum() * 100), 4)))
    rows.append((cakupan, "cohen_kappa", "", "", round(float(cohen_kappa_score(rating, vader)), 4)))
    return rows, cm


def rating_vs_vader(clean):
    rows = []
    for cakupan, part in (("data_bersih", clean),
                          ("clean_text_tidak_kosong", clean[~clean[C.COL_TEXT_EMPTY]])):
        r, cm = crosstab_rows(cakupan, part[C.COL_LABEL], part[C.COL_VADER])
        rows += r
        print(f"\nRating (baris) vs VADER (kolom), cakupan {cakupan}, n = {cm.sum()}")
        print(pd.DataFrame(cm, index=C.LABEL_ORDER, columns=C.LABEL_ORDER).to_string())
        print(f"persen sepakat = {r[-2][4]:.2f}%, Cohen's kappa = {r[-1][4]:.4f}")
    out = pd.DataFrame(rows, columns=["cakupan", "metrik", "label_rating", "label_vader", "nilai"],
                       dtype=object)
    out.to_csv(C.RATING_VS_VADER_CSV, index=False)
    print(f"Tersimpan: {C.RATING_VS_VADER_CSV.relative_to(C.ROOT)}")


# ---------------------------------------------------------------------------
# Tahap A.2: sampel anotasi
# ---------------------------------------------------------------------------
def proportional_quota(counts, n):
    """Alokasi proporsional dengan metode largest remainder (urutan LABEL_ORDER bila seri)."""
    exact = counts / counts.sum() * n
    quota = np.floor(exact).astype(int)
    rest = (exact - quota).sort_values(ascending=False, kind="stable")
    for k in rest.index[: n - int(quota.sum())]:
        quota[k] += 1
    return quota


def pick(pool, n, taken):
    """Ambil n baris dari pool (urutan acak, seed tetap) tanpa clean_text kembar.

    taken: himpunan kunci clean_text yang sudah terambil (diperbarui di tempat).
    """
    shuffled = pool.sample(frac=1, random_state=C.SEED)
    keys = group_key(shuffled)
    chosen = []
    for idx, key in zip(shuffled.index, keys):
        if key in taken:
            continue
        taken.add(key)
        chosen.append(idx)
        if len(chosen) == n:
            break
    if len(chosen) < n:
        raise ValueError(f"Pool hanya cukup untuk {len(chosen)} dari {n} baris.")
    return shuffled.loc[chosen]


def build_sample(test):
    taken = set()
    parts = []
    counts = test[C.COL_LABEL].value_counts().reindex(C.LABEL_ORDER)
    quota = proportional_quota(counts, C.ANNOT_N_ACAK)
    for lab in C.LABEL_ORDER:
        s = pick(test[test[C.COL_LABEL] == lab], int(quota[lab]), taken)
        parts.append(s.assign(**{COL_BAGIAN: "acak", COL_SUBBAGIAN: f"strata_{lab}"}))

    pools = {
        "rating_3": test[test[C.COL_SCORE] == 3],
        "rating_4_5_beda_vader": test[test[C.COL_SCORE].isin([4, 5]) & (test[C.COL_VADER] != "Positive")],
        "rating_1_2_beda_vader": test[test[C.COL_SCORE].isin([1, 2]) & (test[C.COL_VADER] != "Negative")],
    }
    for name, n in C.ANNOT_TERARAH_KUOTA.items():
        s = pick(pools[name], n, taken)
        parts.append(s.assign(**{COL_BAGIAN: "terarah", COL_SUBBAGIAN: name}))

    sample = pd.concat(parts)
    # Urutan baris diacak agar bagian dan strata tidak berurutan saat dianotasi
    sample = sample.sample(frac=1, random_state=C.SEED).reset_index(drop=True)
    print("\nAlokasi sampel:")
    print(sample.groupby([COL_BAGIAN, COL_SUBBAGIAN]).size().to_string())
    return sample


def check_sample(sample, test):
    n_total = C.ANNOT_N_ACAK + sum(C.ANNOT_TERARAH_KUOTA.values())
    assert len(sample) == n_total, "Ukuran sampel salah."
    assert sample[COL_ID].isin(test[COL_ID]).all(), "Ada baris sampel di luar split uji."
    assert sample[COL_ID].is_unique, "Ada id_baris kembar."
    assert group_key(sample).is_unique, "Ada clean_text kembar di dalam sampel."


def is_filled(df):
    """True bila ada sel anotasi yang sudah diisi."""
    cols = [c for c in ANNOTATOR_COLS + [COL_FINAL] if c in df.columns]
    return any(df[c].astype(str).str.strip().ne("").any() for c in cols)


def save_sample(sample):
    """Simpan berkas anotator dan kunci; berkas yang sudah terisi tidak ditimpa."""
    # Berkas anotator tanpa bagian/sub_bagian, rating, dan VADER (agar tidak bias);
    # bagian disambung kembali lewat id_baris dari annotation_key.csv di tahap B
    for_annot = sample[[COL_ID, C.COL_TEXT]].copy()
    for c in ANNOTATOR_COLS + [COL_FINAL]:
        for_annot[c] = ""
    key = sample[[COL_ID, COL_BAGIAN, COL_SUBBAGIAN, C.COL_SCORE, C.COL_LABEL, C.COL_VADER]]
    key.to_csv(C.ANNOTATION_KEY_CSV, index=False)
    print(f"Tersimpan: {C.ANNOTATION_KEY_CSV.relative_to(C.ROOT)}")

    path = C.ANNOTATION_SAMPLE_CSV
    if path.exists():
        existing = pd.read_csv(path, keep_default_na=False)
        if is_filled(existing):
            same = (len(existing) == len(for_annot)
                    and sorted(existing[COL_ID].astype(int)) == sorted(for_annot[COL_ID]))
            print(f"{path.relative_to(C.ROOT)} sudah berisi anotasi; TIDAK ditimpa. "
                  f"id_baris sama dengan sampel bangun ulang: {same}")
            if not same:
                sys.exit("Berhenti: id_baris berkas anotasi berbeda dengan sampel bangun ulang.")
            return
    for_annot.to_csv(path, index=False)
    print(f"Tersimpan: {path.relative_to(C.ROOT)}")


# ---------------------------------------------------------------------------
# Tahap B: kesepakatan anotasi
# ---------------------------------------------------------------------------
def normalize_labels(s, col):
    raw = s.astype(str).str.strip().str.lower()
    out = raw.map(C.ANNOT_LABEL_MAP)
    bad = raw[(raw != "") & out.isna()].unique()
    if len(bad):
        sys.exit(f"Berhenti: nilai tidak dikenal di kolom {col}: {list(bad)}. "
                 f"Pakai Positif, Netral, atau Negatif.")
    return out


def agreement_rows(pembanding, bagian, a, b):
    return (pembanding, bagian, len(a), round(float((a == b).mean() * 100), 4),
            round(float(cohen_kappa_score(a, b, labels=C.LABEL_ORDER)), 4))


def stage_b():
    path = C.ANNOTATION_SAMPLE_CSV
    ann = pd.read_csv(path, keep_default_na=False)
    if not is_filled(ann):
        print(f"\nTahap B dilewati: {path.relative_to(C.ROOT)} belum berisi anotasi "
              f"(kolom {COL_A1}, {COL_A2}, {COL_FINAL}).")
        return
    missing = [c for c in [COL_ID] + ANNOTATOR_COLS + [COL_FINAL] if c not in ann.columns]
    if missing:
        sys.exit(f"Berhenti: kolom {missing} tidak ada di {path.relative_to(C.ROOT)}.")
    a1 = normalize_labels(ann[COL_A1], COL_A1)
    a2 = normalize_labels(ann[COL_A2], COL_A2)
    fin = normalize_labels(ann[COL_FINAL], COL_FINAL)
    if a1.isna().any() or a2.isna().any():
        print(f"\nTahap B belum bisa dihitung: {int(a1.isna().sum())} sel {COL_A1} dan "
              f"{int(a2.isna().sum())} sel {COL_A2} masih kosong.")
        return
    # final kosong boleh hanya bila kedua anotator sama
    fin = fin.fillna(a1.where(a1 == a2))
    if fin.isna().any():
        print(f"\nTahap B belum bisa dihitung: {int(fin.isna().sum())} baris berbeda antar-anotator "
              f"belum punya kolom {COL_FINAL} hasil diskusi.")
        return

    key = pd.read_csv(C.ANNOTATION_KEY_CSV, keep_default_na=False)
    ann[COL_ID] = ann[COL_ID].astype(int)
    df = ann[[COL_ID]].assign(a1=a1, a2=a2, final=fin).merge(key, on=COL_ID, how="left",
                                                               validate="one_to_one")
    if df[C.COL_LABEL].isna().any():
        sys.exit("Berhenti: ada id_baris anotasi yang tidak ada di annotation_key.csv.")

    rows = []
    for bagian, part in (("acak", df[df[COL_BAGIAN] == "acak"]),
                         ("terarah", df[df[COL_BAGIAN] == "terarah"]),
                         ("semua", df)):
        rows.append(agreement_rows("anotator_1_vs_anotator_2", bagian, part["a1"], part["a2"]))
        rows.append(agreement_rows("final_vs_rating", bagian, part["final"], part[C.COL_LABEL]))
        rows.append(agreement_rows("final_vs_vader", bagian, part["final"], part[C.COL_VADER]))
    out = pd.DataFrame(rows, columns=["pembanding", "bagian", "n", "persen_sepakat", "cohen_kappa"])
    out.to_csv(C.AGREEMENT_KAPPA_CSV, index=False)
    print("\nKesepakatan anotasi:")
    print(out.to_string(index=False))
    print(f"Tersimpan: {C.AGREEMENT_KAPPA_CSV.relative_to(C.ROOT)}")

    # Kelas Netral pada bagian acak (estimasi tak bias): berapa ulasan ber-rating Netral yang
    # benar netral menurut teks, dan berapa ulasan netral menurut teks yang ber-rating Positif.
    acak = df[df[COL_BAGIAN] == "acak"]
    rating_netral = acak[acak[C.COL_LABEL] == "Neutral"]
    teks_netral = acak[acak["final"] == "Neutral"]
    neutral = pd.DataFrame([
        ("ulasan_rating_netral", len(rating_netral), int((rating_netral["final"] == "Neutral").sum()),
         "n dengan anotasi final Netral"),
        ("ulasan_teks_netral", len(teks_netral), int((teks_netral[C.COL_LABEL] == "Positive").sum()),
         "n dengan label rating Positif (bintang 4-5)"),
    ], columns=["kelompok_acak", "n", "jumlah", "arti_jumlah"])
    neutral.to_csv(C.NEUTRAL_CHECK_CSV, index=False)
    print("\nKelas Netral, bagian acak:")
    print(neutral.to_string(index=False))
    print(f"Tersimpan: {C.NEUTRAL_CHECK_CSV.relative_to(C.ROOT)}")


def main():
    C.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    vader = pd.read_csv(C.VADER_CSV, usecols=[C.COL_TEXT, C.COL_DATE, C.COL_VADER])
    clean = attach_vader(read_processed(C.CLEAN_CSV), vader)
    test = attach_vader(read_processed(C.SPLIT_TEST_CSV), vader)

    rating_vs_vader(clean)
    sample = build_sample(test)
    check_sample(sample, test)
    save_sample(sample)
    stage_b()


if __name__ == "__main__":
    main()
