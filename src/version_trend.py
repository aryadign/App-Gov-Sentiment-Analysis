"""RQ2 dan RQ3: tren sentimen teks dan rating per versi dan per waktu (bagian 4.3 artikel).

Langkah:
1. Seri teks: prediksi model utama (TF-IDF uni+bigram + LR class_weight=balanced, pembuat
   estimator diambil dari train_eval.MODELS agar konfigurasinya sama) lewat prediksi lintas
   lipat: StratifiedGroupKFold N_CV_FOLDS lipat (grup = clean_text, seed tetap) pada SELURUH
   baris bertek bermakna. Tiap baris diprediksi oleh model yang dilatih pada lipat lain, dan
   teks bersih yang sama tidak pernah ada di lipat latih dan lipat prediksi sekaligus.
   Seri rating: labelScoreBase (kolom label).
2. Syarat sah seri teks (uji): pada 400 baris sampel anotasi, Cohen's kappa model vs anotasi
   akhir harus lebih tinggi daripada rating vs anotasi akhir. Kriteria resmi dibaca dari bagian
   ACAK (estimasi tak bias); bagian terarah dan semua dilaporkan sebagai pelengkap. Selisih
   kappa diberi interval bootstrap berpasangan. Status tiga tingkat (bagian acak) ditulis di
   semua keluaran: "TERPENUHI" bila batas bawah CI selisih > 0; "TERPENUHI SECARA TITIK SAJA,
   KEUNGGULAN TIDAK TERBUKTI (...)" bila selisih titik > 0 tetapi CI mencakup 0; "TIDAK
   TERPENUHI" bila selisih titik <= 0. Skrip tetap jalan di ketiga tingkat.
   Prediksi lintas lipat per baris disimpan ke data/processed/mobilejkn_text_pred.csv
   (id_baris, pred_teks) untuk aplikasi.
3. Satuan versi: versi dengan ulasan bertek < AMBANG_MINIMAL digabung per versi mayor. Baris
   appVersion kosong tidak masuk analisis versi, tetapi masuk analisis tahun dan kuartal.
   Proporsi tiap kelas dengan interval Wilson.
4. Uji antar-versi berurutan pada proporsi Negatif (uji z dua proporsi, setara chi-square 2x2),
   koreksi Holm per seri, ukuran efek Cohen's h dan selisih proporsi. Ditambah satu uji
   chi-square omnibus per seri (versi x Negatif/bukan). Satuan yang tetap di bawah ambang
   setelah digabung tidak diuji.
5. Gambar teks vs rating per versi dan per tahun.

Keputusan bawaan [DEFAULT] di skrip ini:
- Kedua seri dihitung pada baris yang sama (baris bertek bermakna), agar teks dan rating
  sebanding. Baris tanpa teks bermakna hanya punya rating dan tidak dipakai di sini.
- Urutan versi = urutan angka per bagian (1.9 < 1.10 < 1.11); diperiksa terhadap tanggal
  median ulasan per versi (kolom tanggal_median di trend_by_version.csv).
- Grup gabungan ditempatkan pada urutan anggota terkecilnya.

Jalankan dari akar repo: .venv/bin/python src/version_trend.py
"""
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

import config as C
from label_check import COL_BAGIAN, COL_FINAL, COL_ID, normalize_labels, read_processed
from preprocess import group_key
from train_eval import MODELS

COL_PRED = "pred_teks"
SERIES = {"teks": COL_PRED, "rating": C.COL_LABEL}
PENANDA_GAGAL = "TIDAK TERPENUHI"
PENANDA_TITIK = "TERPENUHI SECARA TITIK SAJA, KEUNGGULAN TIDAK TERBUKTI"
PENANDA_LOLOS = "TERPENUHI"


# ---------------------------------------------------------------------------
# 1. Prediksi lintas lipat berkelompok
# ---------------------------------------------------------------------------
def cross_val_predictions(df):
    """Prediksi model utama untuk tiap baris dari model yang tidak melihat teks bersihnya."""
    X = df[C.COL_CLEAN].to_numpy()
    y = df[C.COL_LABEL].to_numpy()
    groups = group_key(df).to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=C.SEED)
    pred = np.empty(len(df), dtype=object)
    fold = np.full(len(df), -1)
    make = MODELS[C.MAIN_MODEL][2]
    for k, (tr, te) in enumerate(sgkf.split(X, y, groups=groups)):
        assert not set(groups[tr]) & set(groups[te]), "grup bocor antara lipat latih dan prediksi"
        t1 = time.time()
        pred[te] = make().fit(X[tr], y[tr]).predict(X[te])
        fold[te] = k
        print(f"  lipat {k + 1}/{C.N_CV_FOLDS}: latih {len(tr):,}, prediksi {len(te):,} "
              f"({time.time() - t1:.0f} dtk)")
    assert (fold >= 0).all(), "ada baris tanpa prediksi"
    return pred, fold


# ---------------------------------------------------------------------------
# 2. Syarat sah seri teks
# ---------------------------------------------------------------------------
def load_annotation(df):
    """Label akhir anotasi (final kosong = kedua anotator sepakat = anotator_1)."""
    ann = pd.read_csv(C.ANNOTATION_SAMPLE_CSV, keep_default_na=False)
    a1 = normalize_labels(ann["anotator_1"], "anotator_1")
    a2 = normalize_labels(ann["anotator_2"], "anotator_2")
    fin = normalize_labels(ann[COL_FINAL], COL_FINAL)
    fin = fin.fillna(a1.where(a1 == a2))
    if fin.isna().any() or a1.isna().any() or a2.isna().any():
        raise ValueError("Anotasi belum lengkap: ada baris tanpa label akhir.")
    key = pd.read_csv(C.ANNOTATION_KEY_CSV, keep_default_na=False)
    out = pd.DataFrame({COL_ID: ann[COL_ID].astype(int), "anotasi": fin})
    out = out.merge(key[[COL_ID, COL_BAGIAN]], on=COL_ID, how="left", validate="one_to_one")
    out = out.merge(df[[COL_ID, C.COL_LABEL, COL_PRED]], on=COL_ID, how="left", validate="one_to_one")
    if out[[COL_BAGIAN, C.COL_LABEL, COL_PRED]].isna().any().any():
        raise ValueError("Ada id_baris anotasi yang tidak ada di kunci atau di baris bertek.")
    return out


def kappa(a, b):
    return cohen_kappa_score(a, b, labels=C.LABEL_ORDER)


def bootstrap_kappa_diff(part, rng):
    """Selisih kappa (model - rating) vs anotasi pada sampel ulang berpasangan."""
    ann, mod, rat = (part[c].to_numpy() for c in ("anotasi", COL_PRED, C.COL_LABEL))
    n = len(part)
    diffs = np.empty(C.N_BOOTSTRAP)
    for i in range(C.N_BOOTSTRAP):
        idx = rng.integers(0, n, n)
        diffs[i] = kappa(ann[idx], mod[idx]) - kappa(ann[idx], rat[idx])
    a = (1 - C.CI_LEVEL) / 2
    return np.quantile(diffs, a), np.quantile(diffs, 1 - a), float((diffs <= 0).mean())


def validity_check(ann, df):
    rng = np.random.default_rng(C.SEED)
    rows = []
    status = None
    for bagian in ("acak", "terarah", "semua"):
        part = ann if bagian == "semua" else ann[ann[COL_BAGIAN] == bagian]
        res = {}
        for nama, col in (("model_vs_anotasi", COL_PRED), ("rating_vs_anotasi", C.COL_LABEL)):
            res[nama] = kappa(part["anotasi"], part[col])
            rec = {c: float(((part[col] == c) & (part["anotasi"] == c)).sum() / max((part["anotasi"] == c).sum(), 1))
                   for c in C.LABEL_ORDER}
            rows.append({"pembanding": nama, "bagian": bagian, "n": len(part),
                         "persen_sepakat": round(float((part["anotasi"] == part[col]).mean() * 100), 4),
                         "cohen_kappa": round(float(res[nama]), 4),
                         "macro_f1_terhadap_anotasi": round(float(f1_score(
                             part["anotasi"], part[col], labels=C.LABEL_ORDER, average="macro",
                             zero_division=0)), 4),
                         **{f"recall_{c}_terhadap_anotasi": round(rec[c], 4) for c in C.LABEL_ORDER},
                         "n_anotasi_per_kelas": "; ".join(
                             f"{c}={int((part['anotasi'] == c).sum())}" for c in C.LABEL_ORDER)})
        lo, hi, p_le0 = bootstrap_kappa_diff(part, rng)
        diff = res["model_vs_anotasi"] - res["rating_vs_anotasi"]
        lolos = diff > 0
        if bagian == "acak":
            # Tiga tingkat dari bagian acak: CI selisih > 0; hanya titik > 0; titik <= 0
            if lo > 0:
                status = PENANDA_LOLOS
            elif lolos:
                status = (f"{PENANDA_TITIK} (CI selisih {lo:.3f} s.d. {hi:.3f} mencakup 0)")
            else:
                status = PENANDA_GAGAL
        rows.append({"pembanding": "selisih_kappa_model_minus_rating", "bagian": bagian, "n": len(part),
                     "cohen_kappa": round(float(diff), 4),
                     "selisih_ci_bawah_bootstrap": round(float(lo), 4),
                     "selisih_ci_atas_bootstrap": round(float(hi), 4),
                     "proporsi_bootstrap_selisih_le_0": round(p_le0, 4),
                     "model_lebih_tinggi": bool(lolos),
                     "peran": ("KRITERIA RESMI (estimasi tak bias)" if bagian == "acak"
                               else "pelengkap, bukan estimasi populasi")})
    # Pembanding pada seluruh baris bertek: model (lintas lipat) vs rating
    rows.append({"pembanding": "model_vs_rating", "bagian": "seluruh_baris_bertek", "n": len(df),
                 "persen_sepakat": round(float((df[COL_PRED] == df[C.COL_LABEL]).mean() * 100), 4),
                 "cohen_kappa": round(float(kappa(df[C.COL_LABEL], df[COL_PRED])), 4),
                 "macro_f1_terhadap_anotasi": np.nan,
                 "peran": "informasi: model dilatih pada label rating, bukan uji syarat"})
    out = pd.DataFrame(rows)
    out.insert(0, "status_syarat_sah", status)
    out["catatan"] = (f"prediksi model dari {C.N_CV_FOLDS} lipat StratifiedGroupKFold berkelompok clean_text "
                      f"pada seluruh baris bertek; bootstrap berpasangan {C.N_BOOTSTRAP} ulangan, "
                      f"seed {C.SEED}, interval persentil {int(C.CI_LEVEL * 100)}%; label akhir anotasi: "
                      f"kolom final, atau anotator_1 bila final kosong dan kedua anotator sama")
    return out, status


# ---------------------------------------------------------------------------
# 3. Tren per versi dan per waktu
# ---------------------------------------------------------------------------
def version_key(v):
    return tuple(int(x) for x in str(v).split("."))


def version_units(df):
    """Peta versi -> satuan analisis (versi < AMBANG_MINIMAL digabung per versi mayor)."""
    counts = df[C.COL_VERSION].value_counts()
    unit = {}
    for v, n in counts.items():
        unit[v] = v if n >= C.AMBANG_MINIMAL else f"{version_key(v)[0]}.x gabungan (<{C.AMBANG_MINIMAL})"
    members = {}
    for v, u in unit.items():
        members.setdefault(u, []).append(v)
    order = sorted(members, key=lambda u: min(version_key(v) for v in members[u]))
    members = {u: sorted(members[u], key=version_key) for u in order}
    return unit, members


def wilson(k, n):
    if n == 0:
        return np.nan, np.nan
    z = stats.norm.ppf(1 - (1 - C.CI_LEVEL) / 2)
    p = k / n
    den = 1 + z ** 2 / n
    mid = (p + z ** 2 / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return mid - half, mid + half


def class_columns(part):
    row = {}
    for seri, col in SERIES.items():
        for c in C.LABEL_ORDER:
            k, n = int((part[col] == c).sum()), len(part)
            lo, hi = wilson(k, n)
            row[f"{seri}_n_{c}"] = k
            row[f"{seri}_prop_{c}"] = k / n if n else np.nan
            row[f"{seri}_ci_bawah_{c}"] = lo
            row[f"{seri}_ci_atas_{c}"] = hi
    return row


def trend_by_version(dv, members):
    rows = []
    for i, (u, vs) in enumerate(members.items(), start=1):
        part = dv[dv["unit_versi"] == u]
        n = len(part)
        rows.append({"urutan": i, "unit_versi": u, "anggota_versi": "; ".join(vs),
                     "digabung": len(vs) > 1 or u not in vs, "n_ulasan": n,
                     "di_bawah_ambang": n < C.AMBANG_MINIMAL, "n_kecil": n < C.VERSI_N_KECIL,
                     "tanggal_awal": part["_tgl"].min().strftime("%Y-%m-%d"),
                     "tanggal_median": part["_tgl"].median().strftime("%Y-%m-%d"),
                     "tanggal_akhir": part["_tgl"].max().strftime("%Y-%m-%d"),
                     **class_columns(part)})
    return pd.DataFrame(rows)


def trend_by_period(df):
    rows = []
    for jenis, key in (("tahun", df["_tgl"].dt.year.astype(str)),
                       ("kuartal", df["_tgl"].dt.year.astype(str) + "Q" + df["_tgl"].dt.quarter.astype(str))):
        for per, part in df.groupby(key, sort=True):
            rows.append({"jenis_periode": jenis, "periode": per, "n_ulasan": len(part),
                         "n_tanpa_appVersion": int(part[C.COL_VERSION].isna().sum()),
                         "n_kecil": len(part) < C.VERSI_N_KECIL, **class_columns(part)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 4. Uji antar-versi berurutan
# ---------------------------------------------------------------------------
def holm(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def two_prop_test(k1, n1, k2, n2):
    """Uji z dua proporsi (pooled, dua sisi); z^2 = chi-square 2x2 tanpa koreksi kontinuitas."""
    p1, p2 = k1 / n1, k2 / n2
    pp = (k1 + k2) / (n1 + n2)
    se0 = np.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    z = (p2 - p1) / se0 if se0 > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    zc = stats.norm.ppf(1 - (1 - C.CI_LEVEL) / 2)
    h = 2 * np.arcsin(np.sqrt(p2)) - 2 * np.arcsin(np.sqrt(p1))
    return p1, p2, p2 - p1, p2 - p1 - zc * se, p2 - p1 + zc * se, z, z ** 2, p, h


def version_tests(tv):
    units = tv[~tv["di_bawah_ambang"]].reset_index(drop=True)
    rows = []
    for seri in SERIES:
        k = units[f"{seri}_n_Negative"].to_numpy()
        n = units["n_ulasan"].to_numpy()
        pair_rows = []
        for i in range(1, len(units)):
            p1, p2, d, lo, hi, z, chi2, p, h = two_prop_test(k[i - 1], n[i - 1], k[i], n[i])
            pair_rows.append({"seri": seri, "uji": "dua_proporsi_berurutan",
                              "versi_sebelum": units.loc[i - 1, "unit_versi"],
                              "versi_sesudah": units.loc[i, "unit_versi"],
                              "n_sebelum": int(n[i - 1]), "n_sesudah": int(n[i]),
                              "prop_neg_sebelum": p1, "prop_neg_sesudah": p2,
                              "selisih_prop_neg": d, "selisih_ci_bawah": lo, "selisih_ci_atas": hi,
                              "z": z, "chi2_df1": chi2, "p_value": p, "cohen_h": h})
        adj = holm([r["p_value"] for r in pair_rows])
        for r, a in zip(pair_rows, adj):
            r["p_holm"] = a
            r["signifikan_holm"] = bool(a < C.ALPHA)
            r["n_kecil_terlibat"] = bool(min(r["n_sebelum"], r["n_sesudah"]) < C.VERSI_N_KECIL)
        rows += pair_rows
        table = np.column_stack([k, n - k])
        chi2, p, dof, _ = stats.chi2_contingency(table, correction=False)
        rows.append({"seri": seri, "uji": "chi2_omnibus_semua_versi", "n_sebelum": int(n.sum()),
                     "chi2_df1": np.nan, "chi2_omnibus": chi2, "df_omnibus": int(dof), "p_value": p,
                     "cramers_v": float(np.sqrt(chi2 / n.sum())),
                     "catatan_uji": f"{len(units)} satuan versi x (Negatif, bukan Negatif)"})
    out = pd.DataFrame(rows)
    out["alpha"] = C.ALPHA
    out["jumlah_pasangan_per_seri"] = len(units) - 1
    return out


# ---------------------------------------------------------------------------
# 5. Gambar
# ---------------------------------------------------------------------------
def plot(tv, ty, status, warning, path):
    colors = {"teks": "#1f77b4", "rating": "#d62728"}
    fig, axes = plt.subplots(2, 2, figsize=(16, 10), gridspec_kw={"width_ratios": [3, 1]})
    for row, cls, nama in ((0, "Negative", "Negatif"), (1, "Positive", "Positif")):
        ax = axes[row, 0]
        x = np.arange(len(tv))
        small = tv["n_kecil"].to_numpy()
        for seri, col in colors.items():
            p = tv[f"{seri}_prop_{cls}"].to_numpy()
            ax.fill_between(x, tv[f"{seri}_ci_bawah_{cls}"], tv[f"{seri}_ci_atas_{cls}"],
                            color=col, alpha=0.15, linewidth=0)
            ax.plot(x, p, color=col, linewidth=1.2, label=f"seri {seri}")
            ax.scatter(x[~small], p[~small], color=col, s=18, zorder=3)
            ax.scatter(x[small], p[small], facecolors="white", edgecolors=col, s=40, zorder=3,
                       linewidths=1.3)
        ax.set_xticks(x, tv["unit_versi"], rotation=90, fontsize=7)
        for lab, sm in zip(ax.get_xticklabels(), small):
            if sm:
                lab.set_color("grey")
        ax.set_ylabel(f"Proporsi {nama}")
        ax.set_title(f"Proporsi {nama} per versi (titik kosong dan label abu-abu: n < {C.VERSI_N_KECIL})")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(loc="upper left", fontsize=8)

        ax = axes[row, 1]
        yr = ty[ty["jenis_periode"] == "tahun"].reset_index(drop=True)
        x = np.arange(len(yr))
        for seri, col in colors.items():
            ax.errorbar(x, yr[f"{seri}_prop_{cls}"],
                        yerr=[yr[f"{seri}_prop_{cls}"] - yr[f"{seri}_ci_bawah_{cls}"],
                              yr[f"{seri}_ci_atas_{cls}"] - yr[f"{seri}_prop_{cls}"]],
                        color=col, marker="o", markersize=4, capsize=3, label=f"seri {seri}")
        ax.set_xticks(x, [f"{p}\n(n={n:,})" for p, n in zip(yr["periode"], yr["n_ulasan"])], fontsize=7)
        ax.set_title(f"Proporsi {nama} per tahun")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Sentimen teks (prediksi lintas lipat {C.MAIN_MODEL}) vs rating; "
                 f"interval Wilson {int(C.CI_LEVEL * 100)}%.\nValiditas seri teks: {status}", fontsize=11)
    fig.text(0.01, 0.005, warning, fontsize=7, wrap=True, va="bottom")
    fig.tight_layout(rect=(0, 0.06, 1, 0.94))
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)


# ---------------------------------------------------------------------------
def warning_text(pct_missing, recall_neutral):
    return ("PERINGATAN: (1) ulasan sering menyasar versi lama, jadi appVersion pada ulasan belum tentu "
            "versi yang dinilai; (2) appVersion kosong pada "
            f"{pct_missing:.2f}% baris data bersih, baris ini dikecualikan dari analisis versi tetapi "
            "tetap ada di analisis tahun dan kuartal; (3) hasil adalah asosiasi, bukan sebab; "
            f"(4) recall Netral model utama pada data uji hanya {recall_neutral:.2f}, sehingga proporsi "
            "Netral seri teks tidak boleh diklaim kuat; uji antar-versi hanya pada proporsi Negatif.")


def main():
    t0 = time.time()
    clean = read_processed(C.CLEAN_CSV)
    pct_missing = clean[C.COL_VERSION].isna().mean() * 100
    df = clean[~clean[C.COL_TEXT_EMPTY]].reset_index(drop=True)
    assert (df[C.COL_CLEAN].str.len() > 0).all()
    df["_tgl"] = pd.to_datetime(df[C.COL_DATE])
    print(f"Baris data bersih {len(clean):,}; baris bertek {len(df):,}; "
          f"appVersion kosong {clean[C.COL_VERSION].isna().sum():,} ({pct_missing:.2f}%) di data bersih, "
          f"{df[C.COL_VERSION].isna().sum():,} di baris bertek")

    pcm = pd.read_csv(C.PER_CLASS_METRICS_CSV)
    recall_neutral = float(pcm[(pcm["model"] == C.MAIN_MODEL) & (pcm["evaluasi"] == "uji")
                               & (pcm["kelas"] == "Neutral")]["recall"].iloc[0])
    warning = warning_text(pct_missing, recall_neutral)

    print("Prediksi lintas lipat berkelompok:")
    df[COL_PRED], df["_lipat"] = cross_val_predictions(df)
    # Prediksi lintas lipat per baris bertek untuk aplikasi (tugas 07)
    df[[COL_ID, COL_PRED]].to_csv(C.TEXT_PRED_CSV, index=False)

    # 2. Syarat sah
    ann = load_annotation(df)
    vc, status = validity_check(ann, df)
    vc["peringatan"] = warning
    vc.to_csv(C.VALIDITY_CHECK_CSV, index=False)
    print(f"\nSyarat sah seri teks: {status}")
    print(vc[["pembanding", "bagian", "n", "persen_sepakat", "cohen_kappa"]].to_string(index=False))

    # 3. Tren
    dv = df[df[C.COL_VERSION].notna()].copy()
    unit, members = version_units(dv)
    dv["unit_versi"] = dv[C.COL_VERSION].map(unit)
    tv = trend_by_version(dv, members)
    ty = trend_by_period(df)
    for t in (tv, ty):
        t["status_syarat_sah"] = status
        t["peringatan"] = warning
    tv.to_csv(C.TREND_BY_VERSION_CSV, index=False)
    ty.to_csv(C.TREND_BY_YEAR_CSV, index=False)
    print(f"\nVersi asli {dv[C.COL_VERSION].nunique()}, satuan versi setelah gabung {len(tv)}, "
          f"satuan di bawah ambang setelah gabung {int(tv['di_bawah_ambang'].sum())}, "
          f"baris berversi {len(dv):,}")
    print(tv[tv["digabung"]][["unit_versi", "anggota_versi", "n_ulasan"]].to_string(index=False))
    med = pd.to_datetime(tv["tanggal_median"])
    print(f"Pasangan versi berurutan dengan tanggal median menurun: {int((med.diff().dt.days < 0).sum())}")

    # 4. Uji
    vt = version_tests(tv)
    vt["status_syarat_sah"] = status
    vt["peringatan"] = warning
    vt.to_csv(C.VERSION_TESTS_CSV, index=False)
    pairs = vt[vt["uji"] == "dua_proporsi_berurutan"]
    for seri, g in pairs.groupby("seri"):
        print(f"Seri {seri}: {int(g['signifikan_holm'].sum())} dari {len(g)} pasangan signifikan setelah Holm")

    # 5. Gambar
    plot(tv, ty, status, warning, C.TREND_PLOT_PNG)
    for p in (C.VALIDITY_CHECK_CSV, C.TREND_BY_VERSION_CSV, C.TREND_BY_YEAR_CSV, C.VERSION_TESTS_CSV,
              C.TREND_PLOT_PNG, C.TEXT_PRED_CSV):
        print(f"Tersimpan: {p.relative_to(C.ROOT)}")
    print(f"Selesai dalam {time.time() - t0:.0f} dtk")


if __name__ == "__main__":
    main()
