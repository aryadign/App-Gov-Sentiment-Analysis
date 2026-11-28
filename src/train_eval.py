"""Perbandingan model teks dan ablasi penyeimbangan kelas (bagian 4.2 artikel).

Model utama : TF-IDF (unigram + bigram) + Logistic Regression class_weight="balanced".
Pembanding  : TF-IDF + LinearSVC (class_weight="balanced"), TF-IDF + MultinomialNB,
              TF-IDF + ComplementNB. Baseline: kelas mayoritas.
IndoBERT    : BELUM DIKERJAKAN (opsional, lihat program.md bagian 4).

Pencegahan kebocoran:
- Data latih dan uji sudah dipisah oleh preprocess.py (berkelompok menurut clean_text).
- TF-IDF berada di dalam Pipeline, sehingga di-fit hanya pada bagian latih tiap lipat
  dan, untuk uji akhir, hanya pada split_train.csv.
- Validasi silang: StratifiedGroupKFold 5 lipat (grup = clean_text, seed tetap) pada data latih.
- Oversampling acak (ablasi) terjadi di dalam fit() langkah klasifikasi, yaitu sesudah TF-IDF
  di-fit pada bagian latih lipat; baris validasi dan baris uji tidak pernah di-oversample.

Uji antar model: paired t-test dan Cohen's d_z (rata-rata selisih / simpangan baku selisih)
pada Macro-F1 lima lipat. Lipat tidak independen (data latih antar lipat tumpang tindih),
sehingga p-value hanya indikatif.

Jalankan dari akar repo: .venv/bin/python src/train_eval.py
"""
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import ComplementNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

import config as C

CATATAN_UJI = ("paired t-test dan Cohen's d_z atas Macro-F1 5 lipat terhadap model acuan; "
               "lipat tidak independen (data latih antar lipat tumpang tindih) sehingga p-value "
               "hanya indikatif, bukan bukti signifikansi")


class RandomOversampleClassifier(BaseEstimator, ClassifierMixin):
    """Oversampling acak kelas minoritas sampai sama dengan kelas terbesar, lalu fit estimator.

    Dipasang sebagai langkah terakhir Pipeline (sesudah TF-IDF), sehingga hanya baris yang
    diberikan ke fit() (bagian latih) yang digandakan. predict() tidak mengubah data.
    """

    def __init__(self, estimator=None, random_state=None):
        self.estimator = estimator
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y)
        rng = np.random.RandomState(self.random_state)
        classes, counts = np.unique(y, return_counts=True)
        idx = [np.arange(len(y))]
        for cls, n in zip(classes, counts):
            if n < counts.max():
                idx.append(rng.choice(np.flatnonzero(y == cls), size=counts.max() - n, replace=True))
        idx = np.concatenate(idx)
        self.estimator_ = clone(self.estimator).fit(X[idx], y[idx])
        self.classes_ = self.estimator_.classes_
        self.n_resampled_ = len(idx)
        return self

    def predict(self, X):
        return self.estimator_.predict(X)


def tfidf():
    return TfidfVectorizer(ngram_range=C.TFIDF_NGRAM_RANGE, min_df=C.TFIDF_MIN_DF,
                           sublinear_tf=C.TFIDF_SUBLINEAR_TF)


def lr(class_weight):
    return LogisticRegression(class_weight=class_weight, max_iter=C.LR_MAX_ITER, random_state=C.SEED)


# nama -> (peran, deskripsi, pembuat estimator)
MODELS = {
    "baseline_majority": ("baseline", "Kelas mayoritas (DummyClassifier most_frequent)",
                          lambda: DummyClassifier(strategy="most_frequent")),
    C.MAIN_MODEL: ("utama", "TF-IDF uni+bigram + Logistic Regression class_weight=balanced",
                   lambda: Pipeline([("tfidf", tfidf()), ("clf", lr("balanced"))])),
    "tfidf_linearsvc_balanced": ("pembanding", "TF-IDF uni+bigram + LinearSVC class_weight=balanced",
                                 lambda: Pipeline([("tfidf", tfidf()), ("clf", LinearSVC(
                                     class_weight="balanced", max_iter=C.SVC_MAX_ITER,
                                     random_state=C.SEED))])),
    "tfidf_multinomialnb": ("pembanding", "TF-IDF uni+bigram + MultinomialNB (alpha=1.0)",
                            lambda: Pipeline([("tfidf", tfidf()), ("clf", MultinomialNB())])),
    "tfidf_complementnb": ("pembanding", "TF-IDF uni+bigram + ComplementNB (alpha=1.0)",
                           lambda: Pipeline([("tfidf", tfidf()), ("clf", ComplementNB())])),
}

ABLATION = {
    "baseline_majority": ("Kelas mayoritas", MODELS["baseline_majority"][2]),
    "lr_tanpa_penyeimbang": ("TF-IDF + LR tanpa class_weight dan tanpa oversampling",
                             lambda: Pipeline([("tfidf", tfidf()), ("clf", lr(None))])),
    C.MAIN_MODEL: ("TF-IDF + LR class_weight=balanced (model utama)", MODELS[C.MAIN_MODEL][2]),
    "lr_oversampling_acak": ("TF-IDF + LR tanpa class_weight + oversampling acak pada bagian latih",
                             lambda: Pipeline([("tfidf", tfidf()), ("clf", RandomOversampleClassifier(
                                 lr(None), random_state=C.SEED))])),
}


def metrics(y_true, y_pred):
    """Macro-F1, akurasi, dan presisi/recall/F1/support per kelas (urutan LABEL_ORDER)."""
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=C.LABEL_ORDER, zero_division=0)
    out = {"macro_f1": f1_score(y_true, y_pred, labels=C.LABEL_ORDER, average="macro", zero_division=0),
           "accuracy": accuracy_score(y_true, y_pred)}
    for i, cls in enumerate(C.LABEL_ORDER):
        out[f"precision_{cls}"], out[f"recall_{cls}"] = p[i], r[i]
        out[f"f1_{cls}"], out[f"support_{cls}"] = f[i], int(s[i])
    return out


def evaluate(make, X_tr, y_tr, X_te, y_te, folds):
    """Skor tiap lipat validasi silang, lalu fit pada seluruh data latih dan nilai pada uji."""
    cv = []
    for tr_idx, va_idx in folds:
        est = make().fit(X_tr[tr_idx], y_tr[tr_idx])
        cv.append(metrics(y_tr[va_idx], est.predict(X_tr[va_idx])))
    est = make().fit(X_tr, y_tr)
    y_pred = est.predict(X_te)
    return {"cv": pd.DataFrame(cv), "test": metrics(y_te, y_pred), "y_pred": y_pred, "estimator": est}


def paired_test(scores, ref):
    """Paired t-test dan Cohen's d_z (selisih = model - acuan)."""
    diff = np.asarray(scores) - np.asarray(ref)
    if np.allclose(diff, 0):
        return np.nan, np.nan, np.nan, 0.0
    t, p = stats.ttest_rel(scores, ref)
    return t, p, diff.mean() / diff.std(ddof=1), diff.mean()


def summary_row(name, res, ref_scores):
    """Satu baris ringkasan: rata-rata dan simpangan baku (ddof=1) lipat, skor uji, uji vs acuan."""
    cv, te = res["cv"], res["test"]
    row = {}
    for m in ["macro_f1", "accuracy"] + [f"recall_{c}" for c in C.LABEL_ORDER]:
        row[f"cv_{m}_mean"] = cv[m].mean()
        row[f"cv_{m}_sd"] = cv[m].std(ddof=1)
    for m in ["macro_f1", "accuracy"] + [f"recall_{c}" for c in C.LABEL_ORDER]:
        row[f"uji_{m}"] = te[m]
    for i, v in enumerate(cv["macro_f1"], start=1):
        row[f"cv_macro_f1_lipat{i}"] = v
    t, p, d, md = (np.nan,) * 4 if name == C.MAIN_MODEL else paired_test(cv["macro_f1"], ref_scores)
    row.update({"selisih_cv_macro_f1_vs_acuan": md, "t_stat_vs_acuan": t, "p_value_vs_acuan": p,
                "cohen_dz_vs_acuan": d})
    return row


def per_class_rows(name, res):
    rows = []
    cv, te = res["cv"], res["test"]
    for cls in C.LABEL_ORDER:
        for ev, get in [("cv_mean", lambda m: cv[m].mean()), ("cv_sd", lambda m: cv[m].std(ddof=1)),
                        ("uji", lambda m: te[m])]:
            rows.append({"model": name, "evaluasi": ev, "kelas": cls,
                         "precision": get(f"precision_{cls}"), "recall": get(f"recall_{cls}"),
                         "f1": get(f"f1_{cls}"), "support": get(f"support_{cls}")})
    return rows


def plot_confusion(y_true, y_pred, path):
    """Matriks kebingungan model utama pada data uji: jumlah dan persen per baris (label asli)."""
    cm = confusion_matrix(y_true, y_pred, labels=C.LABEL_ORDER)
    pct = cm / cm.sum(axis=1, keepdims=True) * 100
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax, mat, title, fmt in [(axes[0], cm, "Jumlah", "{:,.0f}"), (axes[1], pct, "Persen per label asli", "{:.1f}%")]:
        ax.imshow(mat, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        ax.set_xticks(range(3), C.LABEL_ORDER)
        ax.set_yticks(range(3), C.LABEL_ORDER)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Label (rating)")
        ax.set_title(title)
    fig.suptitle(f"Matriks kebingungan {C.MAIN_MODEL} pada data uji (n={len(y_true):,})")
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata={"Software": None})
    plt.close(fig)


def main():
    t0 = time.time()
    train = pd.read_csv(C.SPLIT_TRAIN_CSV, usecols=[C.COL_CLEAN, C.COL_LABEL], keep_default_na=False)
    test = pd.read_csv(C.SPLIT_TEST_CSV, usecols=[C.COL_CLEAN, C.COL_LABEL], keep_default_na=False)
    assert (train[C.COL_CLEAN].str.len() > 0).all() and (test[C.COL_CLEAN].str.len() > 0).all()
    assert not set(train[C.COL_CLEAN]) & set(test[C.COL_CLEAN]), "ada clean_text yang sama di latih dan uji"
    X_tr, y_tr = train[C.COL_CLEAN].to_numpy(), train[C.COL_LABEL].to_numpy()
    X_te, y_te = test[C.COL_CLEAN].to_numpy(), test[C.COL_LABEL].to_numpy()
    print(f"Latih {len(X_tr):,} baris, uji {len(X_te):,} baris")

    # Lipat dihitung sekali dan dipakai semua model, sehingga skor lipat berpasangan
    sgkf = StratifiedGroupKFold(n_splits=C.N_CV_FOLDS, shuffle=True, random_state=C.SEED)
    folds = list(sgkf.split(X_tr, y_tr, groups=X_tr))
    for tr_idx, va_idx in folds:
        assert not set(X_tr[tr_idx]) & set(X_tr[va_idx]), "grup bocor antar lipat"

    results = {}
    for name in list(MODELS) + [k for k in ABLATION if k not in MODELS]:
        make = MODELS[name][2] if name in MODELS else ABLATION[name][1]
        t1 = time.time()
        results[name] = evaluate(make, X_tr, y_tr, X_te, y_te, folds)
        print(f"{name}: CV Macro-F1 {results[name]['cv']['macro_f1'].mean():.4f}, "
              f"uji Macro-F1 {results[name]['test']['macro_f1']:.4f} ({time.time() - t1:.0f} dtk)")

    ref = results[C.MAIN_MODEL]["cv"]["macro_f1"]

    # Tabel perbandingan model
    rows, pc_rows = [], []
    for name, (role, desc, _) in MODELS.items():
        rows.append({"model": name, "peran": role, "deskripsi": desc, "model_acuan_uji": C.MAIN_MODEL,
                     **summary_row(name, results[name], ref), "catatan_uji": CATATAN_UJI})
        pc_rows += per_class_rows(name, results[name])
    rows.append({"model": "indobert", "peran": "pembanding opsional",
                 "deskripsi": "IndoBERT fine-tuning", "catatan_uji": "BELUM DIKERJAKAN"})
    pd.DataFrame(rows).to_csv(C.MODEL_COMPARISON_CSV, index=False)
    pd.DataFrame(pc_rows).to_csv(C.PER_CLASS_METRICS_CSV, index=False)

    # Ablasi penyeimbangan kelas (+ slang bila kamus tersedia)
    ab_rows = []
    for name, (desc, _) in ABLATION.items():
        ab_rows.append({"varian": name, "deskripsi": desc, "status": "dijalankan",
                        "model_acuan_uji": C.MAIN_MODEL, **summary_row(name, results[name], ref),
                        "catatan_uji": CATATAN_UJI})
    if C.SLANG_DICT_PATH.exists():
        from preprocess import load_slang_dict
        slang = load_slang_dict(C.SLANG_DICT_PATH)
        # Kamus tidak dipelajari dari data, jadi pemetaan pada latih dan uji tidak membocorkan label
        norm = np.vectorize(lambda t: " ".join(slang.get(w, w) for w in t.split()).strip(), otypes=[object])
        res = evaluate(MODELS[C.MAIN_MODEL][2], norm(X_tr), y_tr, norm(X_te), y_te, folds)
        ab_rows.append({"varian": "lr_balanced_slang", "status": "dijalankan",
                        "deskripsi": "Model utama + normalisasi slang (kamus_slang.csv) pada clean_text",
                        "model_acuan_uji": C.MAIN_MODEL, **summary_row("lr_balanced_slang", res, ref),
                        "catatan_uji": CATATAN_UJI})
    else:
        ab_rows.append({"varian": "lr_balanced_slang", "status": "dilewati",
                        "deskripsi": "Model utama + normalisasi slang",
                        "catatan_uji": f"dilewati: {C.SLANG_DICT_PATH.relative_to(C.ROOT)} tidak ada"})
    pd.DataFrame(ab_rows).to_csv(C.ABLATION_CSV, index=False)

    plot_confusion(y_te, results[C.MAIN_MODEL]["y_pred"], C.CONFUSION_MATRIX_PNG)

    C.MODELS_DIR.mkdir(exist_ok=True)
    model = results[C.MAIN_MODEL]["estimator"]
    # _stop_words_id hanya cache id() objek di memori (berbeda tiap proses, tidak memengaruhi
    # prediksi); dibuang agar berkas joblib identik byte demi byte antar-jalan
    vars(model.named_steps["tfidf"]).pop("_stop_words_id", None)
    joblib.dump(model, C.MAIN_MODEL_PATH)
    print(f"Model utama disimpan: {C.MAIN_MODEL_PATH.relative_to(C.ROOT)}")
    print(f"Selesai dalam {time.time() - t0:.0f} dtk")


if __name__ == "__main__":
    main()
