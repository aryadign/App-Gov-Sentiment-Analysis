"""Parameter bersama untuk semua skrip di src/ (seed, jalur, nama kolom, ambang)."""
from pathlib import Path

# Seed tetap untuk semua proses acak
SEED = 42

# Akar repo dihitung dari lokasi berkas ini (src/config.py -> akar repo)
ROOT = Path(__file__).resolve().parent.parent

# Jalur data mentah (tidak di-push, lihat README)
RAW_DIR = ROOT / "data" / "raw" / "IGAR Indonesian Government App Review Dataset"
RATING_CSV = RAW_DIR / "Rating_labeled.csv"
VADER_CSV = RAW_DIR / "VADER_labeled.csv"

# Berkas kamus yang disediakan pengguna (opsional, tidak dibuat oleh kode ini)
# Format kamus slang: CSV dua kolom (slang, baku) dengan baris header.
SLANG_DICT_PATH = ROOT / "data" / "raw" / "kamus_slang.csv"
# Format stopword: teks, satu kata per baris.
STOPWORD_PATH = ROOT / "data" / "raw" / "stopwords_id.txt"

# Jalur keluaran
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_CSV = PROCESSED_DIR / "mobilejkn_clean.csv"
SPLIT_TRAIN_CSV = PROCESSED_DIR / "split_train.csv"
SPLIT_TEST_CSV = PROCESSED_DIR / "split_test.csv"
REPORTS_DIR = ROOT / "reports"
EDA_SUMMARY_CSV = REPORTS_DIR / "eda_summary.csv"
SPLIT_CHECK_CSV = REPORTS_DIR / "split_check.csv"
LABEL_DIST_PNG = REPORTS_DIR / "label_distribution.png"
REVIEWS_PER_VERSION_PNG = REPORTS_DIR / "reviews_per_version.png"

# Nama kolom pada CSV mentah
COL_APP = "app"
COL_TEXT = "content"
COL_SCORE = "score"
COL_DATE = "at"
COL_VERSION = "appVersion"
COL_LABEL_RAW = "labelScoreBase"
COL_VADER = "vader_label"

# Kolom tambahan yang dibuat preprocess.py
COL_CLEAN = "clean_text"
COL_LABEL = "label"
COL_TEXT_EMPTY = "text_empty"  # True bila clean_text kosong; baris ini tidak masuk split

# Aplikasi yang dianalisis
TARGET_APP = "mobileJKN"

# Definisi duplikat: baris dengan content, at, dan score yang sama (lihat eda.py)
DUP_SUBSET = [COL_TEXT, COL_DATE, COL_SCORE]

# Peta rating -> label 3 kelas
RATING_TO_LABEL = {1: "Negative", 2: "Negative", 3: "Neutral", 4: "Positive", 5: "Positive"}
LABEL_ORDER = ["Negative", "Neutral", "Positive"]

# Versi dengan ulasan kurang dari ambang ini digabung pada analisis versi
AMBANG_MINIMAL = 30

# Proporsi data uji pada split berstrata
TEST_SIZE = 0.2
# Split berkelompok: jumlah lipat StratifiedGroupKFold; satu lipat = data uji (1/5 = TEST_SIZE)
N_SPLIT_FOLDS = round(1 / TEST_SIZE)

# Kata negasi yang tidak boleh dibuang saat stopword removal
NEGATION_WORDS = {"tidak", "bukan", "belum", "tak", "jangan", "gak", "ga", "nggak", "kurang"}

# --- label_check ---
# Keluaran RQ1 (label_check.py)
RATING_VS_VADER_CSV = REPORTS_DIR / "rating_vs_vader.csv"
# Berkas untuk anotator (tanpa rating dan VADER); versi terisi ditaruh kembali di jalur yang sama
ANNOTATION_SAMPLE_CSV = REPORTS_DIR / "annotation_sample.csv"
# Kunci rating dan VADER untuk sampel (tidak dibagikan ke anotator, tidak di-push)
ANNOTATION_KEY_CSV = REPORTS_DIR / "annotation_key.csv"
AGREEMENT_KAPPA_CSV = REPORTS_DIR / "agreement_kappa.csv"
# Pemeriksaan kelas Netral pada bagian acak: rating Netral vs anotasi, dan teks Netral vs rating
NEUTRAL_CHECK_CSV = REPORTS_DIR / "neutral_check.csv"
# Sampel anotasi [DEFAULT] 400 ulasan dari split uji: 200 acak berstrata + 200 terarah
ANNOT_N_ACAK = 200
# Alokasi bagian terarah: rating 3; rating 4-5 dengan VADER bukan positive; rating 1-2 dengan VADER bukan negative
ANNOT_TERARAH_KUOTA = {"rating_3": 100, "rating_4_5_beda_vader": 50, "rating_1_2_beda_vader": 50}
# Label yang diterima dari anotator (huruf besar/kecil diabaikan) -> label internal
ANNOT_LABEL_MAP = {"positif": "Positive", "netral": "Neutral", "negatif": "Negative",
                   "positive": "Positive", "neutral": "Neutral", "negative": "Negative"}

# --- train_eval ---
# Jumlah lipat validasi silang (StratifiedGroupKFold, grup = clean_text) pada data latih
N_CV_FOLDS = 5
# TF-IDF unigram + bigram; min_df=2 membuang n-gram yang hanya muncul di satu dokumen latih
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
TFIDF_SUBLINEAR_TF = True
# Batas iterasi solver Logistic Regression dan LinearSVC
LR_MAX_ITER = 2000
SVC_MAX_ITER = 5000
# Nama model utama (kunci di train_eval.py)
MAIN_MODEL = "tfidf_lr_balanced"
MODELS_DIR = ROOT / "models"
MAIN_MODEL_PATH = MODELS_DIR / "tfidf_lr_balanced.joblib"
MODEL_COMPARISON_CSV = REPORTS_DIR / "model_comparison.csv"
PER_CLASS_METRICS_CSV = REPORTS_DIR / "per_class_metrics.csv"
CONFUSION_MATRIX_PNG = REPORTS_DIR / "confusion_matrix.png"
ABLATION_CSV = REPORTS_DIR / "ablation.csv"

# --- version_trend ---
# Keluaran RQ2 dan RQ3 (version_trend.py)
VALIDITY_CHECK_CSV = REPORTS_DIR / "validity_check.csv"
TREND_BY_VERSION_CSV = REPORTS_DIR / "trend_by_version.csv"
TREND_BY_YEAR_CSV = REPORTS_DIR / "trend_by_year.csv"
VERSION_TESTS_CSV = REPORTS_DIR / "version_tests.csv"
TREND_PLOT_PNG = REPORTS_DIR / "trend_text_vs_rating.png"
# Tingkat kepercayaan interval Wilson dan batas signifikansi setelah koreksi Holm
CI_LEVEL = 0.95
ALPHA = 0.05
# Jumlah ulangan bootstrap berpasangan untuk selisih kappa pada sampel anotasi
N_BOOTSTRAP = 2000
# [DEFAULT] Versi dengan ulasan bertek di bawah angka ini ditandai "n kecil" pada gambar dan tabel
VERSI_N_KECIL = 100
# Prediksi lintas lipat per baris bertek (id_baris, pred_teks) untuk aplikasi; tidak di-push
TEXT_PRED_CSV = PROCESSED_DIR / "mobilejkn_text_pred.csv"
