# gov-app-sentiment-analysis
Analisis sentimen ulasan pengguna aplikasi mobileJKN dari dataset IGAR (Indonesian Government App Review), per versi rilis dan per waktu, beserta dasbor Streamlit (SentimJKN).

## Tujuan
- RQ1: memeriksa keselarasan label rating (`labelScoreBase`) dengan sentimen isi teks, dibandingkan dengan label VADER dan anotasi manual dua anotator.
- Membandingkan model teks klasik (TF-IDF + Logistic Regression, LinearSVC, Naive Bayes) dan ablasi penyeimbangan kelas.
- RQ2 dan RQ3: tren sentimen teks dan rating per versi aplikasi dan per tahun/kuartal, dengan uji antar-versi berurutan.
- Menyajikan hasil di dasbor yang hanya membaca keluaran skrip.

## Struktur
```
src/config.py          seed, jalur data, ambang, nama kolom (satu sumber parameter)
src/eda.py             statistik data mentah mobileJKN
src/preprocess.py      pembersihan teks dan split latih/uji berkelompok menurut teks bersih
src/label_check.py     rating vs VADER, sampel anotasi (tahap A), kappa anotasi (tahap B)
src/train_eval.py      perbandingan model, ablasi, model utama
src/version_trend.py   prediksi teks lintas lipat, syarat sah seri teks, tren dan uji per versi/tahun
app/streamlit_app.py   dasbor SentimJKN
data/raw/              dataset IGAR (tidak di-push)
data/processed/        data bersih, split, prediksi teks (tidak di-push)
models/                model utama .joblib (tidak di-push)
reports/               semua tabel dan gambar keluaran skrip
```

## Data
Dataset: Isnan, Mahmud; Pardamean, Bens (2025), "IGAR: Indonesian Government App Review Dataset", Mendeley Data, doi: 10.17632/7zryc6k76z.3 (tautan DOI: https://doi.org/10.17632/7zryc6k76z.3). Sitasi ini disalin dari README dataset; di sana tertulis "V2" padahal akhiran DOI ".3".

Data tidak disertakan di repo ini. Unduh dataset lalu letakkan foldernya sehingga berkas berikut ada:
```
data/raw/IGAR Indonesian Government App Review Dataset/Rating_labeled.csv
data/raw/IGAR Indonesian Government App Review Dataset/VADER_labeled.csv
```

Opsional (disediakan sendiri, tidak termasuk repo, dan tidak dipakai pada hasil di `reports/`):
- `data/raw/kamus_slang.csv`: kamus slang, CSV dua kolom (slang, baku) dengan header; dipakai hanya dengan `--normalize-slang`.
- `data/raw/stopwords_id.txt`: daftar stopword, satu kata per baris. Kata negasi (tidak, bukan, belum, tak, jangan, gak, ga, nggak, kurang) tidak pernah dibuang. Jika berkas tidak ada, stopword removal dilewati.

## Instalasi
Diuji dengan Python 3.13.
```
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Urutan menjalankan (dari akar repo)
```
.venv/bin/python src/eda.py
.venv/bin/python src/preprocess.py
.venv/bin/python src/label_check.py
.venv/bin/python src/train_eval.py
.venv/bin/python src/version_trend.py
```
Urutan ini wajib: tiap skrip membaca keluaran skrip sebelumnya. Semua parameter (seed 42, jalur, ambang, ukuran uji, jumlah lipat) ada di `src/config.py`. `train_eval.py` dan `version_trend.py` adalah langkah terlama (beberapa menit).

### Anotasi manual dan `label_check.py`
Anotasi dikerjakan manual oleh dua anggota tim, bukan oleh skrip:
1. Jalankan pertama `label_check.py` (tahap A) membuat `reports/annotation_sample.csv` (400 ulasan dari split uji, kolom anotator kosong, tanpa rating, VADER, maupun bagian) dan `reports/annotation_key.csv` (kunci bagian, rating, VADER).
2. Dua anotator mengisi `anotator_1` dan `anotator_2` secara independen (Positive, Neutral, Negative). Baris yang berbeda didiskusikan dan kolom `final` diisi; `final` boleh kosong bila kedua anotator sama. Berkas terisi disimpan di jalur yang sama.
3. Jalankan ulang `label_check.py`: tahap B menghitung kappa ke `reports/agreement_kappa.csv`. Berkas anotasi yang sudah terisi tidak ditimpa; skrip hanya memeriksa bahwa id barisnya sama dengan sampel yang dibangun ulang dan berhenti bila berbeda.

`annotation_sample.csv` dan `annotation_key.csv` tidak di-push (ada di `.gitignore`). Untuk mereproduksi tahap B dan `version_trend.py` (syarat sah seri teks memakai anotasi), salin `annotation_sample.csv` terisi milik tim ke `reports/` sebelum menjalankan `label_check.py`. Tanpa berkas itu, tahap A membuat sampel kosong dan tahap B dilewati.

## Letak keluaran
| Skrip | Keluaran |
|---|---|
| `eda.py` | `reports/eda_summary.csv`, `reports/label_distribution.png`, `reports/reviews_per_version.png` |
| `preprocess.py` | `data/processed/mobilejkn_clean.csv`, `split_train.csv`, `split_test.csv`; `reports/split_check.csv` |
| `label_check.py` | `reports/rating_vs_vader.csv`, `annotation_sample.csv`, `annotation_key.csv`, `agreement_kappa.csv` |
| `train_eval.py` | `reports/model_comparison.csv`, `per_class_metrics.csv`, `confusion_matrix.png`, `ablation.csv`; `models/tfidf_lr_balanced.joblib` |
| `version_trend.py` | `reports/trend_by_version.csv`, `trend_by_year.csv`, `trend_text_vs_rating.png`, `version_tests.csv`, `validity_check.csv`; `data/processed/mobilejkn_text_pred.csv` |

## Menjalankan aplikasi
Setelah kelima skrip selesai:
```
.venv/bin/streamlit run app/streamlit_app.py
```
Aplikasi hanya membaca `data/processed/` dan `reports/`; tidak melatih model dan tidak menampilkan identitas pengguna.

## Batas cakupan
- Hanya ulasan aplikasi mobileJKN dari dataset IGAR; tidak ada pengambilan data baru.
- Label latih model adalah label rating (`labelScoreBase`), bukan label teks. VADER adalah leksikon bahasa Inggris dan hanya menjadi pembanding.
- Stopword removal dan normalisasi slang tidak aktif pada hasil di `reports/` karena kamus tidak disediakan; ablasi slang dan IndoBERT tidak dikerjakan.
- Analisis aspek (F-08) dan uji kuantitatif kata kunci per versi (F-06) tidak dikerjakan.
- Baris tanpa `appVersion` tidak masuk analisis per versi (tetap masuk analisis per tahun dan kuartal). Ulasan bisa menyasar versi lama, dan urutan versi memakai urutan angka, bukan tanggal rilis.
- Hasil tren adalah asosiasi, bukan hubungan sebab akibat. Angka hasil hanya dibaca dari `reports/`.
