# Laporan Akhir: Multiclass Topic Classification for News Articles (AG News)

## 1. Ringkasan Hasil

Proyek ini mengklasifikasikan artikel berita berbahasa Inggris ke dalam empat kelas topik: **World** (`0`), **Sports** (`1`), **Business** (`2`), dan **Sci/Tech** (`3`). Seluruh pipeline (`prepare`, `train`, `evaluate`, `visualize`, `predict`) serta antarmuka interaktif Streamlit dijalankan secara reproduktif dari direktori proyek menggunakan Python `3.12.10` pada CPU (`seed = 42`, `split_id = 671603f4da42f9c2`).

- **Model Terpilih:** `linearsvc_word_1_2_char_wb_3_5_C1.0` (`LinearSVC` dengan `C = 1.0`, gabungan TF-IDF kata `(1, 2)` + char-wb `(3, 5)`, total kosakata `390,910` fitur).
- **Performa Uji Akhir (`split: test`, `N = 7,600`):**
  - **Selected Model (`LinearSVC`):** Macro-F1 = **0.9296**, Accuracy = **0.9297**.
  - **Baseline (`MultinomialNB`, `word_1_2`, `alpha=1.0`):** Macro-F1 = **0.9014**, Accuracy = **0.9017**.
  - **Selisih atas Baseline:** **+0.0282** Macro-F1 (`+0.0280` Accuracy).
- **Temuan Terpenting:**
  1. Penambahan fitur n-gram karakter `char_wb (3, 5)` di atas kata `(1, 2)` meningkatkan Macro-F1 validasi dari `0.9258` (`LinearSVC` word-only terbaik) menjadi `0.9290`, dengan peningkatan terbesar pada topik yang beririsan secara leksikal (`Business` +0.0405 F1 dan `Sci/Tech` +0.0315 F1 pada `test`).
  2. `Sports` adalah topik paling mudah dipisahkan (`F1 = 0.9760`, recall `98.6%`), sedangkan pasangan yang paling sering tertukar adalah **`Business <-> Sci/Tech`** (`237` dari `534` total kesalahan `test`, atau `44.4%` seluruh kekeliruan model terpilih), diikuti **`World <-> Business`** (`104` kesalahan) dan **`World <-> Sci/Tech`** (`101` kesalahan).
  3. Akurasi dan Macro-F1 meningkat konsisten seiring panjang teks pada semua model: pada `LinearSVC`, artikel pendek (`<= 34` kata) mencapai Macro-F1 `0.9157`, sedang (`35–41` kata) `0.9314`, dan panjang (`> 41` kata) `0.9414`.

---

## 2. Data dan Pembagian

### Sumber dan Kontrak Skema

- **Dataset Lokal:** `dataset/` dimuat melalui `datasets.load_from_disk("dataset")`
- **Repositori & Konfigurasi:** `fancyzhx/ag_news` (config: `default`)
- **Revisi:** `eb185aade064a813bc0b7f42de02595523103ca4` (diunduh `2026-12-04T01:58:19.681744+00:00`)
- **Skema Kolom:** `text` (`string`), `label` (`ClassLabel`: `0 = World`, `1 = Sports`, `2 = Business`, `3 = Sci/Tech`)
- **ID Stabil:** `example_id = "{source_split}:{row_index}"` (disimpan bersama `source_split`, `row_index`, `role`, dan `reason` di [assignments.jsonl](outputs/splits/assignments.jsonl))

### Audit Kualitas Data dan Kebocoran

Pemeriksaan awal terhadap `120,000` baris `train` dan `7,600` baris `test` menunjukkan **0 teks kosong** dan **0 label di luar kamus**. Panjang teks mentah berkisar `8–177` kata (`median = 37` kata) pada `train` dan `11–137` kata (`median = 37` kata) pada `test`. Inspeksi contoh menunjukkan adanya artefak markup pada teks mentah, antara lain escape baris `\` / `\\`, entitas HTML seperti `&lt;b&gt;`, `&lt;a ...&gt;`, serta entitas numerik rusak tanpa `&` (misalnya `#39;` sebanyak `47,105` kemunculan dan `#36;` sebanyak `1,378` kemunculan).

Dengan kunci normalisasi kanonik (`Unicode NFKC` + `casefold` + perapian spasi):
- Dikonfirmasi **10 kunci teks identik** muncul di `train` dan `test` (total `10` baris `train`, misalnya `train:83489` ↔ `test:5171`, `train:103350` ↔ `test:6530`, `train:53272` ↔ `test:3362`, dst.; daftar lengkap tercatat di [data_audit.json](outputs/data_audit.json)).
- Ditemukan **22 kelompok label bertentangan** di `train` (`44` baris).
- Ditemukan **129 baris duplikat non-konflik** tambahan di `train`.

Aturan pembersihan dan pembagian yang diterapkan (dikunci dengan `seed = 42`):
1. Mempertahankan `test` resmi (`7,600` baris) utuh sebagai evaluasi akhir.
2. Mengeluarkan `10` baris `train` yang kuncinya overlap dengan `test` (`reason = test_overlap`).
3. Mengeluarkan seluruh `44` baris dari 22 kelompok konflik label di `train` (`reason = conflicting_label_group`).
4. Untuk kunci duplikat non-konflik di `train`, mempertahankan 1 baris dengan `row_index` terkecil dan mengeluarkan `129` salinan berikutnya (`reason = duplicate_in_train`).
5. Membagi sisa `119,817` baris bersih menjadi `90%` `train` (`107,835` baris) dan `10%` `validation` (`11,982` baris) secara terstratifikasi.

| Split | World | Sports | Business | Sci/Tech | Total | Keterangan |
|---|---:|---:|---:|---:|---:|---|
| Raw `train` | 30,000 | 30,000 | 30,000 | 30,000 | 120,000 | Data awal sebelum penyaringan |
| Dikeluarkan (`train`) | 19 | 23 | 48 | 83 | 183* | `10` overlap + `44` konflik + `129` duplikat |
| **Final `train`** | **26,981** | **26,977** | **26,952** | **26,925** | **107,835** | 90% train bersih (terstratifikasi) |
| **Final `validation`** | **2,998** | **2,997** | **2,995** | **2,992** | **11,982** | 10% train bersih (terstratifikasi) |
| **Final `test`** | **1,900** | **1,900** | **1,900** | **1,900** | **7,600** | Evaluasi akhir resmi |

*\*Catatan: baris yang dikeluarkan dihitung per `row_index` dari total `120,000` baris (`107,835 + 11,982 + 183 = 120,000`), dengan seluruh keempat kelas tetap terwakili penuh (`~25%` per kelas) di tiap split.*

---

## 3. Metode

### Lingkungan dan Perangkat

- **Python & Venv:** Python `3.12.10` pada `.venv` lokal (lihat [requirements.txt](requirements.txt)).
- **Perangkat Komputasi:** CPU (`AMD Ryzen 7 5800H`, 8 core / 16 thread, `16 GB` RAM, ruang disk bebas `~618 GB`). Seluruh pipeline TF-IDF sparse dan model linear berjalan pada **CPU**; `seed = 42` disimpan di [effective_config.json](outputs/effective_config.json).

### Preprocessing

Pembersihan deterministik di [src/text_utils.py](src/text_utils.py) hanya menargetkan artefak markup yang ditemukan pada audit sambil mempertahankan istilah domain, angka, harga (`$`), dan ticker:
1. Normalisasi Unicode `NFKC`.
2. Dekode entitas numerik rusak (`#39;` → `'`, `#36;` → `$`, `#151;` → `—`, dll.) lalu `html.unescape`.
3. Penghapusan tag HTML (`<b>`, `<a>`, `<p>`, `<font>`, `<br>`, `<strong>`, `<em>`, dll.) tanpa menghapus simbol kurung sudut non-HTML seperti ticker `<MSFT.O>`.
4. Mengubah `\$` → `$` dan sisa `\` menjadi spasi, lalu merapikan spasi berulang.

### Baseline, Kandidat, dan Pemilihan Model

Semua vectorizer di-fit **hanya pada `train`** dengan matriks sparse dan `sublinear_tf=True`:
- **Baseline:** `MultinomialNB` (`alpha = 1.0`, Laplace smoothing) + `TfidfVectorizer` kata `(1, 2)` (`min_df = 2`, `max_features = 250,000`). Skor keluaran berupa probabilitas posterior kelas (`predict_proba`).
- **Kandidat SVM:** `LinearSVC` (`max_iter = 3000`, `random_state = 42`) diuji pada `C ∈ {0.5, 1.0, 2.0}` untuk dua konfigurasi fitur:
  1. `word_1_2`: kata `(1, 2)` (`250,000` fitur).
  2. `word_1_2_char_wb_3_5`: `FeatureUnion` kata `(1, 2)` (`250,000` fitur) + `char_wb (3, 5)` (`min_df = 5`, `140,910` fitur terpilih, total `390,910` fitur).
- **Kriteria Pemilihan:** `macro-F1` tertinggi pada split `validation`, dengan latensi inferensi (`ms / 1,000 contoh`) sebagai pemecah seri. Model terpilih menggunakan margin hyperplane tak terkalibrasi (`decision_function`, `svm_decision_margin`) sebagai skor per topik.

---

## 4. Hasil Evaluasi

### Ringkasan Eksperimen pada Validasi (`split: validation`, `N = 11,982`)

| Experiment ID | Model & Fitur | Vocab | Fit (s) | Infer (ms/1k) | Val Macro-F1 | Val Accuracy | Status |
|---|---|---:|---:|---:|---:|---:|---|
| `baseline_mnb_word_1_2` | MultinomialNB (`alpha=1.0`, `word_1_2`) | 250,000 | 20.38 | 268.01 | 0.906327 | 0.906610 | `ok` |
| `linearsvc_word_1_2_C0.5` | LinearSVC (`C=0.5`, `word_1_2`) | 250,000 | 24.73 | 273.61 | 0.925801 | 0.925972 | `ok` |
| `linearsvc_word_1_2_C1.0` | LinearSVC (`C=1.0`, `word_1_2`) | 250,000 | 26.88 | 274.71 | 0.925054 | 0.925221 | `ok` |
| `linearsvc_word_1_2_C2.0` | LinearSVC (`C=2.0`, `word_1_2`) | 250,000 | 30.05 | 271.88 | 0.923749 | 0.923886 | `ok` |
| `linearsvc_word_1_2_char_wb_3_5_C0.5` | LinearSVC (`C=0.5`, `word+char_wb`) | 390,910 | 90.74 | 1,285.72 | 0.928784 | 0.928893 | `ok` |
| **`linearsvc_word_1_2_char_wb_3_5_C1.0`** | **LinearSVC (`C=1.0`, `word+char_wb`)** | **390,910** | **96.72** | **1,289.84** | **0.928969** | **0.929060** | **`ok` (Terpilih)** |
| `linearsvc_word_1_2_char_wb_3_5_C2.0` | LinearSVC (`C=2.0`, `word+char_wb`) | 390,910 | 111.11 | 1,296.85 | 0.926903 | 0.926974 | `ok` |

Seluruh kandidat menyelesaikan pelatihan tanpa peringatan konvergensi (`warnings` kosong). `linearsvc_word_1_2_char_wb_3_5_C1.0` dipilih dan dikunci sebelum evaluasi akhir.

### Evaluasi Akhir pada Test Resmi (`split: test`, `N = 7,600`)

Seluruh metrik dihitung pada daftar ID `test` yang sama dan diverifikasi dapat dihitung ulang secara identik dari [evaluation.jsonl](outputs/predictions/evaluation.jsonl) (`recomputation_verification.verified = true`).

| Topik | Support | Baseline Prec | Baseline Rec | Baseline F1 | Selected Prec | Selected Rec | Selected F1 | Δ F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **World** | 1,900 | 0.9209 | 0.8942 | 0.9073 | 0.9391 | 0.9253 | 0.9321 | **+0.0248** |
| **Sports** | 1,900 | 0.9440 | 0.9768 | 0.9602 | 0.9665 | 0.9858 | 0.9760 | **+0.0159** |
| **Business** | 1,900 | 0.8714 | 0.8558 | 0.8635 | 0.9081 | 0.9000 | 0.9040 | **+0.0405** |
| **Sci/Tech** | 1,900 | 0.8695 | 0.8800 | 0.8747 | 0.9046 | 0.9079 | 0.9062 | **+0.0315** |
| **Macro-F1 / Accuracy** | **7,600** | **0.9014** | **0.9017** | **0.9014** | **0.9296** | **0.9297** | **0.9296** | **+0.0282** |

### Performa per Kelompok Panjang Teks (`split: test`)

Batas kelompok panjang kata bersih ditetapkan dari tertil `train` (`N = 107,835`): `p33.3 = 34` kata dan `p66.7 = 41` kata.

| Kelompok Panjang (Definisi `train`) | Test Count | Baseline Macro-F1 | Baseline Acc | Selected Macro-F1 | Selected Acc | Δ Macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| `short (<= 34 words)` | 2,843 | 0.8876 | 0.8899 | 0.9157 | 0.9177 | **+0.0281** |
| `medium (35-41 words)` | 2,444 | 0.9090 | 0.9092 | 0.9314 | 0.9321 | **+0.0224** |
| `long (> 41 words)` | 2,313 | 0.9076 | 0.9083 | 0.9414 | 0.9421 | **+0.0338** |

---

## 5. Visualisasi dan Pemeriksaan Kesalahan

### Grafik Wajib

![Distribusi Topik per Split](outputs/figures/01_topic_distribution.png)

![Confusion Matrix Test Model Terpilih](outputs/figures/03_test_confusion_matrix.png)

![Perbandingan F1 Per Topik](outputs/figures/04_topic_f1_comparison.png)

Visualisasi tambahan: [02_article_lengths.png](outputs/figures/02_article_lengths.png) menunjukkan keseragaman distribusi panjang kata (`median = 37` kata, `p95 = 52–53` kata, `p99 = 68–70` kata) di ketiga split. Pada `03_test_confusion_matrix.png` dan `04_topic_f1_comparison.png`, terlihat bahwa `LinearSVC` mengungguli baseline pada keempat kelas, namun kesalahan masih terkonsentrasi di antara kelas `Business` dan `Sci/Tech`.

### Pasangan Topik yang Paling Sering Tertukar (`selected` pada `test`)

| Pasangan Topik | A → B | B → A | Total Error | Dukungan Gabungan | Laju Kekeliruan Pasangan |
|---|---:|---:|---:|---:|---:|
| **`Business <-> Sci/Tech`** | 130 | 107 | **237** | 3,800 | **6.24%** |
| **`World <-> Business`** | 56 | 48 | **104** | 3,800 | **2.74%** |
| `World <-> Sci/Tech` | 45 | 56 | 101 | 3,800 | 2.66% |
| `World <-> Sports` | 41 | 10 | 51 | 3,800 | 1.34% |
| `Sports <-> Business` | 10 | 12 | 22 | 3,800 | 0.58% |
| `Sports <-> Sci/Tech` | 7 | 12 | 19 | 3,800 | 0.50% |

### Analisis Kualitatif Contoh Prediksi dan Pola Kesalahan

Contoh dipilih secara deterministik dari dua pasangan kesalahan terbesar (`Business <-> Sci/Tech` dan `World <-> Business`), mencakup error bermargin besar, error borderline, dan prediksi benar representatif:

1. **Rilis produk teknologi di bagian Bisnis (`test:5129`, `Business -> Sci/Tech`, margin gap `4.0278`):** *"Product Previews palmOneUpgrades Treo With Faster Chip, Better Display... 320-by-320-pixel TFT screen... 32MB of flash memory, 312MHz Intel XScale processor... priced at about $499."* — Secara isi dominan istilah hardware/perangkat keras sehingga hyperplane `Sci/Tech` bernilai `+2.3881` vs `Business -1.6397`, meskipun sumber aslinya ditempatkan di kanal bisnis.
2. **Berita makroekonomi / kebijakan suku bunga di kanal Sci/Tech (`test:4097`, `Sci/Tech -> Business`, margin gap `3.8033`):** *"Greenspan: Debt, home prices not dangerous... Federal Reserve Chairman Alan Greenspan said Tuesday."* — Artikel sepenuhnya membahas utang rumah tangga, harga properti, dan Ketua The Fed (`Business +1.8879` vs `Sci/Tech -1.9155`); ini mencerminkan kebisingan pelabelan asli AG News atau kurangnya konteks sumber penerbit pada teks pendek.
3. **Berita dua tema & istilah bisnis di konteks teknologi (`test:3610`, `Sci/Tech -> Business`, borderline gap `0.0021`):** *"Dell recalls four million power adaptors About 4.4 million AC adapters sold worldwide with Dell notebooks... recalled on Friday..."* — Kata korporasi/penjualan (`Dell`, `sold`, `recalled`) menyeimbangkan skor `Business (-0.0506)` dan `Sci/Tech (-0.0527)`.
4. **Teks sangat pendek tanpa cukup penanda topik (`test:5051`, `Business -> Sci/Tech`, borderline gap `0.0030`):** *"Delta 's Aborted Crash Landing..."* — Hanya `31` kata tanpa kata kunci keuangan maskapai, sehingga skor keempat kelas negatif (`Business -0.2545`, `Sci/Tech -0.2514`).
5. **Akuisisi korporasi media dan tenaga kerja lintas negara (`test:5740`, `World -> Business`, gap `3.9517`):** *"Dow Jones Agrees to Buy MarketWatch in $519 Million Deal..."*; serta **`test:4065`** (`Business -> World`, borderline gap `0.0181`): *"GM Protests Spread Across Europe..."* — Kehadiran nama entitas keuangan (`Dow Jones`, `$519 million`) atau entitas geopolitik (`Europe`, `German`) menggeser bobot linear ke topik pasangan.
6. **Prediksi Benar Representatif:** `test:3201` (`Business -> Business`, margin `+3.1026`: *Acuity Earnings Rise on Improved Demand... quarterly profit rose 87 percent*), `test:3623` (`Sci/Tech -> Sci/Tech`, margin `+3.4318`: *SGI to Ship Intel Linux Workstation...*), dan `test:3504` (`World -> World`, margin `+4.1235`: *Militia to Hand Weapons to Iraq Police...*).

**Keterbatasan:** Model linear bag-of-ngrams tidak memodelkan urutan klausa panjang maupun maksud editorial penerbit ketika sebuah berita memiliki dua tema kuat (misalnya IPO perusahaan teknologi atau kebijakan dagang negara). Selain itu, skor `LinearSVC` adalah margin hyperplane tak terkalibrasi dan tidak dapat diartikan sebagai probabilitas langsung.

---

## 6. Reproduksi dan Penggunaan

### Smoke Run (Subset Terisolasi)

Untuk memverifikasi seluruh pipeline secara cepat tanpa menimpa keluaran utama, digunakan opsi `--output-dir outputs/smoke` dengan pemangkasan terstratifikasi deterministik di tiap split (`--max-train-rows 800 --max-val-rows 200 --max-test-rows 200`, `seed = 42`):

```powershell
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke prepare --seed 42 --max-train-rows 800 --max-val-rows 200 --max-test-rows 200
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke train --seed 42
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke evaluate
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke visualize
.\.venv\Scripts\python.exe run.py --output-dir outputs/smoke predict --input examples/inference.jsonl --output outputs/smoke/predictions/examples.jsonl
```

### Eksekusi Penuh (Reproduksi Hasil Utama)

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py --help
.\.venv\Scripts\python.exe run.py prepare --seed 42
.\.venv\Scripts\python.exe run.py train --seed 42
.\.venv\Scripts\python.exe run.py evaluate
.\.venv\Scripts\python.exe run.py visualize
.\.venv\Scripts\python.exe run.py predict --input examples/inference.jsonl --output outputs/predictions/examples.jsonl
```

### Contoh Inferensi Baru (`examples/inference.jsonl` → `outputs/predictions/examples.jsonl`)

Dari 7 contoh buatan pada [examples/inference.jsonl](examples/inference.jsonl) (mencakup seluruh 4 topik dan 3 contoh dua-tema), model tersimpan menghasilkan prediksi konsisten dengan skema (`label_id`, `label`, `score_type = svm_decision_margin`, `margin_gap`, `scores`):
- `ex-world-01` (UN Peacekeeping Envoys) → **`World`** (`label_id = 0`, margin gap `1.3457`)
- `ex-sports-01` (national team won championship after extra time) → **`Sports`** (`label_id = 1`, margin gap `3.6066`)
- `ex-business-01` (Central Bank benchmark rate) → **`Business`** (`label_id = 2`, margin gap `4.0129`)
- `ex-scitech-01` (Open-Weight Compiler for AI Inference) → **`Sci/Tech`** (`label_id = 3`, margin gap `2.6252`)
- `ex-dual-sports-business` (Football club $450M stadium naming deal) → **`Sports`** (`label_id = 1`, margin gap `1.9947`)
- `ex-dual-tech-business` (Antitrust regulators fine cloud chipmaker $1.2B) → **`Sci/Tech`** (`label_id = 3`, margin gap `1.0530`)
- `ex-dual-world-tech` (Cybersecurity treaty for submarine fiber cables) → **`Sci/Tech`** (`label_id = 3`, margin gap `2.3641`)

Validasi baris kosong/skema salah telah diuji pada `predict` CLI dan mengembalikan exit code `2` dengan pesan bernomor baris (`Validation error: Line 2: field 'text' is empty or whitespace-only.`).

### Aplikasi Streamlit (Tema Gelap) dan Screenshot

Aplikasi interaktif menggunakan konfigurasi tema gelap pada [.streamlit/config.toml](.streamlit/config.toml) (`base = "dark"`):

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Tiga halaman telah diverifikasi di browser desktop (`1440px`, tanpa gulir horizontal, serta pengujian input valid dan pesan error input kosong):
- **Interactive Classifier:** [outputs/screenshots/classifier.png](outputs/screenshots/classifier.png)
- **Model & Evaluation:** [outputs/screenshots/evaluation.png](outputs/screenshots/evaluation.png)
- **Dataset & Error Audit:** [outputs/screenshots/audit.png](outputs/screenshots/audit.png)

### Tautan Artefak Utama

- Kode CLI & Modul: [run.py](run.py), [src/prepare.py](src/prepare.py), [src/train.py](src/train.py), [src/evaluate.py](src/evaluate.py), [src/visualize.py](src/visualize.py), [src/predict.py](src/predict.py), [src/text_utils.py](src/text_utils.py), [src/modeling.py](src/modeling.py), [app.py](app.py)
- Audit & Split: [outputs/data_audit.json](outputs/data_audit.json), [outputs/splits/assignments.jsonl](outputs/splits/assignments.jsonl), [outputs/splits/split_metadata.json](outputs/splits/split_metadata.json)
- Pelatihan & Konfigurasi: [outputs/training/experiments.csv](outputs/training/experiments.csv), [outputs/training/selection.json](outputs/training/selection.json), [outputs/effective_config.json](outputs/effective_config.json), [outputs/models/metadata.json](outputs/models/metadata.json)
- Evaluasi & Prediksi: [outputs/metrics/final.json](outputs/metrics/final.json), [outputs/predictions/evaluation.jsonl](outputs/predictions/evaluation.jsonl), [outputs/predictions/examples.jsonl](outputs/predictions/examples.jsonl)
- Visualisasi PNG: [01_topic_distribution.png](outputs/figures/01_topic_distribution.png), [02_article_lengths.png](outputs/figures/02_article_lengths.png), [03_test_confusion_matrix.png](outputs/figures/03_test_confusion_matrix.png), [04_topic_f1_comparison.png](outputs/figures/04_topic_f1_comparison.png)
