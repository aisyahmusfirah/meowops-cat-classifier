# PROPOSAL PROJECT AKHIR MLOPS
**Topik:** MeowOps – End-to-End MLOps Pipeline untuk Klasifikasi Konteks Suara Kucing  
**Mata Kuliah:** Machine Learning Operations (Minggu 13–15)  
**Program Studi:** Sains Data, Institut Teknologi Sumatera (Itera)

## 1. Identitas Kelompok & Anggota
* **Kelompok 1 MLOps RA**
* **Tautan Repositori GitHub:** `https://github.com/aisyahmusfirah/meowops-cat-classifier/

| No | Nama Lengkap | NIM | Peran Utama | Fokus Komponen (Rubrik) |
| :---: | :--- | :---: | :--- | :---: |
| 1 | **Aisyah Musfirah** *(Ketua)* | 123450084 | ML Pipeline & Modeling Engineer | K2 & K3 (MLflow & Model Registry) |
| 2 | **Fairuz Ary Syifa** | 123450044 | Data Engineer & Versioning | K1 (DVC & Data Validation) |
| 3 | **Afifah Fauziah** | 123450002 | Backend Serving & DevOps | K4 (FastAPI & Docker) |
| 4 | **Ihsan Maulana** | 123450110 | MLOps QA & Monitoring Engineer | K5, K6 & K7 (CI/CD & Evidently) |
| 5 | **Monica Patricia Tanjung** | 123450073 | UI Developer & Technical Writer | Bonus (Gradio HF), M1 & M3 |

## 2. Rumusan Masalah dan Pengguna Model

### 2.1 Latar Belakang & Rumusan Masalah
Vokalisasi kucing (mengeong) merupakan instrumen komunikasi akustik utama antara kucing peliharaan dan manusia. Namun, pemilik kucing pemula maupun staf klinik hewan kerap kali mengalami bias interpretasi subjektif dalam membedakan kebutuhan kucing: apakah kucing mengeong karena lapar (*waiting for food*), mencari perhatian/nyaman (*brushing*), atau mengalami tekanan/stres lingkungan (*isolation*). 

Secara teknis, tantangan operasional *Machine Learning* untuk kasus ini meliputi:
1. **Reproducibility & Versioning:** Fitur akustik berbasis sinyal audio (spektrogram/MFCC) rentan terhadap inkonsistensi ekstraksi tanpa skema validasi dan *version control* data yang ketat.
2. **Serving & Degradasi Distribusi (Drift):** Karakteristik mikrofon pengguna dan variasi *ambient noise* di lingkungan nyata berpotensi mengubah distribusi input inferensi, sehingga sistem membutuhkan deteksi *drift* otomatis dan mekanisme *retraining* berkala.

### 2.2 Pengguna Sasaran (Target Users)
* **Pemilik Kucing (Pet Owners):** Pengguna aplikasi untuk memahami kondisi emosional dan kebutuhan peliharaan secara cepat.
* **Klinik Dokter Hewan & *Cat Shelters*:** Staf pemantau yang memerlukan instrumen objektif berbasis audio untuk mendeteksi tanda-tanda distres pada kucing yang sedang diisolasi.

---

## 3. Spesifikasi Dataset dan Rencana Simulasi Data Baru

### 3.1 Spesifikasi Dataset
* **Sumber Data:** Hugging Face Hub (`zeddez/CatMeows`) yang diadaptasi dari *CatMeows Dataset* resmi (University of Milan).
* **Ukuran Dataset:** 440 rekaman audio format `.wav` (mono, 44.1 kHz) yang mencakup 21 kucing ras dan domestik.
* **Lisensi:** Creative Commons Attribution 4.0 International (CC BY 4.0).
* **Kelas Target (3 Konteks):**
  1. `0` — **Brushing (`B`):** Suara saat kucing disisir / menerima stimulasi sentuhan positif.
  2. `1` — **Waiting for Food (`F`):** Suara meong frekuensi tinggi saat menunggu pemberian pakan.
  3. `2` — **Isolation (`I`):** Suara distres saat ditempatkan di ruang tertutup/lingkungan asing.
* **Fitur Input Model (22 Kolom Numerik Tabular):**
  * `mfcc_1` s.d. `mfcc_20`: Rata-rata 20 koefisien *Mel-Frequency Cepstral Coefficients* (warna vokal).
  * `zcr`: *Zero-Crossing Rate* (tingkat kebisingan/perubahan tanda sinyal).
  * `spectral_centroid`: Pusat massa frekuensi spektrum (indikator kenyaringan suara).

### 3.2 Rencana Partisi Data & Simulasi Data Baru
1. **Dataset Awal (80% Data / ~352 sampel):**
   * Dipecah dengan `random_state=42` menjadi **Train (70%)**, **Validation (15%)**, dan **Test (15%)**.
   * Divalidasi skema dan batas nilainya menggunakan **Pandera**, kemudian dilacak menggunakan **DVC** (`data/raw.dvc` dan remote storage lokal/GDrive).
2. **Simulasi Data Batch Baru (20% Data / ~88 sampel):**
   * Ditahan sejak awal sebagai file `data/processed/new_batch.csv`.
   * Diberi injeksi variasi *Gaussian noise* dan amplifikasi sinyal minor untuk mensimulasikan rekaman produksi bulan berikutnya (*simulated data drift*).
   * Data ini akan diumpankan ke **Evidently** pada tahap monitoring (K6) untuk memicu ambang batas penurunan performa, lalu digabungkan ke data latih untuk *retraining* model **v2** (K7).

---

## 4. Metrik Evaluasi & Ambang Minimum Promosi Model

### 4.1 Metrik Evaluasi Utama
* **F1-Score Macro:** Dipilih sebagai metrik utama karena mengevaluasi performa klasifikasi tiap kelas secara seimbang tanpa terdistorsi variasi proporsi data, terutama untuk menjaga sensitivitas kelas krusial (*Isolation/Stres*).
* **Metrik Pendukung:** *Balanced Accuracy*, *Multiclass Confusion Matrix*, dan *Inference Latency* (milidetik).

### 4.2 Ambang Batas Minimum Promosi (Model Registry)
* **Syarat Promosi v1 (Champion Awal):**
  * $F1\text{-Macro}_{\text{val}} \ge 0.70$
  * Wajib lolos seluruh *Model Test* pada CI (`pytest`): bentuk keluaran array berdimensi $(N, 3)$, total probabilitas $\sum P = 1.0 \pm 10^{-4}$, dan tidak menghasilkan nilai `NaN`.
* **Syarat Promosi v2 (Challenger $\rightarrow$ Champion Baru):**
  * $F1\text{-Macro}_{\text{v2}} > F1\text{-Macro}_{\text{v1}}$ pada data evaluasi gabungan (peningkatan minimum $\ge 0.02$).
  * Nilai $Recall$ pada kelas *Isolation* tidak boleh turun $> 0.03$.
  * Retraining harus selesai dieksekusi dalam waktu $< 15$ menit.
  * Promosi dilakukan dengan memindahkan alias `@champion` pada MLflow Model Registry, sehingga container FastAPI dapat memuat model baru tanpa *rebuild* kode.

---

## 5. Rencana Arsitektur Pipeline

```text
[ Dataset Hugging Face ] 
           │
           ▼
[ Feature Extraction (librosa: 22 MFCC) ] ──► [ Pandera Schema Validation ]
           │                                                 │
           ▼                                                 ▼
[ DVC Tracking (data/raw.dvc, dvc.yaml) ]           [ Push / Pull Request ]
           │                                                 │
           ▼                                                 ▼
[ MLflow Experiment Tracking ]                      [ GitHub Actions CI ]
  ├── ≥ 10 Runs (LR, RF, XGBoost)                     ├── Lint (ruff)
  └── Optuna Tuning (Nested Runs)                     ├── Unit & Model Tests
           │                                          └── Docker Build Test
           ▼                                                 │
[ MLflow Model Registry ] ◄──────────────────────────────────┘
  └── Alias: @champion & @challenger
           │
           ▼
[ Containerized Serving (Docker Compose) ]
  ├── FastAPI (GET /health, POST /predict)
  ├── Logging Prediksi ──► [ reports/predictions.jsonl ]
  └── [Bonus] Gradio UI (Hugging Face Spaces)
           │
           ▼
[ Evidently Monitoring (reports/drift_report.html) ]
  └── Trigger: Data Drift terdeteksi / F1 turun
           │
           ▼
[ Automated Retraining (src/retrain.py) ]
  └── Evaluasi v2 ──(Lolos Syarat)──► Promosi ke @champion