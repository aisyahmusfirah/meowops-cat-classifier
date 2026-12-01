# meowops-cat-classifier

# MeowOps: End-to-End MLOps Pipeline untuk Klasifikasi Konteks Suara Kucing

![CI Status](https://github.com/<USERNAME>/<REPO_NAME>/actions/workflows/ci.yml/badge.svg)

Proyek ini mengimplementasikan siklus hidup *Machine Learning* (*MLOps*) secara *end-to-end*—mulai dari versioning data, *experiment tracking*, *model registry*, *containerized serving*, CI/CD, hingga *drift monitoring* dan *automated retraining*—untuk mengklasifikasikan maksud di balik suara mengeong kucing.

---

## 1. Dataset
* **Nama Dataset:** CatMeows Dataset (University of Milan)
* **Sumber:** Hugging Face (`zeddez/CatMeows`) / Zenodo
* **Jumlah Data:** 440 klip audio `.wav` dari 21 ekor kucing.
* **Kelas Target (3 Konteks):**
  * `0` — **Brushing (`B`):** Kucing sedang disisir / menikmati perhatian.
  * `1` — **Waiting for Food (`F`):** Kucing sedang lapar / meminta makan.
  * `2` — **Isolation (`I`):** Kucing sedang sendirian di lingkungan asing / stres.
* **Simulasi Data Baru (K6 & K7):** Sebanyak 20% data ditahan sejak awal sebagai `data/processed/new_batch.csv` (diberi sedikit *noise* untuk mensimulasikan *data drift*).

---

## 2. Spesifikasi Teknis & Model

| Komponen | Spesifikasi |
| :--- | :--- |
| **Input Model** | **22 fitur numerik** hasil ekstraksi audio via `librosa`: `mfcc_1` s.d. `mfcc_20`, `zcr` (*zero-crossing rate*), dan `spectral_centroid`. |
| **Output Model** | Prediksi kelas (`0`, `1`, `2`) beserta probabilitas 3 kelas (`0.0–1.0`, total `1.0`). |
| **Algoritma (K2)** | Logistic Regression (*baseline*), Random Forest, dan XGBoost + *hyperparameter tuning* Optuna (*nested runs*, ≥ 10 run MLflow). |
| **Metrik Utama & Ambang Promosi** | **F1-Macro** (ambang batas minimum promosi ke `@champion`: `F1-Macro >= 0.70` dan mengungguli versi sebelumnya). |
| **Data Versioning & Validasi (K1)** | DVC (`dvc.yaml`) + Pandera. |
| **Tracking & Registry (K2, K3)** | MLflow Tracking & Model Registry (`models:/cat_meow_classifier@champion`). |
| **Serving & Container (K4)** | FastAPI (`GET /health`, `POST /predict` via Pydantic, logging ke `reports/predictions.jsonl`) + Docker Compose. |
| **CI/CD & Testing (K5)** | GitHub Actions (`ruff`, `pytest`, `docker build`). |
| **Monitoring & Retrain (K6, K7)** | Evidently (`reports/drift_report.html`) + skrip *retraining* otomatis (`v1` -> `v2`). |
| **Bonus UI** | Gradio (upload `.wav`) yang di-deploy ke Hugging Face Spaces. |

---

## 3. Pembagian Tugas Tim (5 Orang)

Setiap anggota bekerja pada *branch* terpisah dan wajib melalui *Pull Request* (lolos CI + review minimal 1 anggota) sebelum *merge* ke `main`.

| Nama & NIM | Peran | Komponen | Tanggung Jawab Utama | Branch |
| :--- | :--- | :---: | :--- | :--- |
| **Aisyah Musfirah** *(Ketua)* | ML Pipeline & Modeling | K2, K3 | Inisialisasi repo, review PR, training ≥ 3 algoritma + Optuna *nested runs* di MLflow, manajemen Model Registry (`@champion`/`@challenger`), `dvc.yaml`, dan `test_model.py`. | `feat/modeling` |
| **Fairuz Ary Syifa** | Data Engineer & DVC | K1 | Tarik dataset `zeddez/CatMeows`, ekstraksi 22 fitur MFCC, split `train/val/test/new_batch`, setup DVC, validasi Pandera, dan `test_data.py`. | `feat/data-dvc` |
| **Afifah Fauziah** | Backend Serving & Docker | K4 | Bangun FastAPI (`/health`, `/predict`, Pydantic, log prediksi), `Dockerfile`, `docker-compose.yml`, dan `test_api.py`. | `feat/api-docker` |
| **Ihsan Maulana Yusuf** | Monitoring, Retrain & CI/CD | K5, K6, K7 | Setup GitHub Actions (`ci.yml`), skrip *drift report* Evidently, dan skrip *retraining* otomatis v2 ke `@champion`. | `feat/ci-monitoring` |
| **Monica Patricia Tanjung** | UI Gradio, Docs & Demo | Bonus, M1, M3 | UI Gradio + deploy Hugging Face Spaces, Proposal M1, `MODEL_CARD.md`, Laporan PDF, Slide presentasi, dan video demo (5–7 menit). | `feat/ui-docs` |

---

## 4. Rencana & Timeline Kerja (Mode Ngebut)

| Target | Milestone | Deliverable Utama |
| :--- | :--- | :--- |
| **Hari 1–2** | Setup & K1 | Repo siap, Proposal M1 selesai, dataset `CatMeows` terekstrak (22 fitur), DVC & validasi Pandera aktif. |
| **Hari 3–4** | K2, K3 & K4 | ≥ 10 run MLflow + model v1 terdaftar `@champion`; FastAPI + `docker compose up` berjalan lokal. |
| **Hari 5–6** | K5, K6 & K7 | GitHub Actions hijau semua; laporan drift Evidently terbentuk; skrip *retrain* v2 berhasil promosi ke `@champion`. |
| **Hari 7–8** | Bonus, M3 & Demo | UI Gradio live di HF Spaces, `MODEL_CARD.md` + Laporan + Slide rampung, uji `git clone` dari nol, dan Release `v1.0`. |

---

## 5. Cara Menjalankan dari Nol (*Reproducibility*)

### 1. Clone Repositori & Tarik Data
```bash
git clone [https://github.com/aisyahmusfirah/meowops-cat-classifier.git](https://github.com/aisyahmusfirah/meowops-cat-classifier.git)
cd meowops-cat-classifier
pip install -r requirements.txt
dvc pull
