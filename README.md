
# AdaKami Sentiment Analysis

Aplikasi analisis sentimen ulasan pengguna AdaKami menggunakan
pendekatan Deep Learning berbasis IndoBERT dan Streamlit.

Proyek ini dikembangkan untuk memenuhi tugas akhir mata kuliah
Informatika Sosial, Program Studi Teknik Informatika,
Universitas Muhammadiyah Surakarta.

## Project Overview

Aplikasi ini mengklasifikasikan ulasan pengguna ke dalam dua
kategori sentimen, yaitu positif dan negatif. Model dikembangkan
melalui proses preprocessing, fine-tuning IndoBERT, evaluasi,
dan deployment berbasis web.

## Main Features

- **Home:** Informasi dataset, arsitektur model, hasil evaluasi,
  dan confusion matrix.
- **Single Prediction:** Prediksi sentimen satu ulasan beserta
  probabilitas positif dan negatif.
- **Batch Prediction:** Analisis sejumlah ulasan melalui unggahan
  file CSV atau Excel serta unduhan hasil prediksi.
- **Sentiment Dashboard:** Visualisasi distribusi sentimen,
  diagram batang, donut chart, dan WordCloud berdasarkan
  hasil Batch Prediction.

## Dataset

Dataset berasal dari ulasan pengguna aplikasi AdaKami dengan
pelabelan berdasarkan rating.

- Rating 1: Negative (0)
- Rating 5: Positive (1)

| Description | Total |
|---|---:|
| Original Dataset | 15,253 |
| Cleaned Dataset | 15,017 |
| Negative Reviews | 9,047 |
| Positive Reviews | 5,970 |
| Training Data | 10,511 |
| Validation Data | 3,004 |
| Testing Data | 1,502 |

## Text Preprocessing

Tahapan preprocessing yang digunakan meliputi:

1. Case folding.
2. Penghapusan URL dan username.
3. Penghapusan emoji dan emotikon.
4. Penghapusan angka dan tanda baca.
5. Normalisasi karakter berulang.
6. Normalisasi spasi.
7. Normalisasi kata tidak baku.

Stopword removal dan stemming tidak diterapkan pada input
model untuk mempertahankan konteks kalimat.

## Model Architecture

| Parameter | Configuration |
|---|---|
| Pretrained Model | indobenchmark/indobert-base-p1 |
| Architecture | BERT |
| Hidden Layers | 12 |
| Attention Heads | 12 |
| Hidden Size | 768 |
| Total Parameters | 124,442,882 |
| Maximum Sequence Length | 128 |
| Learning Rate | 2e-5 |
| Training Batch Size | 16 |
| Training Epochs | 3 |
| Best Checkpoint | Epoch 1 |
| Number of Classes | 2 |

## Model Evaluation

Hasil evaluasi model final pada 1.502 data pengujian:

| Metric | Score |
|---|---:|
| Accuracy | 94.94% |
| Precision (Weighted) | 94.94% |
| Recall (Weighted) | 94.94% |
| F1-Score (Weighted) | 94.93% |
| F1-Score (Macro) | 94.70% |

### Confusion Matrix

| Actual / Predicted | Negative | Positive |
|---|---:|---:|
| Negative | 874 | 31 |
| Positive | 45 | 552 |

- Correct Predictions: 1,426
- Incorrect Predictions: 76

## Technologies

- Python 3.12
- PyTorch
- Hugging Face Transformers
- IndoBERT
- Streamlit
- Pandas
- NumPy
- Plotly
- Matplotlib
- WordCloud

## Project Structure

```text
deployment_indobert/
├── .streamlit/
│   └── config.toml
├── assets/
│   └── style.css
├── model/
├── preprocessing/
├── app.py
├── preprocess.py
├── predict.py
├── batch_predict.py
├── requirements.txt
└── README.md
```

## Local Installation

Pastikan Python 3.12, Git, dan Git LFS telah terpasang.

Buat virtual environment:

```bash
python -m venv .venv
```

Aktifkan virtual environment pada Windows:

```bash
.venv\Scripts\activate
```

Instal dependensi:

```bash
python -m pip install -r requirements.txt
```

Pastikan seluruh file model tersedia pada folder `model/`.

Jalankan aplikasi:

```bash
python -m streamlit run app.py
```

Akses aplikasi melalui:

http://localhost:8501

## Public Deployment

## Live Application

The AdaKami Sentiment Analysis application is deployed
on Streamlit Community Cloud and publicly accessible.

- Live Website: [AdaKami Sentiment Analysis](https://adakami-sentiment-analysis.streamlit.app/)
- Deployment Platform: Streamlit Community Cloud

## Limitations

- Model hanya mengklasifikasikan sentimen positif dan negatif.
- Label dataset ditentukan berdasarkan rating pengguna.
- Sarkasme, sentimen campuran, dan kesalahan penulisan dapat
  memengaruhi hasil prediksi.
- Probabilitas model tidak menjamin kebenaran hasil prediksi.
- Model dikembangkan menggunakan ulasan AdaKami sehingga
  performanya pada domain lain belum terverifikasi.

## Academic Information

- Course: Informatika Sosial
- Class: C
- Group: 3
- Study Program: Teknik Informatika
- University: Universitas Muhammadiyah Surakarta
- Year: 2026

Proyek ini dikembangkan untuk keperluan akademis dan tidak
berafiliasi secara resmi dengan AdaKami.
