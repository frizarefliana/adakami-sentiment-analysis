import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path
from predict import load_model, predict_sentiment
from batch_predict import predict_batch
import hashlib
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from collections import Counter

# ==================================================
# KONFIGURASI HALAMAN
# ==================================================
st.set_page_config(
    page_title="AdaKami Sentiment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================================================
# CUSTOM CSS
# ==================================================
css_path = (
    Path(__file__).resolve().parent
    / "assets"
    / "style.css"
)

if css_path.exists():
    st.markdown(
        f"<style>{css_path.read_text(encoding='utf-8')}</style>",
        unsafe_allow_html=True
    )

# ==================================================
# HERO HEADER
# ==================================================
def show_hero(title, description, eyebrow):
    st.markdown(
        f"""
        <div class="hero-header">
            <div class="hero-eyebrow">{eyebrow}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==================================================
# LOAD MODEL
# ==================================================
@st.cache_resource(show_spinner=False)
def get_model():
    return load_model()

# ==================================================
# SESSION STATE
# ==================================================
if "batch_results" not in st.session_state:
    st.session_state.batch_results = None

if "batch_filename" not in st.session_state:
    st.session_state.batch_filename = None

if "batch_signature" not in st.session_state:
    st.session_state.batch_signature = None

# ==================================================
# NAVIGASI SIDEBAR
# ==================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-icon">📊</div>
            <div class="brand-name">AdaKami</div>
            <div class="brand-description">
                Sentiment Analytics
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    menu = st.radio(
        "Navigation",
        [
            "🏠 Home",
            "💬 Single Prediction",
            "📁 Batch Prediction",
            "📊 Dashboard"
        ]
    )

    st.divider()

    st.markdown(
        """
        <div class="sidebar-model">
            <div class="model-heading">
                MODEL PERFORMANCE
            </div>
            <div class="model-accuracy">94.94%</div>
            <div class="model-caption">Testing Accuracy</div>
            <hr>
            <div class="model-detail">
                <strong>Model:</strong> IndoBERT
            </div>
            <div class="model-detail">
                <strong>Classes:</strong> Positive & Negative
            </div>
            <div class="model-detail">
                <strong>Test Dataset:</strong> 1,502 Reviews
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("Final Project — Informatika Sosial")
    st.caption("Universitas Muhammadiyah Surakarta")

# ==================================================
# HALAMAN HOME
# ==================================================
if menu == "🏠 Home":
    show_hero(
        title="AdaKami Sentiment Analysis",
        description="IndoBERT-Based Sentiment Classification",
        eyebrow="SENTIMENT ANALYSIS PLATFORM"
    )

    st.write(
        "Aplikasi analisis sentimen berbasis Deep Learning "
        "yang dikembangkan untuk mengklasifikasikan ulasan "
        "pengguna aplikasi AdaKami ke dalam dua kategori "
        "sentimen, yaitu positif dan negatif."
    )

    st.divider()

    # HASIL EVALUASI MODEL
    st.header("Model Performance")
    st.caption("Hasil evaluasi model final pada 1.502 data pengujian.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", "94.94%")
    col2.metric("Precision", "94.94%")
    col3.metric("Recall", "94.94%")
    col4.metric("F1-Score", "94.93%")

    st.caption(
        "Precision, Recall, dan F1-Score menggunakan "
        "weighted average."
    )

    st.divider()

    # INFORMASI DATASET
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Dataset", "15,017")
    col2.metric("Positive Reviews", "5,970")
    col3.metric("Negative Reviews", "9,047")

    col_data, col_split = st.columns(2)

    with col_data:
        st.subheader("Sentiment Distribution")

        distribution = pd.DataFrame({
            "Sentiment": ["Positive", "Negative"],
            "Total": [5970, 9047]
        })

        fig = px.pie(
            distribution,
            names="Sentiment",
            values="Total",
            hole=0.45,
            color="Sentiment",
            color_discrete_map={
                "Positive": "#22A06B",
                "Negative": "#DC5252"
            }
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(fig, use_container_width=True)

    with col_split:
        st.subheader("Dataset Splitting")

        split_data = pd.DataFrame({
            "Dataset": ["Training", "Validation", "Testing"],
            "Total": [10511, 3004, 1502]
        })

        fig_split = px.bar(
            split_data,
            x="Dataset",
            y="Total",
            text="Total",
            color="Dataset",
            color_discrete_sequence=[
                "#3B82F6",
                "#F59E0B",
                "#8B5CF6"
            ]
        )

        fig_split.update_layout(showlegend=False)

        st.plotly_chart(
            fig_split,
            use_container_width=True
        )

    st.divider()

    # INFORMASI MODEL
    st.header("Model Architecture")

    model_info = pd.DataFrame({
        "Component": [
            "Architecture",
            "Pretrained Model",
            "Model Version",
            "Total Parameters",
            "Maximum Sequence Length",
            "Training Epochs",
            "Best Epoch",
            "Classification"
        ],
        "Description": [
            "BERT",
            "indobenchmark/indobert-base-p1",
            "V1",
            "124,442,882",
            "128 tokens",
            "3",
            "1",
            "Positive and Negative"
        ]
    })

    st.dataframe(
        model_info,
        hide_index=True,
        use_container_width=True
    )

    st.divider()

    # CONFUSION MATRIX
    st.header("Confusion Matrix")

    cm = np.array([
        [874, 31],
        [45, 552]
    ])

    fig_cm = px.imshow(
        cm,
        x=["Negative", "Positive"],
        y=["Negative", "Positive"],
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Label",
            "y": "Actual Label",
            "color": "Total"
        }
    )

    fig_cm.update_layout(height=420)

    col_matrix, col_summary = st.columns([2, 1])

    with col_matrix:
        st.plotly_chart(
            fig_cm,
            use_container_width=True
        )

    with col_summary:
        st.subheader("Evaluation Summary")
        st.metric("Total Testing Data", "1,502")
        st.metric("Correct Predictions", "1,426")
        st.metric("Incorrect Predictions", "76")
        st.metric("Macro F1-Score", "94.70%")

    st.divider()

    # PANDUAN PENGGUNAAN
    st.header("How to Use")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("💬 Single Prediction")
        st.write(
            "Masukkan satu teks ulasan untuk mengetahui "
            "hasil klasifikasi sentimen dan probabilitas "
            "masing-masing kelas."
        )

    with col2:
        st.subheader("📁 Batch Prediction")
        st.write(
            "Unggah file CSV atau Excel untuk melakukan "
            "analisis sentimen terhadap kumpulan ulasan "
            "dan mengunduh hasil prediksi."
        )

    with col3:
        st.subheader("📊 Dashboard")
        st.write(
            "Lihat distribusi sentimen dan WordCloud "
            "berdasarkan hasil analisis data yang diunggah."
        )

    st.divider()

    # KETERBATASAN MODEL
    with st.expander("Model Limitations"):
        st.markdown("""
        - Model dilatih menggunakan ulasan aplikasi AdaKami.
        - Label dataset ditentukan berdasarkan rating bintang
          1 dan bintang 5.
        - Model hanya memiliki dua kelas sentimen, yaitu
          positif dan negatif.
        - Sarkasme, sentimen campuran, dan kesalahan penulisan
          dapat memengaruhi hasil prediksi.
        - Teks yang melebihi 128 token akan dipotong.
        - Confidence score merupakan probabilitas keluaran
          model yang belum dikalibrasi, bukan jaminan
          kebenaran prediksi.
        - Performa pada ulasan di luar domain AdaKami
          belum dievaluasi secara khusus.
        """)

    st.caption(
        "Final Project — Informatika Sosial | "
        "Universitas Muhammadiyah Surakarta"
    )

# ==================================================
# HALAMAN SINGLE PREDICTION
# ==================================================
elif menu == "💬 Single Prediction":
    show_hero(
        title="Single Prediction",
        description="Analyze individual reviews with IndoBERT.",
        eyebrow="01 — TEXT CLASSIFICATION"
    )

    st.write(
        "Masukkan teks ulasan untuk mengetahui sentimen "
        "berdasarkan model IndoBERT."
    )

    st.divider()

    # INPUT TEKS
    review = st.text_area(
        "Review Text",
        placeholder="Contoh: Aplikasi ini sangat membantu.",
        height=180
    )

    st.caption(f"Jumlah karakter: {len(review)}")

    # TOMBOL PREDIKSI
    if st.button(
        "Analyze Sentiment",
        type="primary",
        use_container_width=True
    ):
        if not review.strip():
            st.warning("Silakan masukkan teks ulasan terlebih dahulu.")

        else:
            try:
                with st.spinner("Sedang menganalisis sentimen..."):
                    model, tokenizer, device = get_model()

                    result = predict_sentiment(
                        review,
                        model,
                        tokenizer,
                        device
                    )

                if result is None:
                    st.warning(
                        "Teks tidak valid setelah preprocessing. "
                        "Masukkan ulasan yang mengandung kata."
                    )

                else:
                    st.divider()
                    st.header("Prediction Result")

                    sentiment = result["sentiment"]
                    confidence = result["confidence"]

                    negative = result["negative_probability"]
                    positive = result["positive_probability"]

                    # LABEL SENTIMEN
                    if sentiment == "positive":
                        st.success("😊 POSITIVE SENTIMENT")
                    else:
                        st.error("😞 NEGATIVE SENTIMENT")

                    # METRIK HASIL PREDIKSI
                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Predicted Sentiment",
                        sentiment.capitalize()
                    )

                    col2.metric(
                        "Confidence Score",
                        f"{confidence:.2f}%"
                    )

                    st.divider()

                    # PROBABILITAS SETIAP KELAS
                    st.subheader("Sentiment Probability")

                    st.markdown(
                        f"**🟢 Positive: {positive:.2f}%**"
                    )

                    st.progress(
                        min(1.0, max(0.0, positive / 100))
                    )

                    st.markdown(
                        f"**🔴 Negative: {negative:.2f}%**"
                    )

                    st.progress(
                        min(1.0, max(0.0, negative / 100))
                    )

                    # VISUALISASI PROBABILITAS
                    probability_data = pd.DataFrame({
                        "Sentiment": ["Positive", "Negative"],
                        "Probability": [positive, negative]
                    })

                    fig_probability = px.bar(
                        probability_data,
                        x="Sentiment",
                        y="Probability",
                        color="Sentiment",
                        text_auto=".2f",
                        color_discrete_map={
                            "Positive": "#22A06B",
                            "Negative": "#DC5252"
                        }
                    )

                    fig_probability.update_layout(
                        showlegend=False,
                        yaxis_range=[0, 110],
                        yaxis_title="Probability (%)",
                        height=350
                    )

                    st.plotly_chart(
                        fig_probability,
                        use_container_width=True
                    )

                    # HASIL PREPROCESSING
                    with st.expander("View Preprocessing Result"):
                        st.markdown("**Original Text**")
                        st.write(result["original_text"])

                        st.markdown("**Preprocessed Text**")
                        st.write(result["clean_text"])

                    st.caption(
                        "Confidence score merupakan probabilitas "
                        "keluaran model, bukan jaminan kebenaran "
                        "hasil prediksi."
                    )

            except Exception as e:
                st.error(
                    "Terjadi kesalahan saat melakukan analisis."
                )
                st.exception(e)


# ==================================================
# HALAMAN BATCH PREDICTION
# ==================================================
elif menu == "📁 Batch Prediction":
    show_hero(
        title="Batch Prediction",
        description="Analyze multiple reviews in a single process.",
        eyebrow="02 — BULK SENTIMENT ANALYSIS"
    )

    st.write(
        "Unggah file CSV atau Excel untuk melakukan "
        "analisis sentimen terhadap banyak ulasan sekaligus."
    )

    st.divider()

    # UPLOAD FILE
    uploaded_file = st.file_uploader(
        "Upload Review Dataset",
        type=["csv", "xlsx"],
        help="Format file yang didukung: CSV dan Excel (.xlsx)."
    )

    if uploaded_file is not None:

        try:
            # MEMBACA FILE
            extension = Path(uploaded_file.name).suffix.lower()

            if extension == ".csv":
                try:
                    df_upload = pd.read_csv(
                        uploaded_file,
                        sep=None,
                        engine="python",
                        encoding="utf-8-sig"
                    )
                except UnicodeDecodeError:
                    uploaded_file.seek(0)

                    df_upload = pd.read_csv(
                        uploaded_file,
                        sep=None,
                        engine="python",
                        encoding="cp1252"
                    )

            elif extension == ".xlsx":
                df_upload = pd.read_excel(
                    uploaded_file,
                    engine="openpyxl"
                )

            else:
                raise ValueError("Format file tidak didukung.")

            if df_upload.empty:
                st.warning("File tidak memiliki data ulasan.")

            else:
                st.success("File berhasil diunggah.")

                # INFORMASI FILE
                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Rows",
                    f"{len(df_upload):,}"
                )

                col2.metric(
                    "Total Columns",
                    len(df_upload.columns)
                )

                col3.metric(
                    "File Format",
                    extension.replace(".", "").upper()
                )

                # PREVIEW DATA
                st.subheader("Dataset Preview")

                st.dataframe(
                    df_upload.head(10),
                    hide_index=True,
                    use_container_width=True
                )

                st.caption("Menampilkan maksimal 10 baris pertama.")

                # PEMILIHAN KOLOM ULASAN
                st.subheader("Select Review Column")

                columns = df_upload.columns.tolist()

                default_index = 0

                for candidate in [
                    "content", "text", "review",
                    "ulasan", "komentar", "clean_text"
                ]:
                    if candidate in columns:
                        default_index = columns.index(candidate)
                        break

                selected_column = st.selectbox(
                    "Pilih kolom yang berisi teks ulasan",
                    options=columns,
                    index=default_index
                )

                st.caption(
                    f"Kolom yang akan dianalisis: {selected_column}"
                )

                # IDENTITAS FILE DAN KOLOM
                file_hash = hashlib.sha256(
                    uploaded_file.getvalue()
                ).hexdigest()

                signature = (file_hash, str(selected_column))

                st.divider()

                # TOMBOL ANALISIS
                if st.button(
                    "Analyze All Reviews",
                    type="primary",
                    use_container_width=True
                ):
                    st.session_state.batch_results = None
                    st.session_state.batch_filename = None
                    st.session_state.batch_signature = None

                    with st.spinner("Memuat model IndoBERT..."):
                        model, tokenizer, device = get_model()

                    progress_bar = st.progress(0)
                    progress_text = st.empty()

                    def update_progress(processed, total):
                        progress_bar.progress(processed / total)

                        progress_text.write(
                            f"Memproses {processed:,} "
                            f"dari {total:,} ulasan..."
                        )

                    # MENJALANKAN PREDIKSI MASSAL
                    results = predict_batch(
                        texts=df_upload[selected_column].tolist(),
                        model=model,
                        tokenizer=tokenizer,
                        device=device,
                        batch_size=8,
                        progress_callback=update_progress
                    )

                    # MENGGABUNGKAN DATA ASLI DAN HASIL
                    df_final = df_upload.reset_index(drop=True).copy()

                    for column in results.columns:
                        new_column = f"prediction_{column}"

                        while new_column in df_final.columns:
                            new_column = "_" + new_column

                        df_final[new_column] = results[column].values

                    # MENYIMPAN HASIL PREDIKSI
                    st.session_state.batch_results = df_final
                    st.session_state.batch_filename = uploaded_file.name
                    st.session_state.batch_signature = signature
                    st.session_state.batch_predictions = results

                    progress_text.empty()

                    st.success(
                        "Proses analisis sentimen selesai!"
                    )

                # MENAMPILKAN HASIL PREDIKSI
                if (
                    st.session_state.batch_results is not None
                    and st.session_state.batch_signature == signature
                ):
                    results = st.session_state.batch_predictions

                    total = len(results)

                    success = (
                        results["status"] == "Success"
                    ).sum()

                    invalid = (
                        results["status"] == "Invalid"
                    ).sum()

                    st.divider()
                    st.header("Batch Prediction Result")

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Total Reviews", f"{total:,}")
                    col2.metric("Successful", f"{success:,}")
                    col3.metric("Invalid", f"{invalid:,}")

                    if invalid > 0:
                        st.warning(
                            f"Terdapat {invalid:,} ulasan "
                            "yang tidak valid dan tidak diprediksi."
                        )

                    st.dataframe(
                        st.session_state.batch_results,
                        hide_index=True,
                        use_container_width=True
                    )

                    # DOWNLOAD HASIL PREDIKSI
                    st.divider()
                    st.subheader("Download Prediction Results")

                    st.write(
                        "Unduh seluruh data beserta hasil "
                        "analisis sentimen dalam format CSV."
                    )

                    csv_data = (
                        st.session_state.batch_results
                        .to_csv(index=False)
                        .encode("utf-8-sig")
                    )

                    original_filename = Path(
                        st.session_state.batch_filename
                    ).stem

                    st.download_button(
                        label="⬇️ Download Results (CSV)",
                        data=csv_data,
                        file_name=f"{original_filename}_sentiment_results.csv",
                        mime="text/csv",
                        type="primary",
                        use_container_width=True,
                        on_click="ignore"
                    )

        except Exception as e:
            st.error(
                "Terjadi kesalahan saat membaca "
                "atau menganalisis file."
            )
            st.exception(e)

    else:
        st.info(
            "Silakan unggah file CSV atau Excel "
            "untuk memulai analisis."
        )

# ==================================================
# HALAMAN DASHBOARD
# ==================================================

elif menu == "📊 Dashboard":
    show_hero(
        title="Sentiment Dashboard",
        description="Explore sentiment distribution and word frequencies.",
        eyebrow="03 — DATA VISUALIZATION"
    )

    st.write(
        "Visualisasi distribusi sentimen berdasarkan "
        "hasil Batch Prediction terakhir."
    )

    st.divider()

    if st.session_state.batch_results is None:
        st.info(
            "Silakan lakukan analisis pada halaman "
            "Batch Prediction terlebih dahulu."
        )

    else:
        results = st.session_state.batch_predictions.copy()

        valid_results = results[
            results["status"] == "Success"
        ]

        total = len(results)
        valid = len(valid_results)
        invalid = total - valid

        positive = (
            valid_results["sentiment"] == "positive"
        ).sum()

        negative = (
            valid_results["sentiment"] == "negative"
        ).sum()

        positive_pct = positive / valid * 100 if valid > 0 else 0
        negative_pct = negative / valid * 100 if valid > 0 else 0

        st.caption(
            f"Sumber data: {st.session_state.batch_filename}"
        )

        # RINGKASAN HASIL ANALISIS
        st.header("Sentiment Overview")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Reviews", f"{total:,}")
        col2.metric("Positive", f"{positive:,}")
        col3.metric("Negative", f"{negative:,}")
        col4.metric("Invalid", f"{invalid:,}")

        st.divider()

        if valid == 0:
            st.warning(
                "Tidak terdapat ulasan valid untuk divisualisasikan."
            )

        else:
            # PERSENTASE SENTIMEN
            col1, col2 = st.columns(2)

            col1.metric(
                "Positive Percentage",
                f"{positive_pct:.2f}%"
            )

            col2.metric(
                "Negative Percentage",
                f"{negative_pct:.2f}%"
            )

            st.caption(
                "Persentase dihitung berdasarkan ulasan valid."
            )

            distribution = pd.DataFrame({
                "Sentiment": ["Positive", "Negative"],
                "Total": [positive, negative]
            })

            sentiment_colors = {
                "Positive": "#22A06B",
                "Negative": "#DC5252"
            }

            st.divider()

            # VISUALISASI DISTRIBUSI SENTIMEN
            col_pie, col_bar = st.columns(2)

            with col_pie:
                st.subheader("Sentiment Distribution")

                fig_pie = px.pie(
                    distribution,
                    names="Sentiment",
                    values="Total",
                    hole=0.45,
                    color="Sentiment",
                    color_discrete_map=sentiment_colors
                )

                fig_pie.update_traces(
                    textposition="inside",
                    textinfo="percent+label"
                )

                st.plotly_chart(
                    fig_pie,
                    use_container_width=True
                )

            with col_bar:
                st.subheader("Sentiment Comparison")

                fig_bar = px.bar(
                    distribution,
                    x="Sentiment",
                    y="Total",
                    color="Sentiment",
                    text="Total",
                    color_discrete_map=sentiment_colors
                )

                fig_bar.update_layout(
                    showlegend=False,
                    yaxis_title="Total Reviews"
                )

                st.plotly_chart(
                    fig_bar,
                    use_container_width=True
                )

            
            # WORDCLOUD POSITIF DAN NEGATIF
            st.divider()
            st.header("WordCloud Analysis")

            st.write(
                "Visualisasi kata yang sering muncul "
                "berdasarkan kategori sentimen."
            )

            # STOPWORDS KHUSUS VISUALISASI
            stopwords = {
                "yang", "dan", "di", "ke", "dari",
                "ini", "itu", "untuk", "dengan",
                "saya", "aku", "kamu", "dia",
                "ada", "adalah", "pada", "atau",
                "juga", "sudah", "akan", "bisa",
                "karena", "kalau", "saja", "sama",
                "oleh", "sebagai", "dalam", "nya"
            }

            def show_wordcloud(sentiment, colormap):
                texts = valid_results.loc[
                    valid_results["sentiment"] == sentiment,
                    "clean_text"
                ].dropna()

                words = [
                    word
                    for text in texts
                    for word in str(text).split()
                    if word not in stopwords
                ]

                frequencies = Counter(words)

                if not frequencies:
                    st.info(
                        "Tidak terdapat kata yang cukup "
                        "untuk membuat WordCloud."
                    )
                    return

                wordcloud = WordCloud(
                    width=1000,
                    height=500,
                    background_color="white",
                    colormap=colormap,
                    max_words=100,
                    random_state=42
                ).generate_from_frequencies(frequencies)

                fig, ax = plt.subplots(figsize=(10, 5))

                ax.imshow(
                    wordcloud,
                    interpolation="bilinear"
                )

                ax.axis("off")

                st.pyplot(fig)
                plt.close(fig)

            col_positive, col_negative = st.columns(2)

            with col_positive:
                st.subheader("🟢 Positive WordCloud")
                show_wordcloud("positive", "Greens")

            with col_negative:
                st.subheader("🔴 Negative WordCloud")
                show_wordcloud("negative", "Reds")
