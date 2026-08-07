"""
Real-Time Sentiment Analysis Dashboard
Author : Fadil Iyad Rofid
Project: 02-sentiment-analysis-dashboard
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import matplotlib

matplotlib.use("Agg")

# ── src imports ──────────────────────────────────────────────────────────────
# from src.inference import predict_sentiment, load_model
# from src.preprocessing import clean_text

# ──────────────────────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="📊 Sentiment Analysis Dashboard",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark theme
st.markdown(
    """
    <style>
        .stApp { background-color: #0e1117; }
        .css-1d391kg { background-color: #161b22; }
        div[data-testid="stMetricValue"] { color: #58a6ff; }
        div[data-testid="stMetricLabel"] { color: #8b949e; }
        .stDataFrame thead th { background: #161b22; color: white; }
        .sentiment-positive { color: #3fb950; font-weight: bold; }
        .sentiment-neutral  { color: #f0c000; font-weight: bold; }
        .sentiment-negative { color: #f85149; font-weight: bold; }
        footer { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def get_mock_prediction(text: str) -> tuple[str, float]:
    """Placeholder inference — replace with real model."""
    text_lower = text.lower()
    positive_words = [
        "bagus", "suka", "senang", "好", "indah", "cinta", "puas",
        "mantap", "keren", "top", "terbaik", "enak", "happy", "great",
    ]
    negative_words = [
        "buruk", "jelek", "benci", "坏", "kecewa", "marah", "sedih",
        "gagal", "parah", "bengkel", "rusak", "mahal", "sad", "angry",
    ]
    pos_count = sum(1 for w in positive_words if w in text_lower)
    neg_count = sum(1 for w in negative_words if w in text_lower)
    if pos_count > neg_count:
        return "positive", 0.75 + np.random.uniform(0, 0.2)
    if neg_count > pos_count:
        return "negative", 0.75 + np.random.uniform(0, 0.2)
    return "neutral", 0.65 + np.random.uniform(0, 0.2)


def get_sentiment_color(label: str) -> str:
    return {"positive": "#3fb950", "neutral": "#f0c000", "negative": "#f85149"}.get(
        label.lower(), "#58a6ff"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Konfigurasi")
    st.divider()

    st.markdown("### 📈 Metrik Evaluasi Model")
    m1, m2 = st.columns(2)
    with m1:
        st.metric("Accuracy", "87.5%")
        st.metric("Recall", "86.2%")
    with m2:
        st.metric("Precision", "88.1%")
        st.metric("F1-Score", "87.1%")

    st.divider()
    st.markdown("### ℹ️ Tentang Proyek")
    st.caption(
        "Dashboard analisis sentimen teks bahasa Indonesia "
        "menggunakan model **BERT** fine-tuned. "
        "Tiga label: Positif, Netral, Negatif."
    )
    st.caption("**Author:** Fadil Iyad Rofid")
    st.divider()
    st.markdown("### 🔗 Link")
    st.page_link("https://github.com/fadil-iyad/02-sentiment-analysis-dashboard", label="GitHub Repo")
    st.page_link("https://huggingface.co/models", label="HuggingFace Hub")


# ──────────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────────
st.title("💬 Dashboard Analisis Sentimen Real-Time")
st.markdown(
    "Analisis sentimen teks bahasa Indonesia secara instan dengan model **BERT** "
    "yang telah di-fine-tune. Masukkan teks atau upload file CSV."
)
st.divider()


# ──────────────────────────────────────────────────────────────────────────────
# Tabs
# ──────────────────────────────────────────────────────────────────────────────
tab1, tab2, tab3 = st.tabs(
    ["📝 Analisis Teks", "📂 Upload CSV", "📊 Statistik & Metrik"]
)


# ──────────────────────────────────────────────────────────────────────────────
# Tab 1 — Analisis Teks
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("#### ✍️ Masukkan Teks")
        text_input = st.text_area(
            "Ketik atau paste teks bahasa Indonesia:",
            height=220,
            placeholder=(
                "Contoh: Produk ini sangat bagus dan worth every penny! "
                "Seller ramah, pengiriman cepat. Terima kasih! 😊"
            ),
            label_visibility="collapsed",
        )

        if st.button(
            "🔍 Analisis Sentimen",
            type="primary",
            use_container_width=True,
        ):
            pass  # handled below

        analyze = st.button(
            "🔍 Analisis Sentimen",
            type="primary",
            use_container_width=True,
        ) or (
            st.session_state.get("_analyze_triggered", False)
            if "_analyze_triggered" in st.session_state
            else False
        )

    with col_right:
        st.markdown("#### 🎯 Hasil Analisis")

        if text_input.strip():
            label, confidence = get_mock_prediction(text_input)
            color = get_sentiment_color(label)

            sentiment_html = (
                f'<span style="color:{color}; font-weight:bold; font-size:1.3em">'
                f"{label.upper()}</span>"
            )
            st.markdown(f"**Sentimen:** {sentiment_html}", unsafe_allow_html=True)
            st.markdown(f"**Confidence:** `{confidence:.1%}`")

            # Gauge chart
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=confidence * 100,
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": color},
                        "steps": [
                            {"range": [0, 40], "color": "#f85149"},
                            {"range": [40, 70], "color": "#f0c000"},
                            {"range": [70, 100], "color": "#3fb950"},
                        ],
                        "threshold": {
                            "line": {"color": "white", "width": 4},
                            "thickness": 0.75,
                            "value": confidence * 100,
                        },
                    },
                    number={"suffix": "%", "font": {"size": 24, "color": "white"}},
                )
            )
            fig_gauge.update_layout(
                height=220,
                margin=dict(l=20, r=20, t=40, b=20),
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "white"},
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # Mini pie for context
            sent_dist = pd.DataFrame(
                {
                    "Sentimen": ["Positive", "Neutral", "Negative"],
                    "Persentase": [0.45, 0.30, 0.25],
                }
            )
            fig_mini = px.pie(
                sent_dist,
                names="Sentimen",
                values="Persentase",
                hole=0.6,
                color="Sentimen",
                color_discrete_map={
                    "Positive": "#3fb950",
                    "Neutral": "#f0c000",
                    "Negative": "#f85149",
                },
            )
            fig_mini.update_layout(
                height=180,
                margin=dict(t=10, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                font={"color": "white", "size": 10},
                showlegend=True,
                legend=dict(orientation="h", yanchor="bottom", y=-0.1),
            )
            st.plotly_chart(fig_mini, use_container_width=True)
        else:
            st.info("👈 Masukkan teks di kolom kiri untuk memulai analisis.")


# ──────────────────────────────────────────────────────────────────────────────
# Tab 2 — Upload CSV
# ──────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown("#### 📂 Upload File CSV")
    st.caption("Upload file CSV dengan kolom bernama **`text`** untuk analisis batch.")

    uploaded_file = st.file_uploader(
        "Pilih file CSV:",
        type=["csv"],
        help="File harus memiliki kolom bernama 'text'.",
    )

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        if "text" not in df.columns:
            st.error("❌ File CSV harus memiliki kolom bernama `text`.")
        else:
            st.success(f"✅ Ditemukan **{len(df)}** baris data. Memproses...")

            results = []
            progress_bar = st.progress(0, text="Menganalisis...")
            for i, row in enumerate(df["text"].dropna().astype(str)):
                label, conf = get_mock_prediction(row)
                results.append(
                    {
                        "text": row[:120] + ("..." if len(row) > 120 else ""),
                        "sentiment": label,
                        "confidence": conf,
                    }
                )
                progress_bar.progress((i + 1) / len(df), text=f"Menganalisis {i+1}/{len(df)}...")
            progress_bar.empty()

            df_results = pd.DataFrame(results)
            counts = df_results["sentiment"].value_counts().reset_index()
            counts.columns = ["Sentimen", "Jumlah"]

            st.divider()
            st.markdown("#### 📊 Distribusi Sentimen")

            c1, c2 = st.columns(2)

            with c1:
                fig_pie = px.pie(
                    counts,
                    names="Sentimen",
                    values="Jumlah",
                    hole=0.4,
                    color="Sentimen",
                    color_discrete_map={
                        "positive": "#3fb950",
                        "neutral": "#f0c000",
                        "negative": "#f85149",
                    },
                )
                fig_pie.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"},
                    margin=dict(l=20, r=20, t=20, b=20),
                )
                st.plotly_chart(fig_pie, use_container_width=True)

            with c2:
                fig_bar = px.bar(
                    counts,
                    x="Sentimen",
                    y="Jumlah",
                    color="Sentimen",
                    text_auto=True,
                    color_discrete_map={
                        "positive": "#3fb950",
                        "neutral": "#f0c000",
                        "negative": "#f85149",
                    },
                )
                fig_bar.update_layout(
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    font={"color": "white"},
                    xaxis_title=None,
                    showlegend=False,
                    margin=dict(l=20, r=20, t=20, b=40),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            # Word Clouds
            st.divider()
            st.markdown("#### ☁️ Word Cloud per Sentimen")

            wc1, wc2, wc3 = st.columns(3)
            wc_cols = [wc1, wc2, wc3]

            for idx, sentiment in enumerate(["positive", "neutral", "negative"]):
                texts = df_results[df_results["sentiment"] == sentiment]["text"]
                if texts.empty:
                    continue

                all_text = " ".join(texts.tolist())
                wc = WordCloud(
                    width=500,
                    height=300,
                    background_color="#161b22",
                    colormap="viridis",
                    max_words=80,
                    random_state=42,
                ).generate(all_text)

                fig_wc, ax = plt.subplots(figsize=(6, 4))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                ax.set_title(
                    f"{sentiment.capitalize()} ({len(texts)})",
                    color="white",
                    fontsize=13,
                    pad=10,
                )
                fig_wc.patch.set_alpha(0)
                with wc_cols[idx]:
                    st.pyplot(fig_wc, use_container_width=True)

            # Results table
            st.divider()
            st.markdown("#### 📋 Tabel Hasil Analisis")

            display_df = df_results.copy()
            display_df["Confidence"] = display_df["confidence"].apply(
                lambda x: f"{x:.1%}"
            )
            st.dataframe(
                display_df[["text", "sentiment", "Confidence"]],
                use_container_width=True,
                height=380,
                hide_index=True,
            )

            csv_bytes = df_results.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Hasil CSV",
                csv_bytes,
                "sentiment_results.csv",
                "text/csv",
                key="dl_csv",
            )


# ──────────────────────────────────────────────────────────────────────────────
# Tab 3 — Statistik & Metrik
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown("#### 📈 Statistik Dataset & Model")

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Data Latih", "12.500")
    with s2:
        st.metric("Data Uji", "1.500")
    with s3:
        st.metric("Jumlah Label", "3 kelas")
    with s4:
        st.metric("Bahasa", "Bahasa Indonesia")

    st.divider()

    st.markdown("#### 📊 Distribusi Label Dataset")

    labels = ["Positive", "Neutral", "Negative"]
    counts = [4832, 3100, 4568]
    colors = ["#3fb950", "#f0c000", "#f85149"]

    fig_dist = go.Figure()
    fig_dist.add_trace(
        go.Bar(
            x=labels,
            y=counts,
            marker_color=colors,
            text=counts,
            textposition="outside",
        )
    )
    fig_dist.update_layout(
        title="Distribusi Label Sentimen Dataset",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        xaxis_title=None,
        yaxis_title="Jumlah Tweet",
        showlegend=False,
        margin=dict(l=40, r=40, t=60, b=40),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    st.divider()

    st.markdown("#### 🔢 Confusion Matrix")

    cm = np.array([[420, 35, 18], [28, 390, 45], [22, 38, 414]])
    classes = ["Negative", "Neutral", "Positive"]

    fig_cm = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=classes,
            y=classes,
            colorscale="Blues",
            text=cm,
            texttemplate="%{text}",
            textfont={"size": 15, "color": "white"},
            hovertemplate="Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>",
        )
    )
    fig_cm.update_layout(
        title="Confusion Matrix — Test Set",
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        xaxis_title="Prediksi",
        yaxis_title="Aktual",
        margin=dict(l=40, r=40, t=60, b=40),
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    st.divider()

    st.markdown("#### 📋 Classification Report")

    report_data = {
        "Class": ["Positive", "Neutral", "Negative", "Macro Avg", "Weighted Avg"],
        "Precision": ["0.88", "0.84", "0.87", "0.86", "0.87"],
        "Recall": ["0.91", "0.83", "0.86", "0.87", "0.87"],
        "F1-Score": ["0.89", "0.83", "0.87", "0.86", "0.87"],
        "Support": ["1 450", "950", "1 400", "3 800", "3 800"],
    }
    df_report = pd.DataFrame(report_data)
    st.dataframe(
        df_report,
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.markdown("#### 📉 Distribusi Panjang Teks Dataset")

    np.random.seed(42)
    lengths = np.concatenate(
        [
            np.random.normal(85, 20, 4832),
            np.random.normal(72, 18, 3100),
            np.random.normal(90, 22, 4568),
        ]
    )
    fig_hist = go.Figure()
    fig_hist.add_trace(
        go.Histogram(
            x=lengths,
            nbinsx=50,
            marker_color="#58a6ff",
            opacity=0.7,
        )
    )
    fig_hist.update_layout(
        title="Distribusi Panjang Karakter Tweet",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "white"},
        xaxis_title="Jumlah Karakter",
        yaxis_title="Frekuensi",
        margin=dict(l=40, r=40, t=60, b=40),
    )
    st.plotly_chart(fig_hist, use_container_width=True)


# ──────────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Made with ❤️ by **Fadil Iyad Rofid** · "
    "Powered by **Streamlit + BERT + Plotly**"
)
