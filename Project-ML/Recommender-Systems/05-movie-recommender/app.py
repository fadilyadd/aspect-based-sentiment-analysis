"""
app.py — Movie Recommender System Streamlit App
Author: Fadil Iyad Rofid
Dataset: MovieLens 1M

Fitur:
  - Rekomendasi Top-K personalisasi (SVD + Content-Based)
  - Prediksi rating untuk user-film tertentu
  - Eksplorasi data (distribusi, statistik, genre)
  - Evaluasi model (RMSE, Precision@K, Recall@K)
  - Pencarian film & film serupa
  - Top-rated movies by genre
"""

import os
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json

# ─────────────────────────────────────────────────────────────
# Page Configuration
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Movie Recommender — MovieLens 1M",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS — Tema gelap profesional
st.markdown("""
<style>
    .stApp { background-color: #0e1117; color: #fafafa; }
    .reportview-container .main .block-container {
        padding-top: 2rem; padding-bottom: 2rem;
    }
    h1, h2, h3 { color: #00d4ff; }
    .metric-card {
        background: #161b22; border-radius: 8px; padding: 1rem;
        border: 1px solid #30363d; text-align: center;
    }
    .stDataFrame { background: #161b22; }
    div[data-testid="stExpander"] { background: #161b22; }
    .streamlit-expanderHeader { color: #fafafa; }
    .stMetric { background: #161b22; border-radius: 8px; padding: 0.75rem; }
    .stAlert { border-radius: 8px; }
    div[data-testid="stHorizontalBlock"] > div { padding: 0 4px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent.resolve()
MODEL_DIR = PROJECT_DIR / "models"
DATA_DIR = PROJECT_DIR / "data" / "raw"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"


# ─────────────────────────────────────────────────────────────
# Cached Data Loaders
# ─────────────────────────────────────────────────────────────
@st.cache_data
def load_raw_data():
    """Load data CSV langsung (tanpa model, untuk tampilan)."""
    data_dir = str(DATA_DIR)
    try:
        ratings = pd.read_csv(f"{data_dir}/ratings.csv")
        movies = pd.read_csv(f"{data_dir}/movies.csv")
        users = pd.read_csv(f"{data_dir}/users.csv")

        # Parse age group
        AGE_GROUPS = {1: "Under 18", 18: "18-24", 25: "25-34", 35: "35-44",
                      45: "45-49", 50: "50-55", 56: "56+"}
        OCCUPATIONS = {
            0: "other", 1: "academic", 2: "artist", 3: "clerical",
            4: "student", 5: "customer service", 6: "doctor",
            7: "executive", 8: "farmer", 9: "homemaker",
            10: "K-12 student", 11: "lawyer", 12: "programmer",
            13: "retired", 14: "sales", 15: "scientist",
            16: "self-employed", 17: "technician", 18: "tradesman",
            19: "unemployed", 20: "writer",
        }
        users["ageGroup"] = users["age"].map(AGE_GROUPS)
        users["occupationLabel"] = users["occupation"].map(OCCUPATIONS)

        return ratings, movies, users, None
    except FileNotFoundError as e:
        return None, None, None, str(e)


@st.cache_resource
def load_models():
    """Load semua model pre-trained."""
    try:
        svd = joblib.load(MODEL_DIR / "svd_model.pkl")
        tfidf = joblib.load(MODEL_DIR / "tfidf_vectorizer.pkl")
        genre_matrix = joblib.load(MODEL_DIR / "genre_matrix.pkl")
        movie_index = joblib.load(MODEL_DIR / "movie_index.pkl")
        movie_id_to_idx = joblib.load(MODEL_DIR / "movie_id_to_idx.pkl")
        return svd, tfidf, genre_matrix, movie_index, movie_id_to_idx, None
    except FileNotFoundError as e:
        return None, None, None, None, None, str(e)


@st.cache_data
def load_results():
    """Load hasil evaluasi."""
    try:
        with open(RESULTS_DIR / "metrics.json") as f:
            metrics = json.load(f)
        with open(RESULTS_DIR / "recommendation_examples.json") as f:
            rec_examples = json.load(f)
        return metrics, rec_examples, None
    except FileNotFoundError as e:
        return None, None, str(e)


# ─────────────────────────────────────────────────────────────
# Recommendation Engine
# ─────────────────────────────────────────────────────────────
def get_svd_prediction(svd_model, user_id, movie_id):
    """Prediksi rating SVD."""
    if svd_model is None:
        return None
    return svd_model.predict(user_id, movie_id).est


def get_similar_movies(movie_id, genre_matrix, movie_index, movie_id_to_idx, top_n=10):
    """Film serupa berdasarkan cosine similarity genre."""
    if movie_id not in movie_id_to_idx:
        return pd.DataFrame()
    idx = movie_id_to_idx[movie_id]
    movie_vec = genre_matrix[idx]
    sim_scores = cosine_similarity(movie_vec, genre_matrix).flatten()
    sim_indices = sim_scores.argsort()[::-1][1:top_n+1]
    results = movie_index.iloc[sim_indices][["movieId", "title", "genres", "year"]].copy()
    results["similarity"] = [sim_scores[i] for i in sim_indices]
    return results


def hybrid_recommend(user_id, ratings_df, movie_index, movie_id_to_idx,
                     genre_matrix, svd_model, top_k=10, alpha=0.7):
    """Hybrid recommendation untuk satu user."""
    rated = set(ratings_df[ratings_df["userId"] == user_id]["movieId"].values)
    all_movies = movie_index["movieId"].values

    # User profile
    user_ratings = ratings_df[ratings_df["userId"] == user_id]
    liked = user_ratings[user_ratings["rating"] >= 4.0]
    if liked.empty:
        liked = user_ratings.nlargest(10, "rating")
    if liked.empty:
        return pd.DataFrame()

    profile_vecs = []
    genre_dense = genre_matrix.toarray()
    for mid in liked["movieId"].values[:50]:
        if mid in movie_id_to_idx:
            profile_vecs.append(genre_dense[movie_id_to_idx[mid]])
    if not profile_vecs:
        return pd.DataFrame()
    user_profile = np.mean(profile_vecs, axis=0)

    results = []
    for mid in all_movies:
        if mid in rated:
            continue
        svd_score = get_svd_prediction(svd_model, user_id, mid)
        if mid in movie_id_to_idx:
            idx = movie_id_to_idx[mid]
            movie_vec = genre_dense[idx]
            dot = float(np.dot(user_profile, movie_vec))
            norm_p = float(np.linalg.norm(user_profile))
            norm_m = float(np.linalg.norm(movie_vec))
            content_score = dot / (norm_p * norm_m + 1e-9)
        else:
            content_score = 0.0
        svd_norm = (svd_score - 0.5) / 4.5 if svd_score else 0.0
        hybrid_score = alpha * svd_norm + (1 - alpha) * content_score
        results.append({
            "movieId": mid, "svd_score": svd_score,
            "content_score": content_score, "hybrid_score": hybrid_score,
        })

    results = sorted(results, key=lambda x: -x["hybrid_score"])[:top_k]
    df = pd.DataFrame(results)
    if not df.empty:
        df = df.merge(movie_index[["movieId", "title", "genres", "year"]], on="movieId")
    return df


# ─────────────────────────────────────────────────────────────
# Sidebar Navigation
# ─────────────────────────────────────────────────────────────
st.sidebar.title("🎬 Movie Recommender")
st.sidebar.markdown("**Author:** Fadil Iyad Rofid")
st.sidebar.markdown("**Dataset:** MovieLens 1M")
st.sidebar.markdown("---")

pages = {
    "🏠 Beranda": "home",
    "🎯 Rekomendasi": "recommend",
    "⭐ Prediksi Rating": "predict",
    "📊 Eksplorasi Data": "eda",
    "📈 Evaluasi Model": "evaluation",
    "🔍 Pencarian Film": "search",
}
selected = st.sidebar.radio("Navigasi", list(pages.keys()))
st.session_state["page"] = pages[selected]


# ═════════════════════════════════════════════════════════════
# HOME
# ═════════════════════════════════════════════════════════════
if st.session_state["page"] == "home":
    ratings, movies, users, data_err = load_raw_data()

    st.title("🎬 Sistem Rekomendasi Film")
    st.markdown("---")

    if data_err:
        st.error(f"⚠️ Dataset belum tersedia. Jalankan `python main.py` terlebih dahulu.")
        st.code("python main.py", language="bash")
    else:
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rating", f"{len(ratings):,}")
        col2.metric("Total Film", f"{len(movies):,}")
        col3.metric("Total User", f"{len(users):,}")
        col4.metric("Rating Rata-rata", f"{ratings['rating'].mean():.2f}")

        st.markdown("---")
        col_left, col_right = st.columns([2, 1])

        with col_left:
            st.markdown("""
            ### 🎯 Pendekatan Sistem Rekomendasi

            Sistem ini menggunakan **tiga pendekatan utama**:

            | Pendekatan | Algoritma | Penjelasan |
            |---|---|---|
            | **Collaborative Filtering** | SVD (Surprise) | Dekomposisi matriks rating → prediksi preferensi user |
            | **Content-Based** | TF-IDF + Cosine Sim | Kemiripan genre film berdasarkan profil user |
            | **Hybrid** | Weighted Average | Kombinasi optimal SVD + Content-Based (α=0.7) |

            ### 📊 Statistik Dataset MovieLens 1M
            """)
            # Dataset stats mini table
            n_users = ratings["userId"].nunique()
            n_movies = ratings["movieId"].nunique()
            sparsity = 1 - len(ratings) / (n_users * n_movies)

            stats_data = {
                "Metrik": ["Total Rating", "User Aktif", "Film Dirating",
                           "Rating Rata-rata", "Sparsity", "Rating/User (avg)"],
                "Nilai": [
                    f"{len(ratings):,}",
                    f"{n_users:,}",
                    f"{n_movies:,}",
                    f"{ratings['rating'].mean():.4f}",
                    f"{sparsity*100:.2f}%",
                    f"{len(ratings)/n_users:.1f}",
                ],
            }
            st.dataframe(pd.DataFrame(stats_data), hide_index=True, use_container_width=True)

        with col_right:
            # Rating distribution mini
            dist = ratings["rating"].value_counts().sort_index()
            st.markdown("### ⭐ Distribusi Rating")
            for r in [1, 2, 3, 4, 5]:
                count = dist.get(r, 0)
                pct = count / len(ratings) * 100
                st.markdown(f"  **{r}★** {count:,} ({pct:.1f}%)")
                st.progress(pct / 100)

            st.markdown("### 🏆 Top 3 Film Populer")
            top3 = (
                ratings.groupby("movieId")["rating"]
                .agg(["mean", "count"])
                .reset_index()
            )
            top3 = top3[top3["count"] >= 100].sort_values("mean", ascending=False).head(3)
            top3 = top3.merge(movies[["movieId", "title"]], on="movieId")
            for _, row in top3.iterrows():
                st.markdown(f"- {row['title'][:40]} (**★{row['mean']:.2f}**)")


# ═════════════════════════════════════════════════════════════
# RECOMMENDATIONS
# ═════════════════════════════════════════════════════════════
elif st.session_state["page"] == "recommend":
    st.title("🎯 Rekomendasi Film Personalisasi")
    st.markdown("Masukkan **User ID** untuk mendapatkan rekomendasi film yang dipersonalisasi "
                "berdasarkan histori rating Anda.")

    models = load_models()
    if models[-1]:
        st.error(f"⚠️ Model belum tersedia: {models[-1]}")
        st.info("💡 Jalankan `python main.py` terlebih dahulu untuk training model.")
    else:
        svd, tfidf, genre_matrix, movie_index, movie_id_to_idx, _ = models
        ratings, movies, users, _ = load_raw_data()

        col_uid, col_k, col_alpha = st.columns([1, 1, 1])
        with col_uid:
            max_user = int(ratings["userId"].max()) if ratings is not None else 6040
            user_id = st.number_input("User ID", min_value=1, max_value=max_user,
                                      value=1, step=1)
        with col_k:
            top_k = st.slider("Jumlah Rekomendasi (K)", 5, 50, 10)
        with col_alpha:
            alpha = st.slider("Bobot Hybrid (α)", 0.0, 1.0, 0.7, 0.05,
                               help="α=1.0 → SVD only, α=0.0 → Content-Based only")

        # User info
        if ratings is not None:
            user_ratings = ratings[ratings["userId"] == user_id]
            n_user_ratings = len(user_ratings)
            if n_user_ratings > 0:
                col_a, col_b = st.columns(2)
                with col_a:
                    st.metric("Rating oleh User Ini", f"{n_user_ratings:,}")
                with col_b:
                    st.metric("Rating Rata-rata User", f"{user_ratings['rating'].mean():.2f}")
            else:
                st.info("User ini belum memiliki rating. Menampilkan film populer.")

        if st.button("🔮 Dapatkan Rekomendasi", type="primary", use_container_width=True):
            with st.spinner("Menghitung rekomendasi hybrid..."):
                if ratings is None:
                    st.error("Data tidak tersedia.")
                else:
                    recs = hybrid_recommend(
                        user_id, ratings, movie_index, movie_id_to_idx,
                        genre_matrix, svd, top_k=top_k, alpha=alpha
                    )

                    if recs.empty:
                        st.warning("Tidak ada rekomendasi yang ditemukan.")
                    else:
                        # Format display
                        display = recs[["title", "genres", "year", "svd_score",
                                        "content_score", "hybrid_score"]].copy()
                        display.columns = ["Judul Film", "Genre", "Tahun",
                                          "SVD Score", "Content Score", "Hybrid Score"]
                        display["Rank"] = range(1, len(display) + 1)
                        display.insert(0, "Rank", display.pop("Rank"))
                        display["SVD Score"] = display["SVD Score"].apply(
                            lambda x: f"{x:.3f}" if x else "N/A")
                        display["Content Score"] = display["Content Score"].apply(
                            lambda x: f"{x:.3f}")
                        display["Hybrid Score"] = display["Hybrid Score"].apply(
                            lambda x: f"{x:.4f}")
                        display["Genre"] = display["Genre"].str.replace("|", ", ")
                        display["Tahun"] = display["Tahun"].apply(
                            lambda x: str(int(x)) if pd.notna(x) else "N/A")

                        st.success(f"🎬 {len(recs)} Rekomendasi untuk User {user_id}:")
                        st.dataframe(display, use_container_width=True, hide_index=True)

                        # Genre breakdown
                        with st.expander("📊 Distribusi Genre Rekomendasi"):
                            genre_series = recs["genres"].str.split("|").explode()
                            genre_counts = genre_series.value_counts().head(10)
                            st.bar_chart(genre_counts)


# ═════════════════════════════════════════════════════════════
# PREDICT RATING
# ═════════════════════════════════════════════════════════════
elif st.session_state["page"] == "predict":
    st.title("⭐ Prediksi Rating")
    st.markdown("Prediksi rating yang akan diberikan pengguna pada film tertentu.")

    models = load_models()
    if models[-1]:
        st.error(f"⚠️ Model belum tersedia: {models[-1]}")
        st.info("💡 Jalankan `python main.py` terlebih dahulu.")
    else:
        svd, _, _, movie_index, _, _ = models
        ratings, movies, _, _ = load_raw_data()

        col_uid, col_movie = st.columns([1, 2])
        with col_uid:
            max_user = int(ratings["userId"].max()) if ratings is not None else 6040
            uid = st.number_input("User ID", min_value=1, max_value=max_user, value=1)
        with col_movie:
            movie_options = movies["title"].tolist() if movies is not None else []
            selected_title = st.selectbox("Judul Film", options=movie_options,
                                          index=0 if movie_options else 0)

        if st.button("🔍 Prediksi Rating", type="primary"):
            if movies is not None:
                movie_row = movies[movies["title"] == selected_title]
                if not movie_row.empty:
                    mid = int(movie_row["movieId"].values[0])
                    genres = movie_row["genres"].values[0]

                    # Check actual rating if exists
                    actual = None
                    if ratings is not None:
                        actual_row = ratings[(ratings["userId"] == uid) &
                                            (ratings["movieId"] == mid)]
                        if not actual_row.empty:
                            actual = float(actual_row["rating"].values[0])

                    # SVD prediction
                    pred_rating = get_svd_prediction(svd, uid, mid)

                    col_p, col_a, col_g = st.columns(3)
                    with col_p:
                        st.metric("⭐ Prediksi Rating", f"{pred_rating:.3f}")
                    with col_a:
                        if actual:
                            st.metric("✓ Rating Sebenarnya", f"{actual:.1f}")
                        else:
                            st.metric("✓ Rating Sebenarnya", "Belum dirating")
                    with col_g:
                        st.metric("Genre", genres.replace("|", ", "))

                    # Visual gauge
                    st.markdown(f"""
                    ### Meter Rating
                    """)
                    if actual:
                        col1, col2 = st.columns(2)
                        with col1:
                            st.progress(min(pred_rating / 5, 1.0),
                                        text=f"Prediksi: {pred_rating:.2f}")
                        with col2:
                            st.progress(min(actual / 5, 1.0),
                                        text=f"Aktual: {actual:.1f}")
                    else:
                        st.progress(min(pred_rating / 5, 1.0),
                                    text=f"Prediksi: {pred_rating:.2f} / 5.0")
                else:
                    st.error("Film tidak ditemukan.")


# ═════════════════════════════════════════════════════════════
# EDA
# ═════════════════════════════════════════════════════════════
elif st.session_state["page"] == "eda":
    st.title("📊 Eksplorasi Data MovieLens 1M")

    ratings, movies, users, data_error = load_raw_data()

    if data_error:
        st.error(f"⚠️ {data_error}")
        st.info("💡 Jalankan `python main.py` untuk download dan memproses dataset.")
    else:
        # Stats overview
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Total Rating", f"{len(ratings):,}")
        col2.metric("Total Film", f"{len(movies):,}")
        col3.metric("Total User", f"{ratings['userId'].nunique():,}")
        col4.metric("Rating Rata-rata", f"{ratings['rating'].mean():.3f}")

        tab_dist, tab_genre, tab_popular, tab_demographics = st.tabs(
            ["📈 Distribusi Rating", "🎭 Genre", "🏆 Film Populer", "👤 Demografi"]
        )

        with tab_dist:
            st.subheader("Distribusi Rating MovieLens 1M")
            dist = ratings["rating"].value_counts().sort_index()
            dist_df = pd.DataFrame({
                "Rating": dist.index.astype(str) + " ⭐",
                "Jumlah": dist.values,
                "Persen (%)": (dist.values / len(ratings) * 100).round(2),
            })
            st.dataframe(dist_df, hide_index=True, use_container_width=True)
            st.bar_chart(dist, color="#00d4ff")

            # Rating over time
            df_ts = ratings.copy()
            df_ts["date"] = pd.to_datetime(df_ts["timestamp"], unit="s")
            df_ts["year_month"] = df_ts["date"].dt.to_period("M").astype(str)
            monthly = df_ts.groupby("year_month").size().reset_index(name="count")
            monthly.columns = ["Bulan", "Jumlah Rating"]
            st.line_chart(monthly.set_index("Bulan"))

        with tab_genre:
            st.subheader("Statistik Genre")
            # Genre counts
            genre_flat = movies["genres"].str.split("|").explode()
            genre_counts = genre_flat.value_counts()
            st.bar_chart(genre_counts, color="#ffd93d")
            st.dataframe(
                pd.DataFrame({"Genre": genre_counts.index,
                              "Jumlah Film": genre_counts.values}),
                hide_index=True, use_container_width=True
            )

            # Avg rating by genre
            genre_ratings = {}
            for g in genre_counts.index:
                movie_ids = movies[movies["genres"].str.contains(g, na=False)]["movieId"]
                r = ratings[ratings["movieId"].isin(movie_ids)]["rating"]
                if len(r) > 0:
                    genre_ratings[g] = round(r.mean(), 3)
            genre_rating_df = (
                pd.DataFrame.from_dict(genre_ratings, orient="index",
                                       columns=["Rating Rata-rata"])
                .sort_values("Rating Rata-rata", ascending=False)
            )
            st.bar_chart(genre_rating_df["Rating Rata-rata"], color="#ff6b6b")

        with tab_popular:
            st.subheader("Film dengan Rating Tertinggi")
            min_ratings = st.slider("Minimum jumlah rating", 50, 500, 100)
            top_movies = (
                ratings.groupby("movieId")["rating"]
                .agg(["mean", "count", "std"])
                .reset_index()
            )
            top_movies = top_movies[top_movies["count"] >= min_ratings]
            top_movies = top_movies.sort_values("mean", ascending=False).head(50)
            top_movies = top_movies.merge(
                movies[["movieId", "title", "genres"]], on="movieId"
            )
            top_movies.columns = ["movieId", "Rating Rata-rata", "Jumlah Rating",
                                  "Std", "Judul", "Genre"]
            top_movies["Genre"] = top_movies["Genre"].str.replace("|", ", ")
            st.dataframe(
                top_movies[["Judul", "Genre", "Rating Rata-rata", "Jumlah Rating"]],
                hide_index=True, use_container_width=True
            )

        with tab_demographics:
            st.subheader("Demografi User MovieLens 1M")
            col_g, col_a = st.columns(2)
            with col_g:
                st.markdown("**Gender**")
                gender_counts = users["gender"].value_counts()
                st.dataframe(
                    pd.DataFrame({
                        "Gender": ["Male (M)", "Female (F)"],
                        "Jumlah": [gender_counts.get("M", 0), gender_counts.get("F", 0)],
                        "Persen (%)": [round(gender_counts.get("M", 0)/len(users)*100, 1),
                                      round(gender_counts.get("F", 0)/len(users)*100, 1)],
                    }),
                    hide_index=True
                )
            with col_a:
                st.markdown("**Age Group**")
                age_counts = users["ageGroup"].value_counts().sort_index()
                st.dataframe(
                    pd.DataFrame({"Age Group": age_counts.index,
                                  "Jumlah": age_counts.values}),
                    hide_index=True
                )
                st.bar_chart(age_counts, color="#6bcb77")


# ═════════════════════════════════════════════════════════════
# EVALUATION
# ═════════════════════════════════════════════════════════════
elif st.session_state["page"] == "evaluation":
    st.title("📈 Evaluasi Model")
    metrics, rec_examples, eval_err = load_results()

    if eval_err:
        st.info(f"📌 Hasil evaluasi belum tersedia. Jalankan `python main.py`.")
    else:
        st.markdown("### Metrik Evaluasi Model SVD")
        st.markdown("""
        | Metrik | Formula | Penjelasan |
        |---|---|---|
        | **RMSE** | `√(Σ(pred-actual)²/N)` | Akurasi prediksi rating |
        | **MAE** | `Σ|pred-actual|/N` | Error absolut rata-rata |
        | **Precision@K** | `relevant∩recommended / K` | Ketepatan rekomendasi Top-K |
        | **Recall@K** | `relevant∩recommended / total_relevant` | Kelengkapan rekomendasi |
        | **NDCG@K** | `DCG/IDCG` | Gain kumulatif ternormalisasi |
        """)

        # Metrics display
        svd_metrics = metrics.get("svd", {})
        eval_data = metrics.get("evaluation", {})

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("CV RMSE", f"{svd_metrics.get('cv_rmse', 'N/A')}")
        col2.metric("CV MAE", f"{svd_metrics.get('cv_mae', 'N/A')}")
        col3.metric("Test RMSE", f"{svd_metrics.get('test_rmse', 'N/A')}")
        col4.metric("Test MAE", f"{svd_metrics.get('test_mae', 'N/A')}")

        st.markdown("---")

        # Precision/Recall/NDCG tables
        p_at_k = eval_data.get("precision_at_k", {})
        r_at_k = eval_data.get("recall_at_k", {})
        n_at_k = eval_data.get("ndcg_at_k", {})

        metrics_table = pd.DataFrame({
            "K": list(p_at_k.keys()),
            "Precision@K": list(p_at_k.values()),
            "Recall@K": [r_at_k.get(k, 0) for k in p_at_k.keys()],
            "NDCG@K": [n_at_k.get(k, 0) for k in p_at_k.keys()],
        })
        st.dataframe(metrics_table, hide_index=True, use_container_width=True)

        # Line charts
        k_vals = list(p_at_k.keys())
        col_prec, col_rec = st.columns(2)
        with col_prec:
            st.line_chart(
                pd.DataFrame({"Precision@K": list(p_at_k.values())},
                             index=k_vals)
            )
        with col_rec:
            st.line_chart(
                pd.DataFrame({"Recall@K": list(r_at_k.values())},
                             index=k_vals)
            )

        # Recommendation examples
        st.markdown("---")
        st.markdown("### 🎬 Contoh Rekomendasi Real")

        if rec_examples:
            user_ids = list(rec_examples.keys())[:3]
            for uid in user_ids:
                recs = rec_examples[uid]
                if recs:
                    df_rec = pd.DataFrame(recs)
                    df_rec["genres"] = df_rec["genres"].str.replace("|", ", ")
                    df_rec["rank"] = df_rec["rank"]
                    st.markdown(f"**User {uid}:**")
                    st.dataframe(
                        df_rec[["rank", "title", "genres", "year",
                                "svd_score", "hybrid_score"]],
                        hide_index=True, use_container_width=True
                    )
        else:
            st.info("Tidak ada contoh rekomendasi.")


# ═════════════════════════════════════════════════════════════
# SEARCH
# ═════════════════════════════════════════════════════════════
elif st.session_state["page"] == "search":
    st.title("🔍 Pencarian Film")
    st.markdown("Cari film dan temukan film-film serupa berdasarkan genre.")

    ratings, movies, _, data_error = load_raw_data()
    models = load_models()

    if data_error:
        st.error(f"⚠️ {data_error}")
    else:
        search_query = st.text_input("🔎 Cari judul film...",
                                      placeholder="Ketik judul film (misalnya: Star Wars)...")

        col_genre, col_min_count = st.columns([2, 1])
        with col_genre:
            genre_options = ["Semua"] + sorted(
                set(g for gs in movies["genres"].dropna()
                    for g in gs.split("|") if g)
            )
            selected_genre = st.selectbox("Filter Genre", options=genre_options)
        with col_min_count:
            min_ratings = st.slider("Min. rating count", 10, 500, 50)

        # Apply filters
        filtered = movies.copy()
        if search_query:
            filtered = filtered[
                filtered["title"].str.contains(search_query, case=False, na=False)
            ]
        if selected_genre != "Semua":
            filtered = filtered[
                filtered["genres"].str.contains(selected_genre, case=False, na=False)
            ]

        # Merge with rating stats
        rating_stats = (
            ratings.groupby("movieId")["rating"]
            .agg(["mean", "count"])
            .reset_index()
        )
        rating_stats.columns = ["movieId", "avg_rating", "n_ratings"]
        filtered = filtered.merge(rating_stats, on="movieId", how="left")
        filtered["avg_rating"] = filtered["avg_rating"].fillna(0)
        filtered["n_ratings"] = filtered["n_ratings"].fillna(0).astype(int)
        filtered = filtered.sort_values("n_ratings", ascending=False)

        st.dataframe(
            filtered[["title", "genres", "avg_rating", "n_ratings"]].head(50),
            hide_index=True, use_container_width=True
        )
        st.info(f"Ditemukan {len(filtered)} film.")

        # Similar movies
        if not filtered.empty:
            selected_movie = st.selectbox(
                "🎬 Pilih film untuk lihat film serupa:",
                options=filtered["title"].tolist()
            )
            movie_row = movies[movies["title"] == selected_movie]
            if not movie_row.empty and models[-1] is None:
                mid = int(movie_row["movieId"].values[0])
                svd, tfidf, genre_matrix, movie_index, movie_id_to_idx, _ = models
                similar = get_similar_movies(mid, genre_matrix, movie_index,
                                              movie_id_to_idx, top_n=10)
                if not similar.empty:
                    similar["genres"] = similar["genres"].str.replace("|", ", ")
                    similar.columns = ["movieId", "Judul", "Genre", "Tahun",
                                       "Similarity"]
                    st.markdown("**Film Serupa:**")
                    st.dataframe(similar[["Judul", "Genre", "Tahun", "Similarity"]],
                                 hide_index=True, use_container_width=True)
                else:
                    st.info("Tidak ada film serupa ditemukan.")


# ─────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────
st.sidebar.markdown("---")
st.sidebar.caption("© 2026 · Fadil Iyad Rofid · Movie Recommender System")
st.sidebar.markdown("---")
st.sidebar.markdown("**Quick Links**")
st.sidebar.markdown("- [GitHub](https://github.com/fadiliyadr)")
st.sidebar.markdown("- Dataset: [MovieLens 1M](https://grouplens.org/datasets/movielens/ml-1m/)")
