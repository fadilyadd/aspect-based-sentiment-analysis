"""
main.py — Movie Recommender System Training Pipeline
Author: Fadil Iyad Rofid
Dataset: MovieLens 1M

Pipeline End-to-End:
  1. Download & Load MovieLens 1M
  2. EDA & Statistik Dataset
  3. Preprocessing & Train-Test Split
  4. SVD Collaborative Filtering (Surprise)
  5. Content-Based (TF-IDF + Cosine Similarity)
  6. Hybrid Recommender
  7. Evaluasi Komprehensif (RMSE, MAE, Precision@K, Recall@K, NDCG@K)
  8. Contoh Rekomendasi Real

Bahasa dokumentasi: Bahasa Indonesia
"""

import os
import sys
import json
import time
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import joblib

# ML
from surprise import SVD, Dataset, Reader, accuracy
from surprise.model_selection import train_test_split, cross_validate
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split as sk_train_test_split

# ─────────────────────────────────────────────────────────────
# Konfigurasi
# ─────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).parent.resolve()
DATA_DIR = PROJECT_DIR / "data" / "raw"
MODEL_DIR = PROJECT_DIR / "models"
RESULTS_DIR = PROJECT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

SVD_PARAMS = {
    "n_factors": 100,
    "n_epochs": 25,
    "lr_all": 0.005,
    "reg_all": 0.02,
}
HYBRID_ALPHA = 0.7
TOP_K = 10
RANDOM_STATE = 42

# Visualisasi tema gelap
plt.style.use("dark_background")
sns.set_palette("husl")
COLORS = {"primary": "#00d4ff", "secondary": "#ff6b6b",
          "accent": "#ffd93d", "success": "#6bcb77", "muted": "#8b949e"}
matplotlib.rcParams.update({
    "figure.facecolor": "#0e1117", "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d", "axes.labelcolor": "#fafafa",
    "text.color": "#fafafa", "xtick.color": "#8b949e",
    "ytick.color": "#8b949e", "grid.color": "#21262d",
    "font.size": 10, "axes.titlesize": 12,
})

# ─────────────────────────────────────────────────────────────
# Logging
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore")


# ═════════════════════════════════════════════════════════════
# STEP 0: Download Dataset
# ═════════════════════════════════════════════════════════════
def step0_download():
    """Download & extract MovieLens 1M dari GroupLens."""
    logger.info("=" * 62)
    logger.info("[0/7] DOWNLOAD DATASET MovieLens 1M")
    logger.info("=" * 62)
    sys.path.insert(0, str(PROJECT_DIR / "data"))
    from download import main as download_main
    stats = download_main()
    return stats


# ═════════════════════════════════════════════════════════════
# STEP 1: Load & Validate Data
# ═════════════════════════════════════════════════════════════
def step1_load():
    """Load ratings, movies, users + cleaning."""
    logger.info("=" * 62)
    logger.info("[1/7] MEMUAT & MEMBERSIHKAN DATASET")
    logger.info("=" * 62)
    sys.path.insert(0, str(PROJECT_DIR / "data"))
    from loader import load_all, clean_ratings, add_genre_features, dataset_stats

    ratings, movies, users = load_all(DATA_DIR)
    ratings = clean_ratings(ratings)
    movies = add_genre_features(movies)

    stats = dataset_stats(ratings, movies, users)

    logger.info(f"  Ratings  : {len(ratings):,} baris (setelah cleaning)")
    logger.info(f"  Movies   : {len(movies):,} film")
    logger.info(f"  Users    : {len(users):,} user")
    logger.info(f"  Rating avg: {stats['rating_mean']:.4f} ± {stats['rating_std']:.4f}")
    logger.info(f"  Sparsity : {stats['sparsity']:.4f} ({stats['sparsity']*100:.2f}% kosong)")
    logger.info(f"  Coverage : {stats['coverage']:.6f}")

    return ratings, movies, users, stats


# ═════════════════════════════════════════════════════════════
# STEP 2: Statistik Dataset
# ═════════════════════════════════════════════════════════════
def step2_statistics(ratings, movies, users, stats):
    """Tampilkan statistik komprehensif dataset."""
    logger.info("=" * 62)
    logger.info("[2/7] STATISTIK DATASET")
    logger.info("=" * 62)

    # Rating distribution
    logger.info("\n── Distribusi Rating ──")
    dist = ratings["rating"].value_counts().sort_index()
    for r, c in dist.items():
        pct = c / len(ratings) * 100
        bar = "█" * int(pct / 2)
        logger.info(f"  {r:.1f} ★ : {c:>8,} ({pct:5.2f}%) {bar}")

    # Top genres
    logger.info("\n── Top 10 Genre ──")
    genre_counts = {}
    for g_str in movies["genres"]:
        if pd.isna(g_str) or g_str == "(no genres listed)":
            continue
        for g in g_str.split("|"):
            genre_counts[g] = genre_counts.get(g, 0) + 1
    for i, (g, c) in enumerate(sorted(genre_counts.items(), key=lambda x: -x[1])[:10], 1):
        logger.info(f"  {i:2d}. {g:<20s}: {c:>5,} film")

    # User demographics
    logger.info("\n── Demografi User ──")
    gender_dist = users["gender"].value_counts()
    logger.info(f"  Male   : {(users['gender']=='M').sum():,} ({(users['gender']=='M').mean()*100:.1f}%)")
    logger.info(f"  Female : {(users['gender']=='F').sum():,} ({(users['gender']=='F').mean()*100:.1f}%)")

    age_dist = users["ageGroup"].value_counts().sort_index()
    logger.info("  Age Group:")
    for ag, cnt in age_dist.items():
        logger.info(f"    {str(ag):<15s}: {cnt:>5,} user")

    # Most active users
    user_act = ratings.groupby("userId").size().sort_values(ascending=False)
    logger.info(f"\n── Top 5 User Paling Aktif ──")
    for uid, cnt in user_act.head(5).items():
        avg_r = ratings[ratings["userId"] == uid]["rating"].mean()
        logger.info(f"  User {uid}: {cnt:,} rating, avg={avg_r:.2f}")

    # Top movies
    logger.info(f"\n── Top 10 Film Rating Tertinggi (min 100 rating) ──")
    top = (
        ratings.groupby("movieId")["rating"]
        .agg(["mean", "count"])
        .reset_index()
    )
    top = top[top["count"] >= 100].sort_values("mean", ascending=False).head(10)
    top = top.merge(movies[["movieId", "title"]], on="movieId")
    for i, row in top.iterrows():
        logger.info(f"  {row['title']:<50s} ★{row['mean']:.2f} ({row['count']:,}x)")

    # Save stats
    with open(RESULTS_DIR / "dataset_stats.json", "w") as f:
        json.dump(stats, f, indent=2)

    return stats


# ═════════════════════════════════════════════════════════════
# STEP 3: SVD Collaborative Filtering
# ═════════════════════════════════════════════════════════════
def step3_svd(ratings):
    """Training SVD dengan Surprise library."""
    logger.info("=" * 62)
    logger.info("[3/7] SVD COLLABORATIVE FILTERING (Surprise)")
    logger.info("=" * 62)

    # Prepare data for Surprise
    reader = Reader(rating_scale=(0.5, 5.0))
    data = Dataset.load_from_df(
        ratings[["userId", "movieId", "rating"]], reader
    )

    # Train-test split (80-20)
    trainset, testset = train_test_split(data, test_size=0.2,
                                          random_state=RANDOM_STATE)
    logger.info(f"  Trainset: {trainset.n_ratings:,} ratings | {trainset.n_users} users | {trainset.n_items} items")
    logger.info(f"  Testset : {len(testset):,} ratings")

    # Cross-validation dulu (3-fold untuk cepat)
    logger.info("\n── Cross-Validation (3-Fold) ──")
    svd_cv = SVD(**SVD_PARAMS, random_state=RANDOM_STATE)
    cv_results = cross_validate(svd_cv, data, measures=["RMSE", "MAE"], cv=3,
                                 verbose=True, n_jobs=1)
    cv_rmse = float(np.mean(cv_results["test_rmse"]))
    cv_mae = float(np.mean(cv_results["test_mae"]))
    logger.info(f"  CV RMSE : {cv_rmse:.4f} ± {np.std(cv_results['test_rmse']):.4f}")
    logger.info(f"  CV MAE  : {cv_mae:.4f} ± {np.std(cv_results['test_mae']):.4f}")

    # Training final model
    logger.info(f"\n── Training Final SVD (n_epochs={SVD_PARAMS['n_epochs']}) ──")
    t0 = time.time()
    svd_model = SVD(**SVD_PARAMS, random_state=RANDOM_STATE)
    svd_model.fit(trainset)
    train_time = time.time() - t0
    logger.info(f"  Training selesai dalam {train_time:.1f} detik")

    # Evaluation on test set
    logger.info("\n── Evaluasi Test Set ──")
    predictions = svd_model.test(testset)
    rmse = accuracy.rmse(predictions, verbose=False)
    mae = accuracy.mae(predictions, verbose=False)
    logger.info(f"  Test RMSE: {rmse:.4f}")
    logger.info(f"  Test MAE : {mae:.4f}")

    # Save model
    joblib.dump(svd_model, MODEL_DIR / "svd_model.pkl")
    logger.info(f"  ✓ Model tersimpan: models/svd_model.pkl")

    return svd_model, {
        "cv_rmse": round(cv_rmse, 4),
        "cv_mae": round(cv_mae, 4),
        "cv_rmse_std": round(float(np.std(cv_results["test_rmse"])), 4),
        "cv_mae_std": round(float(np.std(cv_results["test_mae"])), 4),
        "test_rmse": round(rmse, 4),
        "test_mae": round(mae, 4),
        "n_factors": SVD_PARAMS["n_factors"],
        "n_epochs": SVD_PARAMS["n_epochs"],
        "train_time_sec": round(train_time, 1),
    }


# ═════════════════════════════════════════════════════════════
# STEP 4: Content-Based (TF-IDF)
# ═════════════════════════════════════════════════════════════
def step4_content_based(movies):
    """TF-IDF pada genre + cosine similarity."""
    logger.info("=" * 62)
    logger.info("[4/7] CONTENT-BASED FILTERING (TF-IDF)")
    logger.info("=" * 62)

    # Genre string untuk TF-IDF
    def genre_string(g_list):
        if not g_list:
            return "unknown"
        return " ".join(g_list)

    movies_feat = movies.copy()
    movies_feat["genres_tfidf"] = movies_feat["genreList"].apply(genre_string)

    # TF-IDF vectorizer
    tfidf = TfidfVectorizer(
        stop_words="english",
        max_features=500,
        ngram_range=(1, 1),
    )
    genre_matrix = tfidf.fit_transform(movies_feat["genres_tfidf"])
    logger.info(f"  TF-IDF matrix: {genre_matrix.shape} (film × fitur)")

    # Movie index mapping
    movie_index = movies_feat[["movieId", "title", "genres", "year"]].copy()
    movie_index = movie_index.reset_index(drop=True)
    movie_id_to_idx = {mid: i for i, mid in enumerate(movie_index["movieId"])}
    idx_to_movie_id = {i: mid for mid, i in movie_id_to_idx.items()}

    # Save artifacts
    joblib.dump(tfidf, MODEL_DIR / "tfidf_vectorizer.pkl")
    joblib.dump(genre_matrix, MODEL_DIR / "genre_matrix.pkl")
    joblib.dump(movie_index, MODEL_DIR / "movie_index.pkl")
    joblib.dump(movie_id_to_idx, MODEL_DIR / "movie_id_to_idx.pkl")
    joblib.dump(idx_to_movie_id, MODEL_DIR / "idx_to_movie_id.pkl")

    logger.info(f"  ✓ TF-IDF vectorizer : models/tfidf_vectorizer.pkl")
    logger.info(f"  ✓ Genre matrix      : models/genre_matrix.pkl ({genre_matrix.shape})")
    logger.info(f"  ✓ Movie index       : models/movie_index.pkl ({len(movie_index):,} film)")
    logger.info(f"  ✓ Fitur genre aktif : {tfidf.get_feature_names_out()[:15].tolist()}...")

    return tfidf, genre_matrix, movie_index, movie_id_to_idx


# ═════════════════════════════════════════════════════════════
# STEP 5: Hybrid Recommender
# ═════════════════════════════════════════════════════════════
def step5_hybrid(svd_model, tfidf, genre_matrix, movie_index, movie_id_to_idx, ratings):
    """Hybrid: SVD + Content-Based scoring."""
    logger.info("=" * 62)
    logger.info("[5/7] HYBRID RECOMMENDER")
    logger.info("=" * 62)

    def get_svd_prediction(user_id, movie_id, model):
        """Prediksi rating SVD."""
        pred = model.predict(user_id, movie_id)
        return pred.est

    def get_content_score(movie_id, genre_matrix, movie_id_to_idx):
        """Cosine similarity terhadap profil genre user."""
        if movie_id not in movie_id_to_idx:
            return 0.0
        idx = movie_id_to_idx[movie_id]
        return float(genre_matrix[idx].mean())

    def build_user_profile(user_id, ratings_df, movies_df,
                            genre_matrix, movie_id_to_idx, rated_threshold=4.0):
        """Profil genre user = centroid genre film yang dirating tinggi."""
        user_ratings = ratings_df[
            (ratings_df["userId"] == user_id) & (ratings_df["rating"] >= rated_threshold)
        ]
        if user_ratings.empty:
            user_ratings = ratings_df[ratings_df["userId"] == user_id].nlargest(
                10, "rating")
        if user_ratings.empty:
            return None

        movie_ids = user_ratings["movieId"].values
        genre_vectors = []
        genre_dense = genre_matrix.toarray()
        for mid in movie_ids:
            if mid in movie_id_to_idx:
                genre_vectors.append(genre_dense[movie_id_to_idx[mid]])
        if not genre_vectors:
            return None
        profile = np.mean(np.stack(genre_vectors), axis=0)
        return profile

    def hybrid_recommend(user_id, top_k, alpha, ratings_df, movies_df,
                          svd_model, genre_matrix, movie_id_to_idx, movie_index):
        """Rekomendasi hybrid untuk satu user."""
        # Film yang sudah dirating user
        rated = set(ratings_df[ratings_df["userId"] == user_id]["movieId"].values)
        all_movies = movie_index["movieId"].values

        # Bangun user profile
        user_profile = build_user_profile(
            user_id, ratings_df, movies_df, genre_matrix, movie_id_to_idx
        )

        # Konversi genre_matrix ke dense (sekali saja untuk performa)
        genre_dense = genre_matrix.toarray()

        results = []
        for mid in all_movies:
            if mid in rated:
                continue
            svd_score = get_svd_prediction(user_id, mid, svd_model)
            if mid in movie_id_to_idx:
                idx = movie_id_to_idx[mid]
                movie_vec = genre_dense[idx]
                if user_profile is not None:
                    dot = float(np.dot(user_profile, movie_vec))
                    norm_p = float(np.linalg.norm(user_profile))
                    norm_m = float(np.linalg.norm(movie_vec))
                    content_score = dot / (norm_p * norm_m + 1e-9)
                else:
                    content_score = float(movie_vec.mean())
            else:
                content_score = 0.0
            # Hybrid
            # Normalisasi SVD score ke 0-1 range
            svd_norm = (svd_score - 0.5) / 4.5
            hybrid_score = alpha * svd_norm + (1 - alpha) * content_score
            results.append({
                "movieId": mid,
                "hybrid_score": hybrid_score,
                "svd_score": svd_score,
                "content_score": content_score,
            })

        results = sorted(results, key=lambda x: -x["hybrid_score"])[:top_k]
        results_df = pd.DataFrame(results)
        if not results_df.empty:
            results_df = results_df.merge(movie_index[["movieId", "title", "genres", "year"]],
                                           on="movieId")
        return results_df

    # Simpan config
    hybrid_config = {
        "alpha": HYBRID_ALPHA,
        "svd_model_path": str(MODEL_DIR / "svd_model.pkl"),
        "content_model_path": str(MODEL_DIR / "genre_matrix.pkl"),
        "movie_index_path": str(MODEL_DIR / "movie_index.pkl"),
        "movie_id_to_idx_path": str(MODEL_DIR / "movie_id_to_idx.pkl"),
    }
    joblib.dump(hybrid_config, MODEL_DIR / "hybrid_config.pkl")
    logger.info(f"  ✓ Hybrid config tersimpan (α={HYBRID_ALPHA})")

    return hybrid_recommend


# ═════════════════════════════════════════════════════════════
# STEP 6: Evaluasi Komprehensif
# ═════════════════════════════════════════════════════════════
def step6_evaluation(svd_model, svd_metrics, ratings, movies):
    """Hitung Precision@K, Recall@K, NDCG@K."""
    logger.info("=" * 62)
    logger.info("[6/7] EVALUASI KOMPREHENSIF")
    logger.info("=" * 62)

    # Sample 500 user untuk evaluasi (untuk performa)
    sample_users = ratings["userId"].drop_duplicates().sample(
        n=min(500, ratings["userId"].nunique()), random_state=RANDOM_STATE
    )
    test_ratings = ratings[ratings["userId"].isin(sample_users)]

    # Train-test split
    train_df, test_df = sk_train_test_split(
        test_ratings, test_size=0.2, random_state=RANDOM_STATE
    )

    # Ground truth: film yang dirating ≥ 4 oleh user di test set
    relevant = (
        test_df[test_df["rating"] >= 4.0]
        .groupby("userId")["movieId"]
        .apply(set)
        .to_dict()
    )

    k_values = [5, 10, 20, 50]
    eval_results = {"precision_at_k": {}, "recall_at_k": {}, "ndcg_at_k": {}}

    for k in k_values:
        precisions, recalls, ndcgs = [], [], []

        for uid in relevant.keys():
            # Top-K rekomendasi dari model SVD
            user_train = train_df[train_df["userId"] == uid]
            rated = set(user_train["movieId"].values)
            all_movies = movies["movieId"].values

            scores = []
            for mid in all_movies:
                if mid not in rated:
                    scores.append((mid, svd_model.predict(uid, mid).est))
            scores.sort(key=lambda x: -x[1])
            top_k_movies = set([mid for mid, _ in scores[:k]])

            tp = len(top_k_movies & relevant[uid])
            prec = tp / k
            rec = tp / len(relevant[uid]) if relevant[uid] else 0

            # NDCG
            dcg = sum(
                1.0 / np.log2(idx + 2)
                for idx, (mid, _) in enumerate(scores[:k])
                if mid in relevant[uid]
            )
            idcg = sum(
                1.0 / np.log2(idx + 2)
                for idx in range(min(k, len(relevant[uid])))
            )
            ndcg = dcg / idcg if idcg > 0 else 0

            precisions.append(prec)
            recalls.append(rec)
            ndcgs.append(ndcg)

        eval_results["precision_at_k"][k] = round(float(np.mean(precisions)), 4)
        eval_results["recall_at_k"][k] = round(float(np.mean(recalls)), 4)
        eval_results["ndcg_at_k"][k] = round(float(np.mean(ndcgs)), 4)

        logger.info(f"  K={k:2d} → Precision@{k}: {eval_results['precision_at_k'][k]:.4f}  "
                    f"Recall@{k}: {eval_results['recall_at_k'][k]:.4f}  "
                    f"NDCG@{k}: {eval_results['ndcg_at_k'][k]:.4f}")

    # Plot metrik
    _plot_evaluation_metrics(eval_results, svd_metrics)

    # Simpan metrics
    all_metrics = {
        "svd": {
            "cv_rmse": svd_metrics["cv_rmse"],
            "cv_mae": svd_metrics["cv_mae"],
            "test_rmse": svd_metrics["test_rmse"],
            "test_mae": svd_metrics["test_mae"],
        },
        "evaluation": eval_results,
    }
    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    metrics_df = pd.DataFrame([
        {"Model": "SVD (Surprise)", "Metric": k,
         "Value": v}
        for metric_dict in [eval_results["precision_at_k"],
                            eval_results["recall_at_k"],
                            eval_results["ndcg_at_k"]]
        for k, v in metric_dict.items()
    ])
    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)

    logger.info(f"  ✓ Metrics tersimpan: results/metrics.csv & results/metrics.json")
    return eval_results


def _plot_evaluation_metrics(eval_results, svd_metrics):
    """Plot metrik evaluasi."""
    k_values = list(eval_results["precision_at_k"].keys())
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Precision@K
    axes[0].plot(k_values, list(eval_results["precision_at_k"].values()),
                 marker="o", color=COLORS["primary"], linewidth=2, markersize=8)
    axes[0].set_xlabel("K")
    axes[0].set_ylabel("Precision@K")
    axes[0].set_title("Precision@K vs K")
    axes[0].grid(True, alpha=0.3)
    for i, v in enumerate(eval_results["precision_at_k"].values()):
        axes[0].annotate(f"{v:.4f}", (k_values[i], v),
                          textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    # Recall@K
    axes[1].plot(k_values, list(eval_results["recall_at_k"].values()),
                 marker="s", color=COLORS["secondary"], linewidth=2, markersize=8)
    axes[1].set_xlabel("K")
    axes[1].set_ylabel("Recall@K")
    axes[1].set_title("Recall@K vs K")
    axes[1].grid(True, alpha=0.3)
    for i, v in enumerate(eval_results["recall_at_k"].values()):
        axes[1].annotate(f"{v:.4f}", (k_values[i], v),
                          textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    # NDCG@K
    axes[2].plot(k_values, list(eval_results["ndcg_at_k"].values()),
                 marker="^", color=COLORS["accent"], linewidth=2, markersize=8)
    axes[2].set_xlabel("K")
    axes[2].set_ylabel("NDCG@K")
    axes[2].set_title("NDCG@K vs K")
    axes[2].grid(True, alpha=0.3)
    for i, v in enumerate(eval_results["ndcg_at_k"].values()):
        axes[2].annotate(f"{v:.4f}", (k_values[i], v),
                          textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)

    plt.suptitle("SVD Collaborative Filtering — Evaluation Metrics", fontsize=14, y=1.02)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "precision_recall_ndcg.png", dpi=150, bbox_inches="tight")
    plt.close()

    # RMSE comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    labels = ["CV RMSE", "Test RMSE", "CV MAE", "Test MAE"]
    values = [svd_metrics["cv_rmse"], svd_metrics["test_rmse"],
              svd_metrics["cv_mae"], svd_metrics["test_mae"]]
    colors_bar = [COLORS["primary"], COLORS["secondary"],
                 COLORS["accent"], COLORS["success"]]
    bars = ax.bar(labels, values, color=colors_bar, edgecolor="none", alpha=0.85)
    for bar in bars:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                f"{h:.4f}", ha="center", va="bottom", fontsize=10)
    ax.set_ylabel("Error")
    ax.set_title("SVD Model — RMSE & MAE")
    ax.set_ylim(0, max(values) * 1.2)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "rmse_mae_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  ✓ Plot tersimpan: results/plots/")


# ═════════════════════════════════════════════════════════════
# STEP 7: Contoh Rekomendasi Real
# ═════════════════════════════════════════════════════════════
def step7_recommendations(svd_model, hybrid_recommend, ratings, movies, movie_index,
                            movie_id_to_idx, genre_matrix, eval_results):
    """Tampilkan contoh rekomendasi real untuk sample users."""
    logger.info("=" * 62)
    logger.info("[7/7] CONTOH REKOMENDASI REAL")
    logger.info("=" * 62)

    # Pilih 3 sample users (aktif, sedang, kurang aktif)
    user_counts = ratings.groupby("userId").size().sort_values(ascending=False)
    sample_user_ids = [
        user_counts.index[0],     # paling aktif
        user_counts.index[len(user_counts)//2],  # sedang
        user_counts.index[-10],   # kurang aktif
    ]

    rec_examples = {}

    for uid in sample_user_ids:
        n_ratings = int(user_counts.get(uid, 0))
        user_avg = ratings[ratings["userId"] == uid]["rating"].mean()
        logger.info(f"\n── Rekomendasi untuk User {uid} ({n_ratings:,} rating, avg={user_avg:.2f}) ──")

        # Hybrid recommendations
        recs = hybrid_recommend(
            user_id=uid, top_k=10, alpha=HYBRID_ALPHA,
            ratings_df=ratings, movies_df=movies,
            svd_model=svd_model, genre_matrix=genre_matrix,
            movie_id_to_idx=movie_id_to_idx, movie_index=movie_index
        )

        if recs.empty:
            logger.info(f"  Tidak ada rekomendasi (user mungkin baru).")
            rec_examples[str(uid)] = []
            continue

        rec_examples[str(uid)] = []
        for i, row in recs.iterrows():
            rank = len(rec_examples[str(uid)]) + 1
            title = row["title"][:55] + ("..." if len(row["title"]) > 55 else "")
            genres = row["genres"].replace("|", ", ")
            svd_s = row["svd_score"]
            hybrid_s = row["hybrid_score"]
            logger.info(f"  {rank:2d}. {title}")
            logger.info(f"       Genre: {genres}")
            logger.info(f"       SVD: {svd_s:.3f} | Hybrid: {hybrid_s:.3f}")
            rec_examples[str(uid)].append({
                "rank": rank, "movieId": int(row["movieId"]),
                "title": row["title"], "genres": row["genres"],
                "year": int(row["year"]) if pd.notna(row["year"]) else None,
                "svd_score": round(float(svd_s), 4),
                "hybrid_score": round(float(hybrid_s), 4),
            })

    # Top-rated movies overview
    logger.info(f"\n── Top 20 Film dengan Rating Tertinggi (min 200 rating) ──")
    top = (
        ratings.groupby("movieId")["rating"]
        .agg(["mean", "count", "std"])
        .reset_index()
    )
    top = top[top["count"] >= 200].sort_values("mean", ascending=False).head(20)
    top = top.merge(movies[["movieId", "title", "genres"]], on="movieId")
    for i, row in top.iterrows():
        logger.info(f"  ★{row['mean']:.2f} ({row['count']:,}x) {row['title'][:55]}")

    # Save examples
    with open(RESULTS_DIR / "recommendation_examples.json", "w", encoding="utf-8") as f:
        json.dump(rec_examples, f, indent=2, ensure_ascii=False)
    logger.info(f"\n  ✓ Contoh tersimpan: results/recommendation_examples.json")

    return rec_examples


# ═════════════════════════════════════════════════════════════
# MAIN
# ═════════════════════════════════════════════════════════════
def main():
    t_start = time.time()

    logger.info("=" * 62)
    logger.info("🎬 MOVIE RECOMMENDER — TRAINING PIPELINE")
    logger.info("   MovieLens 1M | SVD + TF-IDF + Hybrid")
    logger.info("   Author: Fadil Iyad Rofid")
    logger.info("=" * 62)

    # ── 0: Download ──────────────────────────────────────────
    download_stats = step0_download()

    # ── 1: Load ─────────────────────────────────────────────
    ratings, movies, users, stats = step1_load()

    # ── 2: Statistics ────────────────────────────────────────
    step2_statistics(ratings, movies, users, stats)

    # ── 3: SVD ───────────────────────────────────────────────
    svd_model, svd_metrics = step3_svd(ratings)

    # ── 4: Content-Based ─────────────────────────────────────
    tfidf, genre_matrix, movie_index, movie_id_to_idx = step4_content_based(movies)

    # ── 5: Hybrid ────────────────────────────────────────────
    hybrid_recommend = step5_hybrid(
        svd_model, tfidf, genre_matrix, movie_index, movie_id_to_idx, ratings
    )

    # ── 6: Evaluation ──────────────────────────────────────
    eval_results = step6_evaluation(svd_model, svd_metrics, ratings, movies)

    # ── 7: Recommendations ───────────────────────────────────
    step7_recommendations(svd_model, hybrid_recommend, ratings, movies,
                           movie_index, movie_id_to_idx, genre_matrix, eval_results)

    # ── Final ───────────────────────────────────────────────
    t_total = time.time() - t_start
    logger.info("\n" + "=" * 62)
    logger.info("✅ PIPELINE SELESAI")
    logger.info(f"   Total waktu   : {t_total:.1f} detik ({t_total/60:.1f} menit)")
    logger.info(f"   Model tersimpan: {MODEL_DIR}")
    logger.info(f"   Hasil tersimpan: {RESULTS_DIR}")
    logger.info("=" * 62)

    # Summary metrics
    logger.info("\n📊 RINGKASAN METRIK:")
    logger.info(f"   SVD Test RMSE  : {svd_metrics['test_rmse']:.4f}")
    logger.info(f"   SVD Test MAE   : {svd_metrics['test_mae']:.4f}")
    logger.info(f"   CV RMSE        : {svd_metrics['cv_rmse']:.4f} ± {svd_metrics['cv_rmse_std']:.4f}")
    logger.info(f"   Precision@10   : {eval_results['precision_at_k'].get(10, 'N/A')}")
    logger.info(f"   Recall@10      : {eval_results['recall_at_k'].get(10, 'N/A')}")
    logger.info(f"   NDCG@10        : {eval_results['ndcg_at_k'].get(10, 'N/A')}")
    logger.info("=" * 62)


if __name__ == "__main__":
    main()
