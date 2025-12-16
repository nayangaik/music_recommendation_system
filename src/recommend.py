import os
import joblib
import logging

# ---------------------------------------------------
# Logging configuration
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("recommend.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logging.info("🔁 Loading recommendation data...")

# ---------------------------------------------------
# Resolve base directory (IMPORTANT FIX)
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DF_PATH = os.path.join(BASE_DIR, "df_cleaned.pkl")
COSINE_PATH = os.path.join(BASE_DIR, "cosine_sim.pkl")

# ---------------------------------------------------
# Load required files
# ---------------------------------------------------
try:
    df = joblib.load(DF_PATH)
    cosine_sim = joblib.load(COSINE_PATH)
    logging.info("✅ Data loaded successfully.")
except Exception as e:
    logging.error("❌ Failed to load required files: %s", str(e))
    raise

# ---------------------------------------------------
# Recommendation function
# ---------------------------------------------------
def recommend_songs(song_name, top_n=5):
    logging.info("🎵 Recommending songs for: '%s'", song_name)

    # Case-insensitive song match
    idx = df[df["song"].str.lower() == song_name.lower()].index

    if len(idx) == 0:
        logging.warning("⚠️ Song not found in dataset.")
        return None

    idx = idx[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1 : top_n + 1]

    song_indices = [i[0] for i in sim_scores]

    # Create clean output DataFrame
    result_df = df[["artist", "song"]].iloc[song_indices].reset_index(drop=True)
    result_df.index = result_df.index + 1
    result_df.index.name = "S.No."

    logging.info("✅ Top %d recommendations ready.", top_n)
    return result_df
