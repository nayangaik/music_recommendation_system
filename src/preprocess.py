import os
import pandas as pd
import re
import nltk
import joblib
import logging

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------
# Logging configuration
# ---------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("preprocess.log", encoding="utf-8"),
        logging.StreamHandler()
    ]
)

logging.info("🚀 Starting preprocessing...")

# ---------------------------------------------------
# Download NLTK resources (safe if already installed)
# ---------------------------------------------------
nltk.download("punkt")
nltk.download("stopwords")

# ---------------------------------------------------
# Resolve absolute path for CSV (IMPORTANT FIX)
# ---------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "spotify_millsongdata.csv")

# ---------------------------------------------------
# Load and sample dataset
# ---------------------------------------------------
try:
    df = pd.read_csv(CSV_PATH).sample(10000, random_state=42)
    logging.info("✅ Dataset loaded successfully (%d rows)", len(df))
except Exception as e:
    logging.error("❌ Failed to load dataset: %s", str(e))
    raise

# ---------------------------------------------------
# Drop unnecessary columns
# ---------------------------------------------------
df = df.drop(columns=["link"], errors="ignore").reset_index(drop=True)

# ---------------------------------------------------
# Text preprocessing
# ---------------------------------------------------
stop_words = set(stopwords.words("english"))

def preprocess_text(text):
    text = re.sub(r"[^a-zA-Z\s]", "", str(text))
    text = text.lower()
    tokens = word_tokenize(text)
    tokens = [word for word in tokens if word not in stop_words]
    return " ".join(tokens)

logging.info("🧹 Cleaning text...")
df["cleaned_text"] = df["text"].apply(preprocess_text)
logging.info("✅ Text cleaning completed.")

# ---------------------------------------------------
# TF-IDF Vectorization
# ---------------------------------------------------
logging.info("🔠 Vectorizing text using TF-IDF...")
tfidf = TfidfVectorizer(max_features=5000)
tfidf_matrix = tfidf.fit_transform(df["cleaned_text"])
logging.info("✅ TF-IDF matrix created with shape %s", tfidf_matrix.shape)

# ---------------------------------------------------
# Cosine similarity
# ---------------------------------------------------
logging.info("📐 Calculating cosine similarity...")
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
logging.info("✅ Cosine similarity matrix generated.")

# ---------------------------------------------------
# Save processed objects
# ---------------------------------------------------
joblib.dump(df, os.path.join(BASE_DIR, "df_cleaned.pkl"))
joblib.dump(tfidf_matrix, os.path.join(BASE_DIR, "tfidf_matrix.pkl"))
joblib.dump(cosine_sim, os.path.join(BASE_DIR, "cosine_sim.pkl"))

logging.info("💾 Preprocessed data saved successfully.")
logging.info("✅ Preprocessing complete.")
