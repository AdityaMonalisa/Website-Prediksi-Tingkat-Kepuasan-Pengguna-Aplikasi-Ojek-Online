import pandas as pd
import re
import string
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.metrics import classification_report

# =========================
# 1. LOAD DATA
# =========================
def load_data(path):
    df = pd.read_csv(path, sep=';', low_memory=False)
    df.columns = df.columns.str.strip().str.lower()
    print("\nKolom dataset:", df.columns)
    return df

# =========================
# 2. CLEAN TEXT
# =========================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#\w+', '', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = text.strip()
    return text

# =========================
# 3. LABEL PREPARATION (FIXED)
# =========================
def prepare_labels(df):
    df['kategori'] = df['kategori'].fillna("").astype(str).apply(
        lambda x: [i.strip() for i in x.split(',') if i.strip() != ""]
    )

    df['sentimen'] = df['sentimen'].fillna("netral")

    df['labels'] = df.apply(
        lambda x: [x['sentimen']] + x['kategori'],
        axis=1
    )

    return df

# =========================
# 4. TRAIN MODEL
# =========================
def train_multilabel(df):
    print("\n=== TRAINING MULTILABEL NAIVE BAYES ===")

    X = df['clean_text']
    y = df['labels']

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # =========================
    # TF-IDF (WAJIB FIT DI TRAIN ONLY)
    # =========================
    tfidf = TfidfVectorizer(
        max_features=5000,
        dtype='float32'
    )

    X_train_vec = tfidf.fit_transform(X_train)
    X_test_vec = tfidf.transform(X_test)

    # =========================
    # MULTILABEL BINARIZER
    # =========================
    mlb = MultiLabelBinarizer()
    y_train_bin = mlb.fit_transform(y_train)
    y_test_bin = mlb.transform(y_test)

    # =========================
    # MODEL
    # =========================
    model = OneVsRestClassifier(MultinomialNB())
    model.fit(X_train_vec, y_train_bin)

    # prediction
    y_pred = model.predict(X_test_vec)

    print("\n=== EVALUASI MODEL ===")
    print(classification_report(y_test_bin, y_pred, target_names=mlb.classes_))

    # =========================
    # SAVE MODEL (FIXED CONSISTENT NAME)
    # =========================
    os.makedirs("models", exist_ok=True)

    joblib.dump(model, "models/model.pkl")
    joblib.dump(tfidf, "models/tfidf.pkl")
    joblib.dump(mlb, "models/mlb.pkl")

    print("\n✅ MODEL BERHASIL DISIMPAN (SIAP STREAMLIT)")

# =========================
# 5. MAIN
# =========================
if __name__ == "__main__":
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_PATH = os.path.join(BASE_DIR, "data", "Dataset_berhasil1.csv")

    df = load_data(DATA_PATH)

    # cek kolom wajib
    required_columns = ['content', 'sentimen', 'kategori']
    for col in required_columns:
        if col not in df.columns:
            raise ValueError(f"Kolom '{col}' tidak ditemukan!")

    # preprocessing
    df['clean_text'] = df['content'].apply(clean_text)

    # multilabel
    df = prepare_labels(df)

    # training
    train_multilabel(df)