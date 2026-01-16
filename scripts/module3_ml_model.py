import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import joblib

# ===============================
# 1. Load Preprocessed Data
# ===============================
DATASET_PATH = "Dataset/preprocessed_dns_data.csv"
df = pd.read_csv(DATASET_PATH)

print("Dataset Shape:", df.shape)

# ===============================
# 2. Define Label Column (CONFIRMED)
# ===============================
label_column = "evil"
print("Using label column:", label_column)

# ===============================
# 3. Feature & Target Selection
# ===============================
X_text = df["DnsQuery_cleaned"]
y = df[label_column]

# ===============================
# 4. Train-Test Split
# ===============================
X_train, X_test, y_train, y_test = train_test_split(
    X_text,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ===============================
# 5. TF-IDF Feature Extraction
# ===============================
tfidf = TfidfVectorizer(max_features=500)
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("TF-IDF feature extraction completed.")

# ===============================
# 6. Train Logistic Regression Model
# ===============================
model = LogisticRegression(max_iter=1000)
model.fit(X_train_tfidf, y_train)

print("Model training completed.")

# ===============================
# 7. Accuracy Evaluation
# ===============================
y_pred = model.predict(X_test_tfidf)
accuracy = accuracy_score(y_test, y_pred)

print("Test Accuracy:", accuracy)

# ===============================
# 8. Save Model & Vectorizer
# ===============================
joblib.dump(model, "scripts/dns_ml_model.pkl")
joblib.dump(tfidf, "scripts/tfidf_vectorizer.pkl")

print("Model and vectorizer saved successfully.")
=