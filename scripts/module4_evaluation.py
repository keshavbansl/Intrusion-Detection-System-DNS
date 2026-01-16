import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# ===============================
# 1. Load Data, Model & Vectorizer
# ===============================
df = pd.read_csv("Dataset/preprocessed_dns_data.csv")

model = joblib.load("scripts/dns_ml_model.pkl")
tfidf = joblib.load("scripts/tfidf_vectorizer.pkl")

label_column = "evil"

# ===============================
# 2. Prepare Test Data
# ===============================
X = df["DnsQuery_cleaned"]
y = df[label_column]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

X_test_tfidf = tfidf.transform(X_test)

# ===============================
# 3. Predictions
# ===============================
y_pred = model.predict(X_test_tfidf)

# ===============================
# 4. Evaluation Metrics
# ===============================
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Model Evaluation Metrics:")
print("Accuracy :", accuracy)
print("Precision:", precision)
print("Recall   :", recall)
print("F1-Score :", f1)

# ===============================
# 5. Confusion Matrix
# ===============================
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
