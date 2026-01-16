import pandas as pd
import re
from sklearn.preprocessing import MinMaxScaler

# ===============================
# 1. Load Dataset
# ===============================
DATASET_PATH = "Dataset/labelled_2021may-ip-10-100-1-105-dns.csv"
df = pd.read_csv(DATASET_PATH)

print("Original Dataset Shape:", df.shape)

# ===============================
# 2. Handle Missing Values
# ===============================
# Fill missing DNS answers with 'Unknown'
if "DnsAnswer" in df.columns:
    df["DnsAnswer"] = df["DnsAnswer"].fillna("Unknown")

# Fill missing TTL values with 0
if "DnsAnswerTTL" in df.columns:
    df["DnsAnswerTTL"] = df["DnsAnswerTTL"].fillna(0)

print("\nMissing values handled.")

# ===============================
# 3. Text Cleaning (DnsQuery)
# ===============================
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\.]", "", text)
    return text

if "DnsQuery" in df.columns:
    df["DnsQuery_cleaned"] = df["DnsQuery"].apply(clean_text)

print("Text cleaning completed for DnsQuery.")

# ===============================
# 4. Normalize Numerical Features
# ===============================
numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

# Remove label column if present
possible_labels = ["label", "Label", "class", "Class", "attack", "Attack", "malicious", "Malicious"]
numerical_cols = [col for col in numerical_cols if col not in possible_labels]

scaler = MinMaxScaler()
df[numerical_cols] = scaler.fit_transform(df[numerical_cols])

print("Numerical features normalized.")

# ===============================
# 5. Save Preprocessed Data
# ===============================
OUTPUT_PATH = "Dataset/preprocessed_dns_data.csv"
df.to_csv(OUTPUT_PATH, index=False)

print("\nPreprocessed dataset saved at:", OUTPUT_PATH)
print("Final Dataset Shape:", df.shape)
