import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ===============================
# 1. Load Dataset (NO ../ USED)
# ===============================
DATASET_PATH = "Dataset/labelled_2021may-ip-10-100-1-105-dns.csv"
df = pd.read_csv(DATASET_PATH)

print("\nDataset Shape:", df.shape)

print("\nDataset Info:")
print(df.info())

# ===============================
# 2. Preview Dataset
# ===============================
print("\nFirst 5 rows:")
print(df.head())

# ===============================
# 3. Automatically Detect Label Column
# ===============================
possible_labels = ["label", "Label", "class", "Class", "attack", "Attack", "malicious", "Malicious"]
label_column = None

for col in df.columns:
    if col in possible_labels:
        label_column = col
        break

if label_column:
    print(f"\nDetected label column: {label_column}")
else:
    print("\n⚠️ Label column not explicitly found. Please verify manually.")

# ===============================
# 4. Missing Value Analysis
# ===============================
print("\nMissing Values per Column:")
print(df.isnull().sum())

# ===============================
# 5. Class Distribution
# ===============================
if label_column:
    print("\nClass Distribution:")
    print(df[label_column].value_counts())

    plt.figure()
    sns.countplot(x=df[label_column])
    plt.title("Class Distribution")
    plt.show()

# ===============================
# 6. DNS Query Length Analysis
# ===============================
if "DnsQuery" in df.columns:
    df["DnsQuery_length"] = df["DnsQuery"].astype(str).apply(len)

    print("\nDNS Query Length Statistics:")
    print(df["DnsQuery_length"].describe())

    plt.figure()
    plt.hist(df["DnsQuery_length"], bins=30)
    plt.title("DNS Query Length Distribution")
    plt.xlabel("Query Length")
    plt.ylabel("Frequency")
    plt.show()

# ===============================
# 7. Numerical Feature Summary
# ===============================
numerical_cols = df.select_dtypes(include=["int64", "float64"]).columns

print("\nNumerical Feature Summary:")
print(df[numerical_cols].describe())

# ===============================
# 8. Correlation Heatmap
# ===============================
if len(numerical_cols) > 1:
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[numerical_cols].corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.show()
