import joblib
import time

# ===============================
# 1. Load Model & Vectorizer
# ===============================
model = joblib.load("scripts/dns_ml_model.pkl")
tfidf = joblib.load("scripts/tfidf_vectorizer.pkl")

print("Real-time DNS Detection System Started")
print("Type 'exit' to stop\n")

# ===============================
# 2. Real-Time Input Loop
# ===============================
while True:
    dns_query = input("Enter DNS Query: ")

    if dns_query.lower() == "exit":
        print("Stopping real-time system.")
        break

    start_time = time.time()

    # Preprocess input
    dns_query = dns_query.lower()

    # Feature extraction
    dns_vector = tfidf.transform([dns_query])

    # Prediction
    prediction = model.predict(dns_vector)[0]

    end_time = time.time()
    latency = end_time - start_time

    # Output
    if prediction == 1:
        print("⚠️ Prediction: MALICIOUS DNS")
    else:
        print("✅ Prediction: BENIGN DNS")

    print(f"Latency: {latency:.4f} seconds\n")
