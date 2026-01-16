import joblib

# ===============================
# 1. Load Model & Vectorizer
# ===============================
model = joblib.load("scripts/dns_ml_model.pkl")
tfidf = joblib.load("scripts/tfidf_vectorizer.pkl")

print("AI Exploration Experiment Started\n")

# ===============================
# 2. Test Inputs (Unexpected / Modified)
# ===============================
test_inputs = [
    "google.com",                       # normal benign
    "facebook.com",                     # normal benign
    "asdh12312@@@.xyz",                 # random noisy input
    "very-malicious-domain.biz",        # suspicious looking
    "GOOGLE.COM",                       # uppercase
    "g@@o!!o##g$$l%%e.com",              # noisy version
]

# ===============================
# 3. Run Experiments
# ===============================
for query in test_inputs:
    cleaned_query = query.lower()
    vector = tfidf.transform([cleaned_query])
    prediction = model.predict(vector)[0]

    if prediction == 1:
        result = "MALICIOUS"
    else:
        result = "BENIGN"

    print(f"Input: {query}")
    print(f"Prediction: {result}\n")
