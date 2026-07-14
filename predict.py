import joblib

# Load the saved model and vectorizer
model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def predict_news(text):
    text_vec = vectorizer.transform([text])
    result = model.predict(text_vec)[0]
    confidence = model.predict_proba(text_vec)[0]
    label = "REAL" if result == 1 else "FAKE"
    confidence_pct = confidence[result] * 100
    return label, confidence_pct

# Keep asking for headlines until user types 'quit'
print("=== Fake News Detector ===")
print("Type a news headline or article text, or type 'quit' to exit.\n")

while True:
    user_input = input("Enter news text: ")
    if user_input.lower() == "quit":
        print("Goodbye!")
        break
    
    label, confidence = predict_news(user_input)
    print(f"Prediction: {label} (confidence: {confidence:.2f}%)\n")