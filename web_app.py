import streamlit as st
import joblib

model = joblib.load("fake_news_model.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")

def predict_news(text):
    text_vec = vectorizer.transform([text])
    result = model.predict(text_vec)[0]
    label = "REAL" if result == 1 else "FAKE"
    return label

st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")

with st.sidebar:
    st.header("ℹ️ About")
    st.write("This tool uses machine learning (Passive Aggressive Classifier + TF-IDF) trained on thousands of real and fake news articles.")
    st.write("**Model accuracy:** ~99.7%")
    st.write("Built as a college ML project.")

st.title("📰 Fake News Detector")
st.write("Paste a news headline or article below to check if it's likely real or fake.")

st.write("**Try an example:**")
col1, col2 = st.columns(2)
example_text = ""
with col1:
    if st.button("😨 Suspicious example"):
        example_text = "Scientists confirm the earth is flat and NASA has been lying for decades"
with col2:
    if st.button("📊 Normal example"):
        example_text = "The Federal Reserve raised interest rates by 0.25% on Wednesday"

if "history" not in st.session_state:
    st.session_state.history = []

user_input = st.text_area("News text:", value=example_text, height=150)

if st.button("🔍 Check News", type="primary"):
    if user_input.strip() == "":
        st.warning("Please enter some text first.")
    else:
        label = predict_news(user_input)
        if label == "REAL":
            st.success(f"✅ Prediction: REAL")
        else:
            st.error(f"🚫 Prediction: FAKE")
        st.session_state.history.insert(0, (user_input[:60], label))

if st.session_state.history:
    st.write("---")
    st.write("**Recent checks:**")
    for text, label in st.session_state.history[:5]:
        icon = "✅" if label == "REAL" else "🚫"
        st.write(f"{icon} {label} — *{text}...*")