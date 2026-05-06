import streamlit as st
import pickle
import re
import nltk

from nltk.corpus import stopwords

# Load model
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z]', ' ', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

# UI
st.title("📰 News Article Clustering App")
st.write("Enter a news article to find its cluster")

user_input = st.text_area("✍️ Enter News Article")

if st.button("Predict Cluster"):
    if user_input.strip() == "":
        st.warning("Please enter text")
    else:
        clean_text = preprocess(user_input)
        vector = vectorizer.transform([clean_text])
        prediction = model.predict(vector)[0]

        # Cluster Labels
        cluster_names = {
            0: "Technology",
            1: "Entertainment",
            2: "Business",
            3: "Sports",
            4: "Politics"
        }

        st.success(f"🧠 Predicted Cluster: {cluster_names[prediction]}")
