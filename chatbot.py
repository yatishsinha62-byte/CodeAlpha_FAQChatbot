import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

questions = [
    "What is AI?",
    "What is machine learning?",
    "Who developed Python?",
    "What is deep learning?",
    "What is NLP?",
    "What is CodeAlpha?"
]

answers = [
    "AI means Artificial Intelligence.",
    "Machine learning is a subset of AI.",
    "Python was developed by Guido van Rossum.",
    "Deep learning uses neural networks.",
    "NLP stands for Natural Language Processing.",
    "CodeAlpha is a software development company."
]

st.set_page_config(page_title="FAQ Chatbot")

st.title("🤖 AI FAQ Chatbot")

user_input = st.text_input("Ask Your Question")

if user_input:

    vectorizer = TfidfVectorizer()

    vectors = vectorizer.fit_transform(
        questions + [user_input]
    )

    similarity = cosine_similarity(
        vectors[-1],
        vectors[:-1]
    )

    index = similarity.argmax()

    st.success(answers[index])