# Text Summarizer Project

# -------------------- BASIC LIBRARIES --------------------
import numpy as np
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from transformers import BartTokenizer, BartForConditionalGeneration
import nltk
from nltk.tokenize import sent_tokenize
import torch

# -------------------- LOAD NLP MODEL --------------------
nlp = spacy.load("en_core_web_sm")

# -------------------- SAMPLE TEXT --------------------
text = """Artificial Intelligence (AI) has rapidly transformed the modern world by enabling machines to perform tasks that once required human intelligence. Today, AI systems are used in healthcare for disease detection, in finance for fraud prevention, and in transportation through self-driving cars. Machine learning, a subfield of AI, allows systems to learn from data and improve their performance over time without being explicitly programmed. Natural language processing helps computers understand human language, while computer vision enables them to interpret images and videos. As AI continues to evolve, it promises to bring more innovation, efficiency, and convenience to everyday life. However, it also raises ethical questions related to privacy, employment, and decision-making accountability."""

# -------------------- PREPROCESSING --------------------
doc = nlp(text)
sentences = [sent.text.strip() for sent in doc.sents]

print("Sentences:\n", sentences)

# -------------------- TF-IDF SUMMARIZATION --------------------
if len(sentences) == 0:
    print("No sentences found.")
elif len(sentences) == 1:
    print("Only one sentence. Cannot summarize.")
else:
    vectorizer = TfidfVectorizer(stop_words='english')
    tfidf = vectorizer.fit_transform(sentences)

    scores = tfidf.sum(axis=1).A.ravel()
    top_n = min(3, len(sentences))
    important = scores.argsort()[-top_n:][::-1]

    summary = " ".join([sentences[i] for i in important])
    print("\nExtractive Summary:\n", summary)

# -------------------- COSINE SIMILARITY METHOD --------------------
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(sentences)

similarity_matrix = cosine_similarity(tfidf_matrix)

sentence_scores = tfidf_matrix.sum(axis=1).A.ravel()
important_indices = [int(idx) for idx in sentence_scores.argsort()[-3:][::-1]]

summary = " ".join([sentences[i] for i in important_indices])
print("\nTF-IDF Summary:\n", summary)

# -------------------- ABSTRACTION USING BART --------------------
model_name = "facebook/bart-large-cnn"

tokenizer = BartTokenizer.from_pretrained(model_name)
model = BartForConditionalGeneration.from_pretrained(model_name)

inputs = tokenizer(text, max_length=1024, return_tensors="pt", truncation=True)

summary_ids = model.generate(
    inputs["input_ids"],
    num_beams=4,
    length_penalty=2.0,
    max_length=150,
    min_length=40,
    no_repeat_ngram_size=3,
    early_stopping=True
)

summary = tokenizer.decode(summary_ids[0], skip_special_tokens=True)

print("\nBART Summary:\n", summary)