import streamlit as st
import joblib
import re
import nltk
from nltk.stem import WordNetLemmatizer

# Memastikan resource wordnet tersedia untuk lemmatization saat runtime aplikasi
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')

# Inisialisasi Lemmatizer
lemmatizer = WordNetLemmatizer()

def clean_input_text(text):
    # Proses preprocessing kilat yang identik dengan tahap modeling
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    tokens = text.split()
    cleaned = [lemmatizer.lemmatize(word) for word in tokens]
    return " ".join(cleaned)

# Memuat aset model terbaik dan vectorizer yang sudah di-save sebelumnya
@st.cache_resource
def load_nlp_assets():
    model = joblib.load('model_logreg.pkl')
    vectorizer = joblib.load('tfidf_vectorizer.pkl')
    return model, vectorizer

# Judul Aplikasi Web
st.set_page_config(page_title="Hotel Sentiment Analyzer", page_icon="🏨", layout="centered")

st.title("🏨 Hotel Sentiment Analyzer App")
st.markdown("---")
st.write("Aplikasi ini menggunakan teknologi **Natural Language Processing (NLP)** berbasis model **Logistic Regression** untuk memprediksi apakah ulasan hotel bermakna *Positive/Happy* atau *Negative/Not Happy*.")

# Memuat model
try:
    model, vectorizer = load_nlp_assets()
    st.sidebar.success("Model & Fitur TF-IDF Berhasil Dimuat (Akurasi: 88.87%)")
except Exception as e:
    st.sidebar.error("Gagal memuat file .pkl. Pastikan file berada di folder yang sama!")
    model, vectorizer = None, None

# Input Area dari Pengguna
user_input = st.text_area("Masukkan Kalimat Ulasan Hotel Anda (Bahasa Inggris):", 
                          placeholder="Example: The room was absolutely amazing and the staff was extremely helpful...", 
                          height=150)

# Tombol Eksekusi Prediksi
if st.button("Analisis Sentimen", type="primary"):
    if not user_input.strip():
        st.warning("⚠️ Mohon ketikkan ulasan terlebih dahulu sebelum menekan tombol!")
    elif model is None or vectorizer is None:
        st.error("❌ Aplikasi tidak dapat berjalan karena file model (.pkl) hilang.")
    else:
        # 1. Jalankan pra-pengolahan teks input
        cleaned_review = clean_input_text(user_input)
        
        # 2. Transformasi ke matriks TF-IDF
        vectorized_review = vectorizer.transform([cleaned_review])
        
        # 3. Prediksi Sentimen & Nilai Kepercayaan (Confidence Score)
        prediction = model.predict(vectorized_review)[0]
        probabilities = model.predict_proba(vectorized_review)[0]
        confidence_score = probabilities[prediction] * 100
        
        # 4. Tampilkan Hasil Akhir ke Layar
        st.markdown("### 📊 Hasil Analisis Model:")
        
        if prediction == 1:
            st.success(f"### 😊 SENTIMEN: HAPPY (PUAS)")
            st.metric(label="Tingkat Kepercayaan Model (Confidence)", value=f"{confidence_score:.2f}%")
            st.balloons()
        else:
            st.error(f"### 😡 SENTIMEN: NOT HAPPY (TIDAK PUAS)")
            st.metric(label="Tingkat Kepercayaan Model (Confidence)", value=f"{confidence_score:.2f}%")