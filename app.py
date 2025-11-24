import streamlit as st
import joblib
import numpy as np

# Cấu hình trang
st.set_page_config(
    page_title="Nhận diện Ngôn ngữ",
    page_icon="🌐",
    layout="wide"
)

# Tiêu đề
st.title("🌍 Ứng dụng Nhận diện Ngôn ngữ")
st.write("Nhập văn bản bất kỳ để xác định ngôn ngữ sử dụng mô hình Naive Bayes")

# Sidebar
with st.sidebar:
    st.header("Thông tin dự án")
    st.write("""
    - **Thuật toán**: Multinomial Naive Bayes
    - **Đặc trưng**: Character 3-5 grams
    - **Ngôn ngữ hỗ trợ**: EN, FR, DE, VI,...
    """)

# Tải mô hình
@st.cache_resource
def load_model():
    return joblib.load('models/language_detection_model.joblib')

model = load_model()

# Giao diện chính
col1, col2 = st.columns([2, 1])

with col1:
    text_input = st.text_area(
        "Nhập văn bản cần phân tích:",
        "Enter text here...",
        height=200
    )

    if st.button("🔍 Nhận diện Ngôn ngữ", use_container_width=True):
        if text_input.strip():
            # Dự đoán
            prediction = model.predict([text_input])[0]
            proba = model.predict_proba([text_input])[0]
            
            # Hiển thị kết quả
            st.success(f"**Kết quả:** Ngôn ngữ được dự đoán là **{prediction.upper()}**")
            
            # Hiển thị xác suất
            languages = model.classes_
            st.write("**Độ tin cậy:**")
            
            for lang, prob in sorted(zip(languages, proba), 
                                  key=lambda x: x[1], 
                                  reverse=True):
                progress = int(prob * 100)
                st.write(f"{lang.upper()}: {progress}%")
                st.progress(progress)
        else:
            st.warning("Vui lòng nhập văn bản để phân tích!")

with col2:
    st.subheader("Ví dụ mẫu")
    examples = {
        "English": "This is a sample text in English",
        "French": "Ceci est un texte en français",
        "Vietnamese": "Đây là văn bản tiếng Việt"
    }
    
    for lang, text in examples.items():
        if st.button(f"{lang}: {text}"):
            text_input = text