import pandas as pd
import re
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
import joblib

def load_data():
    try:
        df = pd.read_csv('data/sample_data.csv')
    except FileNotFoundError:
        print("Lỗi: Không tìm thấy file 'data/sample_data.csv'. Vui lòng kiểm tra đường dẫn.")
        return None, None

    # Kiểm tra giá trị NaN
    if df['text'].isna().sum() > 0 or df['language'].isna().sum() > 0:
        print(f"Phát hiện NaN: {df['text'].isna().sum()} trong 'text', {df['language'].isna().sum()} trong 'language'")
        # Loại bỏ các hàng chứa NaN
        df = df.dropna()
        print("Đã loại bỏ các hàng chứa NaN.")

    # Tiền xử lý
    def clean_text(text):
        if pd.isna(text):  # Kiểm tra NaN lần nữa
            return ""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text, flags=re.UNICODE)
        return text
    
    df['cleaned_text'] = df['text'].apply(clean_text)
    
    # Kiểm tra nếu dữ liệu rỗng sau khi xử lý
    if df.empty:
        print("Lỗi: Dữ liệu rỗng sau khi xử lý.")
        return None, None
    
    return df['cleaned_text'], df['language']

# 2. Huấn luyện mô hình
def train_and_save_model():
    X, y = load_data()
    
    # Kiểm tra nếu dữ liệu không hợp lệ
    if X is None or y is None:
        print("Không thể huấn luyện mô hình do lỗi dữ liệu.")
        return
    
    # Chia dữ liệu
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Tạo pipeline
    model = Pipeline([
        ('vectorizer', CountVectorizer(analyzer='char', ngram_range=(3, 5))),
        ('classifier', MultinomialNB())
    ])
    
    # Huấn luyện mô hình
    try:
        model.fit(X_train, y_train)
        accuracy = model.score(X_test, y_test)
        print(f"Độ chính xác: {accuracy:.2f}")
        
        # Lưu mô hình
        joblib.dump(model, 'models/language_detection_model.joblib')
        print("Đã lưu mô hình!")
    except Exception as e:
        print(f"Lỗi khi huấn luyện hoặc lưu mô hình: {str(e)}")

if __name__ == '__main__':
    train_and_save_model()