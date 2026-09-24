# Nhận diện ngôn ngữ bằng Multinomial Naive Bayes

Ứng dụng nhận diện ngôn ngữ từ một đoạn văn bản ngắn bằng thuật toán **Multinomial Naive Bayes**. Người dùng nhập văn bản trên giao diện Streamlit, hệ thống sử dụng mô hình đã huấn luyện để dự đoán ngôn ngữ và hiển thị xác suất tương ứng cho từng lớp.

## Tính năng

- Nhận diện ngôn ngữ từ văn bản nhập vào.
- Hiển thị ngôn ngữ được dự đoán.
- Hiển thị mức độ tin cậy của mô hình cho từng ngôn ngữ.
- Huấn luyện lại mô hình từ dữ liệu trong `data/sample_data.csv`.
- Lưu và tải mô hình bằng định dạng Joblib.
- Giao diện web đơn giản bằng Streamlit.

## Ngôn ngữ hỗ trợ

Dữ liệu mẫu hiện có các nhãn ngôn ngữ sau:

- Tiếng Anh
- Tiếng Pháp
- Tiếng Đức
- Tiếng Việt
- Tiếng Tây Ban Nha
- Tiếng Ý

Danh sách nhãn thực tế được lấy trực tiếp từ cột `language` trong file dữ liệu và từ `model.classes_` sau khi mô hình được tải.

## Công nghệ sử dụng

- **Python**
- **Streamlit** — xây dựng giao diện web.
- **pandas** — đọc và xử lý dữ liệu CSV.
- **scikit-learn** — xây dựng pipeline, vector hóa văn bản và huấn luyện mô hình.
- **MultinomialNB** — bộ phân loại Naive Bayes.
- **CountVectorizer** — chuyển văn bản thành đặc trưng character n-gram.
- **joblib** — lưu và tải mô hình đã huấn luyện.

## Cấu trúc project

```text
.
├── app.py                              # Ứng dụng Streamlit và luồng dự đoán
├── train_model.py                      # Đọc dữ liệu, huấn luyện và lưu mô hình
├── data/
│   └── sample_data.csv                 # Dữ liệu huấn luyện gồm text và language
├── models/
│   └── language_detection_model.joblib # Pipeline mô hình đã huấn luyện
└── venv/                               # Môi trường ảo hiện có trong repository
```

> Khuyến nghị không commit môi trường ảo `venv/` vào repository trong các phiên bản phát triển tiếp theo. Có thể thêm thư mục này vào `.gitignore`.

## Luồng hoạt động của hệ thống

### 1. Huấn luyện mô hình

Luồng huấn luyện được triển khai trong `train_model.py`:

1. Đọc dữ liệu từ `data/sample_data.csv`.
2. Kiểm tra và loại bỏ các dòng có giá trị rỗng trong hai cột `text` và `language`.
3. Tiền xử lý văn bản:
   - chuyển toàn bộ ký tự sang chữ thường;
   - loại bỏ dấu câu nhưng giữ lại ký tự Unicode và khoảng trắng.
4. Chia dữ liệu thành tập huấn luyện và tập kiểm tra theo tỷ lệ 80/20.
5. Tạo pipeline gồm:
   - `CountVectorizer(analyzer='char', ngram_range=(3, 5))` để trích xuất các character 3-gram đến 5-gram;
   - `MultinomialNB()` để phân loại.
6. Huấn luyện pipeline và tính độ chính xác trên tập kiểm tra.
7. Lưu toàn bộ pipeline vào `models/language_detection_model.joblib`.

Có thể biểu diễn pipeline như sau:

```text
sample_data.csv
      │
      ▼
Làm sạch văn bản
      │
      ▼
Character n-gram (3 đến 5 ký tự)
      │
      ▼
Multinomial Naive Bayes
      │
      ▼
language_detection_model.joblib
```

### 2. Dự đoán trên giao diện web

Luồng dự đoán được triển khai trong `app.py`:

1. Streamlit khởi tạo giao diện nhận diện ngôn ngữ.
2. Mô hình Joblib được tải một lần và lưu trong cache bằng `st.cache_resource`.
3. Người dùng nhập văn bản và nhấn **Nhận diện Ngôn ngữ**.
4. Văn bản được truyền trực tiếp vào pipeline qua `model.predict([text_input])`.
5. Pipeline tự thực hiện vector hóa bằng `CountVectorizer`, sau đó phân loại bằng `MultinomialNB`.
6. Ứng dụng hiển thị:
   - nhãn ngôn ngữ có xác suất cao nhất;
   - xác suất của toàn bộ các lớp, sắp xếp theo thứ tự giảm dần.

```text
Văn bản người dùng nhập
          │
          ▼
CountVectorizer character 3-5 grams
          │
          ▼
MultinomialNB.predict / predict_proba
          │
          ▼
Ngôn ngữ dự đoán + xác suất từng lớp
```

## Cài đặt

### Yêu cầu

- Python 3.9 trở lên.
- Pip.

Tạo môi trường ảo mới thay vì sử dụng trực tiếp thư mục `venv` đã được lưu trong repository:

```bash
python -m venv .venv
```

Kích hoạt môi trường ảo:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**Windows Command Prompt**

```cmd
.venv\Scripts\activate
```

**macOS/Linux**

```bash
source .venv/bin/activate
```

Cài các thư viện cần thiết:

```bash
pip install streamlit pandas scikit-learn joblib numpy
```

## Cách sử dụng

### Chạy ứng dụng

Từ thư mục gốc của project, chạy:

```bash
streamlit run app.py
```

Sau đó mở địa chỉ local được Streamlit hiển thị trên terminal, thường là `http://localhost:8501`.

### Huấn luyện lại mô hình

Nếu dữ liệu trong `data/sample_data.csv` đã được cập nhật, chạy:

```bash
python train_model.py
```

Lệnh này sẽ:

- đọc lại dữ liệu;
- huấn luyện pipeline mới;
- in độ chính xác trên tập kiểm tra;
- ghi đè file `models/language_detection_model.joblib`.

Sau khi huấn luyện xong, khởi động lại ứng dụng Streamlit để sử dụng mô hình mới.

## Định dạng dữ liệu

File `data/sample_data.csv` cần có đúng hai cột:

```csv
text,language
Hello,Tiếng Anh
Bonjour,Tiếng Pháp
Xin chào,Tiếng Việt
```

- `text`: nội dung văn bản dùng để huấn luyện.
- `language`: nhãn ngôn ngữ tương ứng.

Nên bổ sung nhiều câu khác nhau cho mỗi ngôn ngữ để mô hình tổng quát tốt hơn. Dữ liệu hiện tại chủ yếu là các câu giao tiếp ngắn và có nhiều mẫu lặp lại, vì vậy độ chính xác trên văn bản dài hoặc văn bản ngoài tập mẫu có thể chưa ổn định.

## Lưu ý về mô hình

- Mô hình sử dụng đặc trưng theo chuỗi ký tự thay vì token theo từ. Cách này phù hợp với nhận diện ngôn ngữ vì có thể học các mẫu chính tả, dấu và cụm ký tự đặc trưng.
- Tiền xử lý trong `train_model.py` được áp dụng khi huấn luyện. Pipeline đã lưu chỉ chứa vectorizer và classifier; phần tiền xử lý hiện tại không được đóng gói thành một bước riêng trong pipeline.
- Mô hình chỉ đáng tin cậy trong phạm vi các ngôn ngữ và kiểu dữ liệu tương tự dữ liệu huấn luyện.
- Với văn bản quá ngắn, từ viết tắt, tên riêng hoặc văn bản trộn nhiều ngôn ngữ, kết quả có thể không chính xác.

## Cải tiến đề xuất

- Tạo `requirements.txt` để cố định và tái tạo môi trường dễ dàng.
- Loại bỏ `venv/` khỏi repository và thêm vào `.gitignore`.
- Bổ sung nhiều dữ liệu đa dạng, cân bằng giữa các ngôn ngữ.
- Thêm đánh giá chi tiết như classification report, confusion matrix và cross-validation.
- Đưa bước tiền xử lý vào trong `Pipeline` để bảo đảm quá trình huấn luyện và dự đoán nhất quán.
- Cải thiện nút ví dụ để nội dung ví dụ được đưa trực tiếp vào ô nhập liệu trước khi dự đoán.
- Thêm kiểm thử cho bước đọc dữ liệu, huấn luyện và dự đoán.

## Giấy phép

Repository hiện chưa khai báo giấy phép. Nếu dự án được chia sẻ hoặc sử dụng lại, hãy bổ sung file `LICENSE` phù hợp.
