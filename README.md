# 👗 Clothes Recommendation System

## 1. Giới thiệu

Hệ thống gợi ý trang phục sử dụng AI (Deep Learning - ResNet50) để phân loại và tìm kiếm các mẫu quần áo tương tự dựa trên hình ảnh đầu vào.

* **Model:** ResNet50 (Image Classification & Feature Extraction).
* **Database:** MongoDB (Lưu trữ vector đặc trưng).
* **Interface:** Streamlit (Giao diện web).

---

## 2. Yêu cầu hệ thống

* **OS:** Windows 10/11 hoặc macOS (M1/M2/M3).
* **Python:** 3.10 trở lên.
* **Database:** MongoDB Community Edition (Chạy Local).
* **Hardware:** Khuyến nghị có GPU (NVIDIA) hoặc MPS (Mac).

---

## 3. Cài đặt môi trường (Setup)

Khuyến khích sử dụng **Conda** để quản lý môi trường.

### Bước 1: Tạo môi trường ảo

```bash
conda create -n clothes_app python=3.10 -y
conda activate clothes_app
```

### Bước 2: Cài đặt thư viện

#### 💻 Đối với macOS (Chip M1/M2/M3)

```bash
conda install pytorch torchvision -c pytorch
pip install streamlit pymongo python-dotenv tqdm pillow scikit-learn
```

#### 🟩 Đối với Windows (GPU NVIDIA)

```bash
conda install pytorch torchvision pytorch-cuda=11.8 -c pytorch -c nvidia
pip install streamlit pymongo python-dotenv tqdm pillow scikit-learn
```

#### 🟦 Đối với Windows (Chỉ CPU)

```bash
conda install pytorch torchvision cpuonly -c pytorch
pip install streamlit pymongo python-dotenv tqdm pillow scikit-learn
```

---

## 4. Chuẩn bị Dữ liệu (Data Preparation) ⚠️ *Rất quan trọng*

Vì thư mục chứa ảnh đã xử lý (`process_image/`) không được đưa lên Git, bạn cần tải dataset và chạy script để tái tạo dữ liệu.

### Bước 4.1: Tải Dataset

1. Tải dataset Outfit Items từ Kaggle (hoặc bộ khác bạn dùng).
2. Giải nén và đặt vào thư mục:

```
raw_data/
```

📁 Cấu trúc thư mục:

```
Clothes_Project/
├── raw_data/
│   ├── train/
│   │   ├── bag
│   │   ├── dress
│   │   └── ...
│   └── val/ (nếu có)
├── prepare_data.py
└── ...
```

### Bước 4.2: Chạy Script chia dữ liệu

Chạy lệnh sau để script tự động lọc ảnh, đổi tên folder, cân bằng dữ liệu và tạo thư mục `process_image/datasets/train`:

```bash
python prepare_data.py
```

Script tự động:

* Mapping tên folder → 13 loại chuẩn.
* Copy ảnh.
* Loại bỏ ảnh lỗi.
* Cân bằng dữ liệu (tối đa ~1300 ảnh/loại).

---

## 5. Cấu hình dự án

Tạo file `.env` trong thư mục gốc:

```env
URL_MONGODB=mongodb://localhost:27017/
MODEL_PATH=./trained_model/best_model.pth
CATEGORIES=bag,dress,flats,hat,heels,jacket,pants,shirt,shoes,shorts,skirt,sneakers,tshirt
```

---

## 6. Quy trình huấn luyện (Training)

### 🏆 Cách 1 — Train trên Kaggle (Khuyên dùng)

1. Upload dataset lên Kaggle.
2. Train bằng Notebook GPU T4 x2.
3. Tải file `best_model.pth`.
4. Đặt vào thư mục:

```
trained_model/best_model.pth
```

### 🖥️ Cách 2 — Train Local

```bash
python train.py --data_path ./process_image/datasets --epochs 15 --batch_size 32
```

---

## 7. Nạp dữ liệu vào MongoDB (Feature Extraction)

Chạy 1 lần sau khi xử lý dữ liệu hoặc train model mới:

```bash
python extract_feature.py --model trained_model/best_model.pth --data ./process_image/datasets
```

Kết quả:

```
Hoàn tất! Tổng cộng: 16900 documents
```

---

## 8. Chạy ứng dụng (Run App)

Khởi chạy ứng dụng Streamlit:

```bash
streamlit run app.py
```

Truy cập:

```
http://localhost:8501
```

Upload ảnh → xem gợi ý.

---

