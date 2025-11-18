import os
import shutil
import random
from tqdm import tqdm

# --- CẤU HÌNH ---
# Đường dẫn gốc (như trong ảnh của bạn)
RAW_TRAIN_DIR = "./raw_data/train"
RAW_VAL_DIR = "./raw_data/val"  # Hoặc ./raw_data/test nếu folder val rỗng

# Đường dẫn đích (Nơi code train sẽ đọc)
TARGET_BASE = "./datasets"

# Số lượng ảnh muốn lấy (để train nhanh trên Mac M3)
LIMIT_TRAIN = 1300  # Lấy 1300 ảnh train mỗi loại
LIMIT_VAL = 200     # Lấy 200 ảnh val mỗi loại

def process_subset(source_dir, target_subdir, limit_count):
    target_dir = os.path.join(TARGET_BASE, target_subdir)
    
    if not os.path.exists(source_dir):
        print(f"⚠️ Cảnh báo: Không thấy thư mục nguồn {source_dir}")
        return

    print(f"\n🚀 Đang xử lý: {source_dir} -> {target_dir}")

    # Lấy danh sách category (bag, dress, flats...)
    categories = [d for d in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, d))]
    categories.sort() # Sắp xếp cho đẹp

    for category in categories:
        src_cat_path = os.path.join(source_dir, category)
        dst_cat_path = os.path.join(target_dir, category)

        # Tạo folder đích
        os.makedirs(dst_cat_path, exist_ok=True)

        # Lấy danh sách ảnh
        all_images = [f for f in os.listdir(src_cat_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        # Nếu số ảnh gốc ít hơn giới hạn thì lấy hết, ngược lại thì lấy ngẫu nhiên
        if len(all_images) <= limit_count:
            selected_images = all_images
        else:
            selected_images = random.sample(all_images, limit_count)

        # Copy ảnh
        for img_name in tqdm(selected_images, desc=f"Copy {category}", leave=False):
            shutil.copy(os.path.join(src_cat_path, img_name), os.path.join(dst_cat_path, img_name))

    print(f"✅ Đã xong phần {target_subdir}!")

if __name__ == "__main__":
    # Xóa folder cũ nếu muốn làm sạch (cẩn thận khi dùng)
    # if os.path.exists(TARGET_BASE): shutil.rmtree(TARGET_BASE)
    
    print("Bắt đầu chuẩn bị dữ liệu nhỏ gọn cho Mac M3...")
    
    # 1. Chuẩn bị tập Train
    process_subset(RAW_TRAIN_DIR, "train", LIMIT_TRAIN)
    
    # 2. Chuẩn bị tập Val (Quan trọng để tính Accuracy khi train)
    process_subset(RAW_VAL_DIR, "val", LIMIT_VAL)
    
    print("\n🎉 Hoàn tất! Cấu trúc thư mục mới của bạn:")
    print(f"   {TARGET_BASE}/train: ~{LIMIT_TRAIN} ảnh/lớp")
    print(f"   {TARGET_BASE}/val:   ~{LIMIT_VAL} ảnh/lớp")
    print("👉 Bạn có thể chạy lệnh train ngay bây giờ.")
