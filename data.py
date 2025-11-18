import os
from PIL import Image
from torch.utils.data import Dataset
import torch


class ClotheDataset(Dataset):
    def __init__(self, datasets_path, transform=None, part="train"):
        self.transform = transform
        # Xử lý đường dẫn linh hoạt
        target_dir = os.path.join(datasets_path, part)
        if not os.path.exists(target_dir):
            target_dir = datasets_path
            
        self.image_paths = []
        self.labels = []
        
        # Lấy danh sách category từ tên thư mục
        try:
            self.categories = sorted([d for d in os.listdir(target_dir) if os.path.isdir(os.path.join(target_dir, d))])
        except FileNotFoundError:
            print(f"Không tìm thấy thư mục {target_dir}")
            self.categories = []

        self.label2id = {cat: i for i, cat in enumerate(self.categories)}

        for category in self.categories:
            cat_dir = os.path.join(target_dir, category)
            for img_name in os.listdir(cat_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                    self.image_paths.append(os.path.join(cat_dir, img_name))
                    self.labels.append(self.label2id[category])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        try:
            image = Image.open(img_path).convert("RGB")
            label = self.labels[idx]
            if self.transform:
                image = self.transform(image)
            return image, label
        except Exception as e:
            print(f"Error loading {img_path}: {e}")
            return torch.zeros(3, 224, 224), 0


class ClotheDatasetSave(Dataset):
    def __init__(self, datasets_path, transform=None, part="train"):
        self.transform = transform
        
        target_dir = os.path.join(datasets_path, part)
        if not os.path.exists(target_dir):
            target_dir = datasets_path

        self.image_paths = []
        self.file_names = []

        # Quét đệ quy tất cả các file ảnh trong thư mục
        for root, dirs, files in os.walk(target_dir):
            for file in files:
                if file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    full_path = os.path.join(root, file)
                    self.image_paths.append(full_path)
                    self.file_names.append(file) # Lưu tên file để đưa vào DB

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        file_name = self.file_names[idx]
        
        try:
            image = Image.open(img_path).convert("RGB")
            if self.transform:
                image = self.transform(image)
            # Trả về (Ảnh, Tên file) thay vì (Ảnh, Label)
            return image, file_name
        except Exception:
            return torch.zeros(3, 224, 224), file_name