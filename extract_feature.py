import argparse
import os
import torch
from dotenv import load_dotenv
from pymongo import MongoClient
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, Normalize, Resize, ToTensor

from data import ClotheDatasetSave
from model import ResNet50

load_dotenv()

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def extract_feature(root_ckpt, model, dataloader, db_name="IntroAI", collection_name="clothes_imgs"):
    device = get_device()
    print(f"Đang chạy trích xuất trên: {device}")

    # Load Checkpoint
    if not os.path.exists(root_ckpt):
        print(f"Không tìm thấy file model: {root_ckpt}")
        return

    checkpoint = torch.load(root_ckpt, map_location=device)
    model = model.to(device)
    
    # Load state dict an toàn
    if "model" in checkpoint:
        model.load_state_dict(checkpoint["model"])
    else:
        model.load_state_dict(checkpoint)
        
    model.eval()

    # MongoDB
    client = MongoClient(os.getenv("URL_MONGODB"))
    db = client[db_name]
    collection = db[collection_name]
    collection.delete_many({}) # Reset DB

    print("Bắt đầu quét ảnh và nạp Database...")
    count = 0
    
    categories = os.getenv("CATEGORIES", "").split(",")
    if len(categories) < 2:
        print("Cảnh báo: Biến CATEGORIES trong .env có vẻ bị thiếu hoặc sai.")

    for images, names in dataloader:
        images = images.to(device)
        
        with torch.no_grad():
            outputs = model(images)
            if isinstance(outputs, tuple):
                logits, features = outputs
            else:
                print("Model Custom phải trả về (logits, features). Kiểm tra lại file model.py hàm forward().")
                return

        # Chuyển về list Python
        features_list = features.cpu().numpy().tolist()
        logits_list = logits.cpu().numpy().tolist()
        
        docs = []
        for name, feat, logit in zip(names, features_list, logits_list):
            pred_idx = logit.index(max(logit))
            try:
                label_name = categories[pred_idx]
            except IndexError:
                label_name = "unknown"

            docs.append({
                "name": name,
                "feature": feat,
                "label": label_name
            })
            count += 1
            
        if docs:
            collection.insert_many(docs)
            print(f"--> Đã lưu {count} ảnh...", end="\r")

    print(f"\nHoàn tất! Tổng cộng: {count} documents.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="trained_model/best_resnet50.pt")
    parser.add_argument("--data", type=str, default="./datasets")
    args = parser.parse_args()

    transform = Compose([
        Resize((224, 224)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # Chú ý: Số class khi init model phải khớp với lúc train (thường là 13)
    num_classes = len([d for d in os.listdir(os.path.join(args.data, "train")) if os.path.isdir(os.path.join(args.data, "train", d))])
    
    dataset = ClotheDatasetSave(args.data, part="train", transform=transform)
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False)

    model = ResNet50(num_classes=num_classes)
    extract_feature(args.model, model, dataloader)