import argparse
import os
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader
from torchvision.transforms import (
    ColorJitter,
    Compose,
    Normalize,
    RandomAffine,
    Resize,
    ToTensor,
)
from tqdm.autonotebook import tqdm

# --- IMPORT TRỰC TIẾP (Vì đã cùng cấp) ---
from data import ClotheDataset
from model import ResNet50
# -----------------------------------------

def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    else:
        return torch.device("cpu")

def get_args():
    parser = argparse.ArgumentParser(description="Clothes classifier")
    # Lưu ý: Kiểm tra lại đường dẫn data_path xem dataset nằm ở đâu
    parser.add_argument("--data_path", type=str, default="./datasets", help="Đường dẫn folder dữ liệu")
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--batch_size", default=32, type=int)
    parser.add_argument("--lr", default=1e-3, type=float)
    args = parser.parse_args()
    return args

def train(model, train_loader, val_loader, device, epochs, lr):
    print(f"🚀 Device: {device} | Model: Custom ResNet50")
    
    save_dir = "./trained_model"
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    
    best_val_acc = 0.0
    model.to(device)

    for epoch in range(epochs):
        # --- TRAIN ---
        model.train()
        running_loss = 0.0
        progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for images, labels in progress_bar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            
            # Xử lý output tuple (logits, features) của Custom Model
            outputs = model(images)
            if isinstance(outputs, tuple):
                logits = outputs[0]
            else:
                logits = outputs
                
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            progress_bar.set_description(f"Epoch {epoch+1} Loss: {loss.item():.4f}")

        # --- VALIDATION ---
        model.eval()
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                outputs = model(images)
                if isinstance(outputs, tuple):
                    logits = outputs[0]
                else:
                    logits = outputs
                preds = torch.argmax(logits, dim=1)
                all_preds.extend(preds.cpu().tolist())
                all_labels.extend(labels.tolist())
        
        val_acc = accuracy_score(all_labels, all_preds)
        print(f"✅ Val Acc: {val_acc:.2%}")

        # Save Best Model
        if val_acc > best_val_acc:
            print(f"🏆 Kỷ lục mới! Lưu model...")
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "best_acc": best_val_acc
            }, os.path.join(save_dir, "best_resnet50.pt"))

if __name__ == "__main__":
    args = get_args()
    device = get_device()

    transform = Compose([
        Resize((224, 224)),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Augmentation cho train
    transform_train = Compose([
        Resize((224, 224)),
        ColorJitter(brightness=0.2),
        RandomAffine(degrees=10),
        ToTensor(),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    try:
        train_data = ClotheDataset(args.data_path, part="train", transform=transform_train)
        val_data = ClotheDataset(args.data_path, part="val", transform=transform)
    except Exception as e:
        print(f"❌ Lỗi Data: {e}")
        print("💡 Gợi ý: Kiểm tra xem folder 'datasets' có nằm cùng cấp với file train.py không?")
        exit(1)

    train_loader = DataLoader(
        train_data, 
        batch_size=64,        # M3 mạnh, hãy thử tăng lên 64 để GPU tính một thể
        shuffle=True, 
        num_workers=8,        # <-- Tăng lên 4 hoặc 8
        pin_memory=True,      # <-- BẮT BUỘC CÓ
        persistent_workers=True # <-- Thêm dòng này
    )

    val_loader = DataLoader(
        val_data, 
        batch_size=64, 
        shuffle=False, 
        num_workers=8,        # <-- Tăng lên 4 hoặc 8
        pin_memory=True, 
        persistent_workers=True
    )
    model = ResNet50(num_classes=len(train_data.categories))
    train(model, train_loader, val_loader, device, args.epochs, args.lr)