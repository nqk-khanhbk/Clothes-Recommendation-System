import os
import numpy as np
import torch
from dotenv import load_dotenv
from PIL import Image
from pymongo import MongoClient
from torchvision.transforms import (
    Compose,
    Normalize,
    Resize,
    ToTensor,
)

from model import ResNet50

load_dotenv()

client = MongoClient(os.getenv("URL_MONGODB"))
db_name = "IntroAI"
collection_name = "clothes_imgs"

db = client[db_name]
collection = db[collection_name]

categories = os.getenv("CATEGORIES").split(",")


def top_k_hybrid_similarity(vector, cursor, k=5, alpha=0.6):
    vector = np.array(vector)
    list_of_vectors = [doc["feature"] for doc in cursor]
    names = [doc["name"] for doc in cursor]
    matrix = np.array(list_of_vectors)

    dot_product = np.dot(matrix, vector)
    norm_matrix = np.linalg.norm(matrix, axis=1)
    norm_vector = np.linalg.norm(vector)
    cosine_similarities = dot_product / (norm_matrix * norm_vector)

    euclidean_distances = np.sqrt(np.sum((matrix - vector) ** 2, axis=1))
    max_dist = np.sqrt(len(vector) * 4)
    euclidean_similarities = 1 - (euclidean_distances / max_dist)

    hybrid_similarities = (
        alpha * cosine_similarities + (1 - alpha) * euclidean_similarities
    )

    top_k_indices = np.argsort(hybrid_similarities)[-k:][::-1]

    return [names[i] for i in top_k_indices]


root_ckpt = os.getenv("MODEL_PATH")
checkpoint = torch.load(root_ckpt, map_location=torch.device("cpu"), weights_only=False)
model = ResNet50(13)
model.load_state_dict(checkpoint["model"])


def get_feature(path, size_img=224):
    model.eval()

    img = Image.open(path).convert("RGB").copy()

    transform_test = Compose(
        [
            Resize((size_img, size_img)),
            ToTensor(),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    img = transform_test(img)
    img = img.unsqueeze(0)
    img = img.float()
    with torch.no_grad():
        probs, vector = model(img)
    output = categories[torch.argmax(probs)]
    return output, vector.tolist()[0]


# Thêm thư viện glob ở đầu file
import glob 

def get_img_recommend(path):
    label, query_embedding = get_feature(path)

    # Tìm các ảnh tương đồng trong DB
    cursor = list(collection.find({"label": label}))
    results = top_k_hybrid_similarity(query_embedding, cursor)
    
    img_paths = []
    
    # Đường dẫn gốc chứa dataset
    base_dataset_path = "./process_image/datasets/train"

    for img_name in results:
        # 1. Thử tìm theo đường dẫn chuẩn: dataset/label/img_name
        standard_path = os.path.join(base_dataset_path, str(label), img_name)
        
        if os.path.exists(standard_path):
            img_paths.append(standard_path)
        else:
            # 2. Nếu không thấy, thử quét trộm trong toàn bộ folder train xem nó nằm ở đâu
            # (Phòng trường hợp label bị lệch folder)
            print(f"⚠️ Không thấy {standard_path}, đang thử tìm kiếm...")
            found_path = None
            # Tìm trong tất cả các folder con
            search_pattern = os.path.join(base_dataset_path, "*", img_name)
            matches = glob.glob(search_pattern)
            
            if matches:
                found_path = matches[0]
                print(f"Đã tìm thấy tại: {found_path}")
                img_paths.append(found_path)
            else:
                print(f"Chịu thua, không tìm thấy file: {img_name}")

    return label, img_paths