import os
import numpy as np
import faiss
import pickle
from .config import INDEX_PATH, NAME_MAP_PATH, MATCH_THRESHOLD


class VectorDB:
    def __init__(self):
        self.dimension = 512
        self.index = faiss.IndexFlatIP(self.dimension)
        self.name_mapping = {}
        self.current_id = 0

    def add(self, embedding, name):
        vector = np.array([embedding], dtype=np.float32)
        self.index.add(vector)
        self.name_mapping[self.current_id] = name
        self.current_id += 1

    def search(self, embedding, k=1):
        if self.index.ntotal == 0:
            return "Unknown", 0.0

        vector = np.array([embedding], dtype=np.float32)
        distances, indices = self.index.search(vector, k)

        best_distance = distances[0][0]
        best_id = indices[0][0]

        if best_distance >= MATCH_THRESHOLD:
            return self.name_mapping[best_id], best_distance
        else:
            return "Unknown", best_distance

    def save(self):
        faiss.write_index(self.index, INDEX_PATH)
        with open(NAME_MAP_PATH, 'wb') as f:
            pickle.dump(self.name_mapping, f)
        print("Đã lưu Database thành công!")

    def load(self):
        if os.path.exists(INDEX_PATH) and os.path.exists(NAME_MAP_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            with open(NAME_MAP_PATH, 'rb') as f:
                self.name_mapping = pickle.load(f)
            self.current_id = len(self.name_mapping)
            print(f"Đã nạp {self.current_id} khuôn mặt từ ổ cứng.")
        else:
            print("Chưa có Database cục bộ. Sẽ khởi tạo một Database trống.")