import os
import cv2
import pickle

from src.detector import FaceDetector
from src.extractor import FeatureExtractor
from src.database import VectorDB

def main():
    print("Đang tải các mô hình (Loading models)...")
    detector = FaceDetector()
    extractor = FeatureExtractor()
    db = VectorDB()

    data_dir = "DATA"

    for person_name in os.listdir(data_dir):
        person_dir = os.path.join(data_dir, person_name)
        
        if not os.path.isdir(person_dir):
            continue
            
        print(f"Đang xử lý dữ liệu cho: {person_name}")
        
        for img_name in os.listdir(person_dir):
            img_path = os.path.join(person_dir, img_name)
            img = cv2.imread(img_path)

            if img is None:
                print(f"  -> BỎ QUA: Không thể đọc file {img_name}")
                continue
            
            boxes, landmarks = detector.detect(img, max_faces=1)
            
            # Kiểm tra nếu không có mặt nào được tìm thấy
            if len(boxes) == 0:
                print(f"  -> CẢNH BÁO: Không tìm thấy mặt trong ảnh {img_name}")
                continue
                
            # Lấy khuôn mặt đầu tiên (ảnh training chỉ cần 1 mặt)
            aligned_face = detector.align(img, landmarks[0])
            
            embedding = extractor.extract(aligned_face)
            
            db.add(embedding, person_name)
            print(f"  -> Đã thêm thành công: {img_name}")

    print("Lưu Vector Database và Name Mapping...")
    db.save()
    print("Hoàn tất thiết lập Database!")

if __name__ == "__main__":
    main()