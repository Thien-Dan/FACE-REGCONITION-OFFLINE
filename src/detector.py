import cv2
import numpy as np
import onnxruntime as ort
from .config import SCRFD_MODEL_PATH, DET_THRESHOLD, IMAGE_SIZE

REFERENCE_FACIAL_POINTS = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041]
], dtype=np.float32)

class FaceDetector:
    def __init__(self):
        print("Đang nạp mô hình SCRFD...")

        # TỐI ƯU: Cấu hình SessionOptions để tận dụng tối đa CPU
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4   # Số thread cho 1 phép toán (tăng nếu CPU nhiều core)
        opts.inter_op_num_threads = 1   # Số thread điều phối giữa các ops (1 là đủ)
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            SCRFD_MODEL_PATH,
            sess_options=opts,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )

        self.input_name = self.session.get_inputs()[0].name
        self.input_size = (320, 320)

        # TỐI ƯU: Tính sẵn anchor centers 1 lần duy nhất khi khởi tạo
        # Tránh tính lại mỗi lần gọi detect()
        self._anchor_cache = {}
        feat_stride_fpn = [8, 16, 32]
        num_anchors = 2
        for stride in feat_stride_fpn:
            h = self.input_size[1] // stride
            w = self.input_size[0] // stride
            self._anchor_cache[stride] = self._generate_anchor_centers(h, w, stride, num_anchors)

        print(f"  -> SCRFD sẵn sàng | Input: {self.input_size} | Providers: {self.session.get_providers()}")

    def detect(self, image, max_faces=5):
        """
        Phát hiện khuôn mặt trong ảnh.
        Trả về danh sách tối đa max_faces khuôn mặt (boxes, landmarks).
        Nếu không tìm thấy, trả về ([], []).
        """
        img_h, img_w = image.shape[:2]

        scale = min(self.input_size[0] / img_w, self.input_size[1] / img_h)
        new_w, new_h = int(img_w * scale), int(img_h * scale)

        resized_img = cv2.resize(image, (new_w, new_h))

        # TỐI ƯU: Dùng np.zeros với float32 trực tiếp, bỏ bước blobFromImage thừa
        blob = np.zeros((self.input_size[1], self.input_size[0], 3), dtype=np.uint8)
        blob[:new_h, :new_w, :] = resized_img

        blob = cv2.dnn.blobFromImage(blob, 1.0/128, self.input_size, (127.5, 127.5, 127.5), swapRB=True)

        outputs = self.session.run(None, {self.input_name: blob})

        boxes, landmarks = self._decode_outputs(outputs, scale)

        if len(boxes) == 0:
            return [], []

        return boxes[:max_faces], landmarks[:max_faces]

    def align(self, image, face_landmarks):
        """
        Căn chỉnh và cắt khuôn mặt dựa trên 5 điểm landmarks.
        """
        src_pts = np.array(face_landmarks, dtype=np.float32).reshape(5, 2)

        # TỐI ƯU: Dùng RANSAC thay vì LMEDS — nhanh hơn đáng kể
        # LMEDS duyệt nhiều subset hơn, không cần thiết khi landmarks đã chính xác
        tform, _ = cv2.estimateAffinePartial2D(
            src_pts,
            REFERENCE_FACIAL_POINTS,
            method=cv2.RANSAC
        )

        if tform is None:
            return cv2.resize(image, IMAGE_SIZE)

        aligned_face = cv2.warpAffine(
            image,
            tform,
            IMAGE_SIZE,
            borderValue=0.0,
            flags=cv2.INTER_LINEAR  # Rõ ràng chỉ định INTER_LINEAR (nhanh nhất)
        )

        return aligned_face

    def _decode_outputs(self, outputs, scale):
        """
        Giải mã các tensor đầu ra của mô hình SCRFD thành tọa độ thực tế.
        """
        scores_list = outputs[0:3]
        bboxes_list = outputs[3:6]
        kps_list    = outputs[6:9]

        feat_stride_fpn = [8, 16, 32]
        num_anchors = 2

        det_bboxes    = []
        det_landmarks = []
        det_scores    = []

        for idx, stride in enumerate(feat_stride_fpn):
            scores    = scores_list[idx].flatten()
            bbox_preds = bboxes_list[idx].reshape(-1, 4)
            kps_preds  = kps_list[idx].reshape(-1, 10)

            # TỐI ƯU: Lấy anchor từ cache thay vì tính lại
            anchor_centers = self._anchor_cache[stride]

            keep_idx = scores >= DET_THRESHOLD
            if not keep_idx.any():
                continue

            scores         = scores[keep_idx]
            bbox_preds     = bbox_preds[keep_idx]
            kps_preds      = kps_preds[keep_idx]
            anchor_centers = anchor_centers[keep_idx]

            bboxes    = self._distance2bbox(anchor_centers, bbox_preds * stride)
            landmarks = self._distance2kps(anchor_centers, kps_preds * stride)

            det_bboxes.append(bboxes)
            det_landmarks.append(landmarks)
            det_scores.append(scores)

        if not det_bboxes:
            return [], []

        det_bboxes    = np.vstack(det_bboxes)
        det_landmarks = np.vstack(det_landmarks)
        det_scores    = np.hstack(det_scores)

        # NMS
        cv2_boxes = [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in det_bboxes.tolist()]
        indices = cv2.dnn.NMSBoxes(cv2_boxes, det_scores.tolist(), DET_THRESHOLD, 0.4)

        final_boxes     = []
        final_landmarks = []

        if len(indices) > 0:
            for i in indices.flatten():
                final_boxes.append(det_bboxes[i] / scale)
                final_landmarks.append(det_landmarks[i].reshape(5, 2) / scale)

        return final_boxes, final_landmarks

    # --- HELPER FUNCTIONS ---

    def _generate_anchor_centers(self, height, width, stride, num_anchors):
        """Tạo lưới tọa độ tâm (Anchor Centers) — chỉ gọi 1 lần lúc __init__"""
        x = np.arange(0, width, dtype=np.float32)
        y = np.arange(0, height, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        xx = (xx.flatten() + 0.5) * stride
        yy = (yy.flatten() + 0.5) * stride
        centers = np.vstack((xx, yy)).T
        return np.repeat(centers, num_anchors, axis=0)

    def _distance2bbox(self, points, distance):
        """Chuyển đổi khoảng cách dự đoán thành tọa độ hộp [x_min, y_min, x_max, y_max]"""
        x1 = points[:, 0] - distance[:, 0]
        y1 = points[:, 1] - distance[:, 1]
        x2 = points[:, 0] + distance[:, 2]
        y2 = points[:, 1] + distance[:, 3]
        return np.column_stack((x1, y1, x2, y2))

    def _distance2kps(self, points, distance):
        """Chuyển đổi khoảng cách dự đoán thành tọa độ 5 điểm đặc trưng"""
        preds = []
        for i in range(0, distance.shape[1], 2):
            preds.extend([points[:, 0] + distance[:, i],
                          points[:, 1] + distance[:, i+1]])
        return np.column_stack(preds)