import cv2
import numpy as np
import onnxruntime as ort
from .config import ARCFACE_MODEL_PATH

class FeatureExtractor:
    def __init__(self):
        print("Đang nạp model ArcFace...")

        # TỐI ƯU: Cấu hình SessionOptions tương tự detector
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 4
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        self.session = ort.InferenceSession(
            ARCFACE_MODEL_PATH,
            sess_options=opts,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )
        self.input_name = self.session.get_inputs()[0].name

        # TỐI ƯU: Chuẩn bị sẵn buffer đầu vào (tránh cấp phát bộ nhớ mỗi lần gọi)
        self._input_buffer = np.empty((1, 3, 112, 112), dtype=np.float32)

        print(f"  -> ArcFace sẵn sàng | Providers: {self.session.get_providers()}")

    def _preprocess(self, face_image):
        # TỐI ƯU: cvtColor trực tiếp vào buffer, tránh tạo array trung gian thừa
        img = cv2.cvtColor(face_image, cv2.COLOR_BGR2RGB)

        # TỐI ƯU: astype với copy=False để tránh sao chép nếu đã đúng dtype,
        # nhưng normalize buộc phải tạo float mới — dùng trực tiếp vào buffer
        img_f = img.astype(np.float32)
        img_f = (img_f - 127.5) / 127.5            # Normalize về [-1, 1]
        self._input_buffer[0] = img_f.transpose(2, 0, 1)  # HWC -> CHW, ghi thẳng vào buffer

        return self._input_buffer

    def extract(self, face_image):
        input_data = self._preprocess(face_image)
        embedding = self.session.run(None, {self.input_name: input_data})[0].flatten()

        # TỐI ƯU: Dùng np.linalg.norm trực tiếp rồi chia — không cần biến trung gian
        return embedding / np.linalg.norm(embedding)