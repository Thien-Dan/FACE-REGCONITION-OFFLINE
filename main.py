import cv2
import time
from collections import deque
import threading
import queue
from datetime import datetime
from src.detector import FaceDetector
from src.extractor import FeatureExtractor
from src.database import VectorDB

# ==========================================
# CẤU HÌNH GIAO DIỆN
# ==========================================
WIN_NAME  = "AI FACE RECOGNITION SYSTEM"
CAM_W, CAM_H = 640, 480
SIDEBAR_W = 250
CANVAS_W  = CAM_W + SIDEBAR_W

COLOR_PRIMARY = (255, 150, 50)   # Màu cam thương hiệu
COLOR_ACCENT  = (0, 255, 100)    # Xanh lá (đã nhận diện)
COLOR_DANGER  = (50, 50, 255)    # Đỏ (unknown)

# =====================================================================
# THREAD CAMERA: Luôn giữ frame mới nhất, tránh buffer cũ tích tụ
# =====================================================================
class CameraStream:
    def __init__(self, src=0, width=640, height=480):
        self.cap = cv2.VideoCapture(src)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        # Giảm buffer camera xuống 1 để luôn lấy frame mới nhất
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.frame = None
        self.ret   = False
        self.lock  = threading.Lock()
        self.running = True

        self._thread = threading.Thread(target=self._update, daemon=True)
        self._thread.start()

    def _update(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                with self.lock:
                    self.ret   = ret
                    self.frame = frame

    def read(self):
        with self.lock:
            if self.frame is None:
                return False, None
            return self.ret, self.frame.copy()

    def stop(self):
        self.running = False
        self._thread.join()
        self.cap.release()

# =====================================================================
# THREAD AI: Chạy detect + extract trên thread riêng, không block UI
# =====================================================================
class AIWorker:
    def __init__(self, detector, extractor, db):
        self.detector  = detector
        self.extractor = extractor
        self.db        = db

        # Queue nhỏ: chỉ giữ 1 frame để xử lý, tránh trễ tích lũy
        self.input_queue = queue.Queue(maxsize=1)

        # Kết quả mới nhất từ AI — danh sách các khuôn mặt
        self.results     = []  # [{"box": ..., "name": ..., "distance": ...}, ...]
        self.result_lock = threading.Lock()

        self.running = True
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self):
        while self.running:
            try:
                frame = self.input_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            boxes, landmarks_list = self.detector.detect(frame, max_faces=5)

            new_results = []
            for box, lmk in zip(boxes, landmarks_list):
                aligned_face = self.detector.align(frame, lmk)
                embedding    = self.extractor.extract(aligned_face)
                name, distance = self.db.search(embedding)
                new_results.append({"box": box, "name": name, "distance": distance})

            with self.result_lock:
                self.results = new_results

    def submit(self, frame):
        """Gửi frame để xử lý. Nếu queue đầy thì bỏ qua (không chờ)."""
        try:
            # frame đã là bản copy từ cam.read(), không cần copy thêm
            self.input_queue.put_nowait(frame)
        except queue.Full:
            pass  # AI đang bận, giữ nguyên kết quả cũ

    def get_results(self):
        with self.result_lock:
            return list(self.results)

    def stop(self):
        self.running = False
        self._thread.join()

# ==========================================
# QUẢN LÝ DANH SÁCH NHẬN DIỆN (LOG)
# ==========================================
class AttendanceManager:
    def __init__(self):
        self.detected_list = {}  # {name: time_string}

    def add(self, name):
        # Chỉ ghi lần đầu tiên phát hiện — không ghi đè timestamp cũ
        if name != "Unknown" and name not in self.detected_list:
            now = datetime.now().strftime("%H:%M:%S")
            self.detected_list[name] = now

    def reset(self):
        self.detected_list.clear()

# ==========================================
# XỬ LÝ SỰ KIỆN CHUỘT (CHO NÚT RESET)
# ==========================================
reset_clicked = False

def on_mouse(event, x, y, flags, param):
    global reset_clicked
    if event == cv2.EVENT_LBUTTONDOWN:
        # Tọa độ nút Reset nằm ở sidebar bottom
        if CAM_W + 20 < x < CANVAS_W - 20 and CAM_H - 60 < y < CAM_H - 20:
            reset_clicked = True

# ==========================================
# HÀM CHÍNH
# ==========================================
def main():
    global reset_clicked

    print("--- KHỞI ĐỘNG HỆ THỐNG NHẬN DIỆN KHUÔN MẶT ---")
    detector  = FaceDetector()
    extractor = FeatureExtractor()
    db        = VectorDB()

    print("Đang nạp cơ sở dữ liệu...")
    db.load()

    # Khởi động camera stream riêng
    cam = CameraStream(src=0, width=CAM_W, height=CAM_H)
    time.sleep(0.5)  # Chờ camera ổn định

    # Khởi động AI worker và attendance manager
    ai      = AIWorker(detector, extractor, db)
    manager = AttendanceManager()

    cv2.namedWindow(WIN_NAME)
    cv2.setMouseCallback(WIN_NAME, on_mouse)

    print("Hệ thống đã sẵn sàng! Nhấn phím 'q' để thoát.")

    frame_count  = 0
    SUBMIT_EVERY = 2
            # Gửi frame vào AI mỗi 3 frame
    FPS_CAP      = 30      # Giới hạn vòng lặp chính (Hz)
    FRAME_TIME   = 1.0 / FPS_CAP

    # Rolling average FPS — dùng 30 mẫu thời gian gần nhất
    frame_times: deque = deque(maxlen=30)
    prev_time = time.perf_counter()

    while True:
        ret, frame = cam.read()
        if not ret or frame is None:
            time.sleep(0.01)
            continue

        frame_count += 1

        # Chỉ gửi frame sang AI worker định kỳ
        if frame_count % SUBMIT_EVERY == 0:
            ai.submit(frame)

        # Lấy kết quả mới nhất từ AI (không chờ)
        results = ai.get_results()

        # ------------------------------------------------------------------
        # Tạo canvas tổng thể (camera + sidebar)
        # ------------------------------------------------------------------
        canvas = cv2.copyMakeBorder(
            frame,
            top=0, bottom=0, left=0, right=SIDEBAR_W,
            borderType=cv2.BORDER_CONSTANT,
            value=(30, 30, 30)
        )

        # ---- VẼ KẾT QUẢ NHẬN DIỆN TRÊN CAMERA (tối đa 5 mặt) ----
        for result in results:
            x_min, y_min, x_max, y_max = map(int, result["box"])
            color = COLOR_ACCENT if result["name"] != "Unknown" else COLOR_DANGER
            cv2.rectangle(canvas, (x_min, y_min), (x_max, y_max), color, 2)
            text = f"{result['name']} ({result['distance']:.2f})"
            cv2.putText(canvas, text, (x_min, y_min - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

            # Thêm vào danh sách log
            manager.add(result["name"])

        # ---- FPS (rolling average) ----
        curr_time = time.perf_counter()
        frame_times.append(curr_time - prev_time)
        prev_time = curr_time
        avg_fps = len(frame_times) / max(sum(frame_times), 1e-6)
        cv2.putText(canvas, f"FPS: {int(avg_fps)}", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, COLOR_PRIMARY, 2)

        # Giới hạn tốc độ vòng lặp — tránh CPU spin, ổn định FPS
        elapsed = time.perf_counter() - curr_time
        sleep_t = FRAME_TIME - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

        # ------------------------------------------------------------------
        # VẼ SIDEBAR
        # ------------------------------------------------------------------
        # Tiêu đề sidebar
        cv2.putText(canvas, "DETECTED LOG", (CAM_W + 20, 40),
                    cv2.FONT_HERSHEY_DUPLEX, 0.7, (255, 255, 255), 1)
        cv2.line(canvas, (CAM_W + 20, 55), (CANVAS_W - 20, 55), (100, 100, 100), 1)

        # Hiển thị danh sách (tối đa 10 người gần nhất)
        y_offset = 90
        for name, timestamp in list(manager.detected_list.items())[-10:]:
            cv2.circle(canvas, (CAM_W + 30, y_offset - 5), 4, COLOR_ACCENT, -1)
            cv2.putText(canvas, f"{name[:15]}", (CAM_W + 45, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.putText(canvas, f"{timestamp}", (CANVAS_W - 75, y_offset),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (120, 120, 120), 1)
            y_offset += 30

        # Vẽ nút Reset
        btn_color = (80, 80, 80)
        if reset_clicked:
            btn_color = COLOR_DANGER
            manager.reset()
            reset_clicked = False

        cv2.rectangle(canvas, (CAM_W + 20, CAM_H - 60), (CANVAS_W - 20, CAM_H - 20),
                      btn_color, -1)
        cv2.putText(canvas, "RESET LIST", (CAM_W + 50, CAM_H - 33),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Hiển thị canvas
        cv2.imshow(WIN_NAME, canvas)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Dọn dẹp
    cam.stop()
    ai.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()