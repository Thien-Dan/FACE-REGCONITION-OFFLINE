# AI Face Recognition System

Real-time face recognition system built from scratch using **SCRFD**, **ArcFace**, and **FAISS** — runs entirely offline on CPU or GPU (CUDA), no cloud dependency.

---

## Demo

![Demo GIF](/0514.gif)

---

## Features

- **Real-time face detection** — SCRFD-10G with 5-point landmark localization
- **Face recognition** — ArcFace embedding 512-D, cosine similarity matching
- **High-speed vector search** — FAISS `IndexFlatIP` for nearest neighbor lookup
- **Multi-threaded pipeline** — Camera, AI inference, and UI run on 3 independent threads
- **Attendance log** — Sidebar tracks recognized individuals with timestamps
- **Stable FPS** — Rolling average over 30 frames, capped at 60 Hz

---

## Tech Stack

| Component | Technology |
|---|---|
| Face Detection | SCRFD-10G (ONNX) |
| Face Recognition | ArcFace ResNet-50 (ONNX) |
| Inference Runtime | ONNX Runtime (CPU / CUDA) |
| Vector Search | FAISS (`IndexFlatIP`) |
| Image Processing | OpenCV |
| Numerical Computing | NumPy |
| Language | Python 3.9+ |

---

## Project Structure

```
CV/
├── main.py                  # Entry point — UI, camera, threading
├── build_database.py        # Script to build face vector database
│
├── src/
│   ├── config.py            # Paths and threshold configuration
│   ├── detector.py          # FaceDetector — SCRFD + face alignment
│   ├── extractor.py         # FeatureExtractor — ArcFace embedding
│   └── database.py          # VectorDB — FAISS index + name mapping
│
├── weights/
│   ├── scrfd_10g_bnkps.onnx # Face detection model
│   └── w600k_r50.onnx       # ArcFace feature extraction model
│
├── DATA/                    # Training images (one folder per person)
│   ├── Nguyen_Van_A/
│   │   ├── 1.jpg
│   │   └── 2.jpg
│   └── Tran_Thi_B/
│       └── 1.jpg
│
├── face_index.bin           # FAISS index (auto-generated)
└── name_map.pkl             # ID-to-name mapping (auto-generated)
```

---

## Installation

### Prerequisites

- Python 3.9+
- Webcam

### 1. Create virtual environment

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Linux/macOS
```

### 2. Install dependencies

```bash
pip install opencv-python numpy onnxruntime faiss-cpu
```

For **GPU acceleration** (CUDA), replace with:

```bash
pip install opencv-python numpy onnxruntime-gpu faiss-gpu
```

### 3. Download model weights

Place the following ONNX files into the `weights/` directory:

| File | Model | Source |
|---|---|---|
| `scrfd_10g_bnkps.onnx` | SCRFD-10G Face Detector | [InsightFace — SCRFD](https://github.com/deepinsight/insightface/tree/master/detection/scrfd) |
| `w600k_r50.onnx` | ArcFace ResNet-50 | [InsightFace — ArcFace](https://github.com/deepinsight/insightface/tree/master/recognition/arcface_torch) |

---

## Usage

### Step 1 — Prepare dataset

Create a `DATA/` directory. Each person gets their own subfolder — the folder name is the display name:

```
DATA/
├── Nguyen_Van_A/
│   ├── photo1.jpg
│   └── photo2.jpg
└── Tran_Thi_B/
    └── photo1.jpg
```

Use 3–10 images per person with varied angles and lighting for best accuracy.

### Step 2 — Build database

```bash
python build_database.py
```

This will detect faces, align them, extract 512-D embeddings, and save the FAISS index to disk.

### Step 3 — Run recognition

```bash
python main.py
```

| Action | Function |
|---|---|
| Press `Q` | Quit the application |
| Click **RESET LIST** | Clear the attendance log |

---

## Dataset

- **Source**: Self-collected facial images, organized by person.
- **No download required** — the system uses your own images placed in the `DATA/` directory.
- **Format**: Standard image files (`.jpg`, `.png`). Each subfolder under `DATA/` represents one identity.

---

## Model / Algorithm

### System Data Flow

```mermaid
flowchart LR
    subgraph T1["Camera Thread"]
        CAM["Webcam"] --> FLIP["Flip + Lock"]
    end

    subgraph T2["AI Thread"]
        DET["SCRFD-10G\nFace Detection"]
        ALN["Face Alignment\n(RANSAC)"]
        EMB["ArcFace\nEmbedding 512-D"]
        DB["FAISS\nVector Search"]
        DET --> ALN --> EMB --> DB
    end

    subgraph T3["Main UI Thread"]
        DRAW["Draw BBox\n+ Label"]
        LOG["Attendance\nManager"]
        SIDE["Sidebar\nLog"]
        FPS["FPS Counter"]
        DRAW --> LOG --> SIDE
        DRAW --> FPS
        SIDE --> SHOW["cv2.imshow"]
        FPS --> SHOW
    end

    FLIP -- "frame (Queue)" --> DET
    DB -- "result (Lock)" --> DRAW
    FLIP -- "frame (copy)" --> DRAW
```

### Recognition Pipeline

```
Webcam Frame
    |
    v
SCRFD-10G (320x320)          -- Detect face bounding box + 5 landmarks
    |
    v
Face Alignment (RANSAC)      -- Affine warp to 112x112 canonical view
    |
    v
ArcFace ResNet-50            -- Extract 512-D embedding, L2 normalized
    |
    v
FAISS IndexFlatIP            -- Cosine similarity search (Inner Product)
    |
    v
Result: Name + Confidence Score
```

### Performance Optimizations

| Optimization | Detail |
|---|---|
| Anchor caching | SCRFD anchor coordinates computed once at initialization |
| Pre-allocated buffer | ArcFace reuses a fixed NumPy buffer, avoiding per-frame allocation |
| Queue drop policy | `Queue(maxsize=1)` — drops stale frames instead of blocking UI |
| FPS smoothing | Rolling average via `collections.deque(maxlen=30)` |
| ONNX threading | `intra_op_num_threads=4` for parallel operator execution |

---

## Results / Performance

| Device                       | FPS (UI) | AI Latency | Accuracy |
|------------------------------|----------|------------|----------|
| GPU NVIDIA GeForce RTX 4050  | ~22      | ~12ms      | ~0.75    |


---

## Future Improvements

- [ ] Support multi-face detection and recognition simultaneously
- [ ] Add anti-spoofing (liveness detection) to prevent photo/video attacks
- [ ] Export attendance log to CSV/Excel
- [ ] Build a web-based UI with Flask or FastAPI
- [ ] Integrate GPU-accelerated FAISS for larger-scale databases
- [ ] Add automatic database update — register new faces through the UI

---

## Author
 
Tran Thien Dan  
GitHub: https://github.com/Thien-Dan
Gmail: thiendan2k6@gmail.com
