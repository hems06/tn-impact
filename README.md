# 🔍 DefectLens — AI Visual Defect Detection System

A low-cost, smartphone-camera-based visual defect detection system for small-scale industries. Uses AI (MobileNetV2 + few-shot learning) to detect scratches, cracks, color defects, and missing parts — all running on a normal laptop or PC, no GPU required.

---

## 🏗️ Architecture

```
┌──────────────────────┐     HTTP/WiFi      ┌─────────────────────────┐
│   Smartphone/Browser │ ◄──────────────────► │   Python Backend (PC)  │
│                      │                     │                         │
│  • Camera capture    │    POST /predict    │  • FastAPI server       │
│  • Upload images     │    POST /add_sample │  • MobileNetV2 features │
│  • View results      │    POST /update_idx │  • Cosine similarity    │
│  • Train new classes │    GET  /categories │  • Image preprocessing  │
└──────────────────────┘                     └─────────────────────────┘
                                                        │
                                               ┌────────┴────────┐
                                               │  data/ folder   │
                                               │  good/          │
                                               │  scratch/       │
                                               │  crack/         │
                                               │  color_defect/  │
                                               │  missing_part/  │
                                               └─────────────────┘
```

**Two AI modes:**
- **Embedding mode (default):** Works with 3-5 images per class. No training needed. Instant updates.
- **Fine-tune mode (optional):** Better accuracy with 50+ images. Retrains a classification head.

---

## 📦 Project Structure

```
tn-impact/
├── backend/
│   ├── main.py              # FastAPI server (all API endpoints)
│   ├── model.py             # MobileNetV2 feature extractor + classifier
│   ├── preprocess.py        # Image preprocessing (CLAHE, augmentation)
│   ├── train.py             # Optional fine-tuning training script
│   ├── config.py            # Configuration constants
│   └── requirements.txt     # Python dependencies
├── frontend/
│   ├── index.html           # Main UI (3 tabs: Inspect, Train, Dashboard)
│   ├── style.css            # Premium dark theme
│   └── app.js               # Frontend logic (camera, API calls)
├── data/                    # Sample images organized by category
│   ├── good/
│   ├── scratch/
│   ├── crack/
│   ├── color_defect/
│   └── missing_part/
├── models/                  # Saved fine-tuned model weights
├── README.md
└── run.bat                  # One-click Windows launcher
```

---

## 🚀 Quick Start

### Prerequisites
- **Python 3.9+** installed ([python.org](https://www.python.org/downloads/))
- A smartphone on the **same WiFi network** as the PC (for camera use)

### Step 1: Install Dependencies

```bash
cd tn-impact/backend
pip install -r requirements.txt
```

> **Note:** First run will download MobileNetV2 weights (~14 MB). This only happens once.

### Step 2: Start the Server

```bash
cd tn-impact/backend
python main.py
```

The server starts at `http://localhost:8000`. You'll see:
```
🔍 Defect Detection System — Starting Up
[✓] MobileNetV2 feature extractor loaded (1280-d features)
[→] Starting server at http://0.0.0.0:8000
```

### Step 3: Open the UI

- **On your PC:** Open `http://localhost:8000` in a browser
- **On your phone:** Open `http://<your-pc-ip>:8000` in the phone browser
  - Find your PC's IP: run `ipconfig` in terminal, look for IPv4 address

### Step 4: Add Training Images

1. Go to the **Train** tab
2. Select category (e.g., "good")
3. Upload 3-5 photos of good products
4. Repeat for each defect type (scratch, crack, etc.)
5. Click **"Update Model Index"**

### Step 5: Start Inspecting

1. Go to the **Inspect** tab
2. Click **"Start Camera"** or upload an image
3. Click **"Capture"** then **"Check for Defects"**
4. View the result: ✅ PASS / ❌ FAIL + defect type + confidence

---

## 📡 API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/predict` | POST | Classify image → PASS/FAIL + defect type |
| `/add_sample` | POST | Upload training image with category label |
| `/update_index` | POST | Rebuild embedding index from data/ |
| `/categories` | GET | List all defect categories |
| `/stats` | GET | Sample counts per category |
| `/add_category` | POST | Create a new defect category |
| `/health` | GET | Server health check |
| `/docs` | GET | Interactive API documentation (Swagger) |

### Example: Predict via cURL
```bash
curl -X POST http://localhost:8000/predict -F "file=@product_photo.jpg"
```

Response:
```json
{
  "status": "FAIL",
  "defect_type": "scratch",
  "confidence": 78.5,
  "all_scores": {"good": 45.2, "scratch": 78.5, "crack": 32.1},
  "inference_time_ms": 120.5
}
```

---

## ➕ Adding New Defect Types

1. **Via UI:** Go to Train → click "+ New" → enter name (e.g., "dent") → upload images → "Update Model"
2. **Via folder:** Create a new folder in `data/` (e.g., `data/dent/`), add images, then call `/update_index`
3. **Via API:**
   ```bash
   # Create category
   curl -X POST http://localhost:8000/add_category -F "name=dent"
   
   # Upload samples
   curl -X POST http://localhost:8000/add_sample -F "file=@dent1.jpg" -F "category=dent"
   
   # Rebuild index
   curl -X POST http://localhost:8000/update_index
   ```

**No retraining needed!** The embedding-based approach works instantly with new categories.

---

## 🎯 Tips for Best Results

### Image Collection
- Take photos from a **consistent angle and distance**
- Use **uniform lighting** (avoid harsh shadows)
- Capture **5-10 images per category** for reliable results
- Include slight variations in angle/lighting for robustness

### Lighting
- The system uses **CLAHE** for automatic lighting correction
- Normal workshop fluorescent lighting works well
- Avoid direct sunlight or extreme shadows

### Performance
- Inference takes **100-300ms on CPU** (near real-time)
- Building the index takes ~1 second per image
- The system uses **MobileNetV2** (3.4M params, very lightweight)

---

## ⚡ Optimization Tips for Low-End Hardware

| Optimization | How |
|---|---|
| **Reduce image size** | Change `IMAGE_SIZE` in `config.py` from 224 to 160 |
| **Use ONNX runtime** | Export model to ONNX for 2-3x faster inference |
| **Batch predictions** | Process multiple images at once |
| **Limit categories** | Fewer categories = faster comparison |
| **Use quantized model** | `torch.quantization.quantize_dynamic(model)` |

### Optional: Fine-Tuning (50+ images per class)

```bash
cd backend
python train.py
```

This retrains the classification head for higher accuracy.

---

## 🔧 Configuration

Edit `backend/config.py` to customize:

```python
IMAGE_SIZE = 224              # Input image size (reduce for speed)
CONFIDENCE_THRESHOLD = 0.55   # Below this = "uncertain"
PORT = 8000                   # Server port
```

---

## 🛠️ Tech Stack

- **Backend:** Python, FastAPI, PyTorch, OpenCV, torchvision
- **AI Model:** MobileNetV2 (transfer learning, pretrained on ImageNet)
- **Classification:** Cosine similarity on feature embeddings (few-shot)
- **Frontend:** Vanilla HTML/CSS/JS, getUserMedia API for camera
- **Storage:** Local folders + JSON for embeddings

---

## 📋 Sample Dataset Structure

```
data/
├── good/              ← 3-5 photos of non-defective products
│   ├── good_001.jpg
│   ├── good_002.jpg
│   └── good_003.jpg
├── scratch/           ← 3-5 photos showing scratches
│   ├── scratch_001.jpg
│   └── scratch_002.jpg
├── crack/             ← 3-5 photos showing cracks
│   ├── crack_001.jpg
│   └── crack_002.jpg
├── color_defect/      ← Photos with wrong color
├── missing_part/      ← Photos with missing components
└── embeddings.json    ← Auto-generated embedding index
```

**Image requirements:**
- Format: JPG, PNG, BMP, or WebP
- Resolution: Any (auto-resized to 224×224)
- Lighting: Normal workshop lighting is fine

---

## 🧪 Troubleshooting

| Issue | Solution |
|---|---|
| Camera not working on phone | Use HTTPS or open via `http://<pc-ip>:8000` |
| "No embeddings found" | Add images and click "Update Model" |
| Low confidence results | Add more sample images (5-10 per category) |
| Slow inference | Reduce `IMAGE_SIZE` in config.py |
| Port in use | Change `PORT` in config.py |

---

## 📄 License

MIT License — Free for commercial and personal use.
