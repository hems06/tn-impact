"""
FastAPI Inference Server for the Defect Detection System.

Endpoints:
    POST /predict       — Classify an image as PASS/FAIL + defect type
    POST /add_sample    — Upload a new sample image for a category
    POST /update_index  — Rebuild the embedding index from data/ folder
    GET  /categories    — List all defect categories
    GET  /stats         — Get sample counts per category
    POST /add_category  — Create a new defect category
"""
import os
import uuid
import time
from datetime import datetime
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from config import DATA_DIR, HOST, PORT
from model import FeatureExtractor, EmbeddingClassifier

# ---------------------------------------------------------------------------
# Initialize app and AI model
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Defect Detection API",
    description="AI-powered visual defect detection for small-scale industries",
    version="1.0.0",
)

# CORS for mobile/web access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load AI model on startup
print("\n" + "=" * 60)
print("  🔍 Defect Detection System — Starting Up")
print("=" * 60 + "\n")

extractor = FeatureExtractor()
classifier = EmbeddingClassifier(extractor)


# ---------------------------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------------------------

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Classify an uploaded image.
    Returns: status (PASS/FAIL), defect_type, confidence, all_scores
    """
    try:
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        start_time = time.time()
        result = classifier.predict(image_bytes)
        inference_time = round((time.time() - start_time) * 1000, 1)

        result["inference_time_ms"] = inference_time
        result["filename"] = file.filename or "capture.jpg"

        return JSONResponse(content=result)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


@app.post("/add_sample")
async def add_sample(
    file: UploadFile = File(...),
    category: str = Form(...)
):
    """
    Upload a new sample image for a given defect category.
    Creates the category folder if it doesn't exist.
    """
    try:
        # Sanitize category name
        category = category.strip().lower().replace(" ", "_")
        if not category:
            raise HTTPException(status_code=400, detail="Category name is required")

        # Create category folder
        cat_dir = os.path.join(DATA_DIR, category)
        os.makedirs(cat_dir, exist_ok=True)

        # Read and save file
        image_bytes = await file.read()
        if len(image_bytes) == 0:
            raise HTTPException(status_code=400, detail="Empty file uploaded")

        # Generate unique filename
        ext = os.path.splitext(file.filename or "image.jpg")[1] or ".jpg"
        filename = f"{category}_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}{ext}"
        filepath = os.path.join(cat_dir, filename)

        with open(filepath, "wb") as f:
            f.write(image_bytes)

        # Count total images in this category
        total = len([
            f for f in os.listdir(cat_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp"))
        ])

        return JSONResponse(content={
            "success": True,
            "category": category,
            "filename": filename,
            "total_in_category": total,
            "message": f"Image saved to '{category}' ({total} total samples)"
        })

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Upload error: {str(e)}")


@app.post("/update_index")
async def update_index():
    """
    Rebuild the embedding index from all images in data/ folder.
    Call this after adding new sample images.
    """
    try:
        start_time = time.time()
        results = classifier.build_index()
        build_time = round((time.time() - start_time) * 1000, 1)

        if not results:
            return JSONResponse(content={
                "success": False,
                "message": "No images found in data/ folder. Please add sample images first.",
                "categories": {},
                "build_time_ms": build_time,
            })

        return JSONResponse(content={
            "success": True,
            "message": f"Index rebuilt with {sum(results.values())} images across {len(results)} categories",
            "categories": results,
            "build_time_ms": build_time,
        })

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Index build error: {str(e)}")


@app.get("/categories")
async def get_categories():
    """Return list of all defect categories."""
    cats = classifier.get_categories()
    return JSONResponse(content={"categories": cats})


@app.get("/stats")
async def get_stats():
    """Return sample counts per category."""
    stats = classifier.get_stats()
    has_embeddings = bool(classifier.class_embeddings)
    return JSONResponse(content={
        "stats": stats,
        "total_images": sum(stats.values()),
        "total_categories": len(stats),
        "model_ready": has_embeddings,
        "indexed_categories": list(classifier.class_embeddings.keys()),
    })


@app.post("/add_category")
async def add_category(name: str = Form(...)):
    """Create a new empty defect category folder."""
    category = name.strip().lower().replace(" ", "_")
    if not category:
        raise HTTPException(status_code=400, detail="Category name is required")

    cat_dir = os.path.join(DATA_DIR, category)
    if os.path.exists(cat_dir):
        return JSONResponse(content={
            "success": True,
            "message": f"Category '{category}' already exists",
            "category": category,
        })

    os.makedirs(cat_dir, exist_ok=True)
    return JSONResponse(content={
        "success": True,
        "message": f"Category '{category}' created",
        "category": category,
    })


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "ok", "model_loaded": True}


# ---------------------------------------------------------------------------
# Serve frontend as static files
# ---------------------------------------------------------------------------
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")

if os.path.exists(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    @app.get("/")
    async def root():
        return HTMLResponse(content="<h1>Defect Detection API</h1><p>Frontend not found. Place files in /frontend/</p>")


# ---------------------------------------------------------------------------
# Run server
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", PORT))
    print(f"\n[→] Starting server at http://{HOST}:{port}")
    print(f"    Frontend: http://localhost:{port}")
    print(f"    API docs: http://localhost:{port}/docs\n")
    uvicorn.run("main:app", host=HOST, port=port, reload=False)
