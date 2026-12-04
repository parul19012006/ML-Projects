"""FastAPI service for the diagnosis models.

    uvicorn api.main:app --reload          # then open http://127.0.0.1:8000/docs

Weights (`best_cnn.pth`, `best_unet.pth`) are read from $MODEL_DIR (default ./models).
They are not stored in git; train them with the notebooks or download them separately.
"""
from fastapi import FastAPI, File, HTTPException, UploadFile

from src.diagnosis.inference import ModelNotAvailable, models_status, predict_classification, predict_segmentation

app = FastAPI(title="MedVision-AI diagnosis API", version="1.0",
              description="Research prototype - not for clinical use.")


@app.get("/health")
def health():
    return {"status": "ok", "models": models_status()}


def _run(fn, data: bytes):
    try:
        return fn(data)
    except ModelNotAvailable as e:
        raise HTTPException(503, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/predict/diagnosis")
async def diagnosis(file: UploadFile = File(...)):
    """Chest X-ray -> NORMAL / PNEUMONIA with probabilities and a Grad-CAM heatmap (base64 PNG)."""
    return _run(predict_classification, await file.read())


@app.post("/predict/segmentation")
async def segmentation(file: UploadFile = File(...)):
    """Brain MRI slice -> tumour mask, area and overlay (base64 PNG)."""
    return _run(predict_segmentation, await file.read())
