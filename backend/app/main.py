
from pathlib import Path
import shutil
import tempfile

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.services.prediction_service import predict_audio


app = FastAPI(
    title="Bird Species Identification API",
    description="Bird species prediction using audio and Grad-CAM",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def home():
    return {
        "message": "Bird Species Identification API is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "project": "Bird Species Identification"
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):

    allowed_extensions = {".wav", ".mp3", ".ogg"}

    extension = Path(file.filename or "").suffix.lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only WAV, MP3 and OGG audio files are allowed."
        )

    try:
        with tempfile.NamedTemporaryFile(
            suffix=extension,
            delete=False
        ) as temp_file:

            temp_path = Path(temp_file.name)

            shutil.copyfileobj(file.file, temp_file)

        result = predict_audio(temp_path)

        return {
            "message": "Prediction successful",
            "filename": file.filename,
            **result
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )

    finally:
        if "temp_path" in locals():
            temp_path.unlink(missing_ok=True)

        await file.close()
