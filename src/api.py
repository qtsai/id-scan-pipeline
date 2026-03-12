from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import shutil
import uuid

from main import process_passport
from database import get_all_passports

import sys, os
sys.path.insert(0, os.path.dirname(__file__))

app = FastAPI(
    title="Passport Scanner API",
    description="Upload a passport image and extract structured data",
    version="1.0.0"
)

UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

@app.post("/scan", summary="Upload and scan a passport image")
async def scan_passport(
        file: UploadFile = File(...),
        model: str = "minicpm-v"
        # model: str = "llava"
        # model: str = "moondream"
):
    # Save uploaded file temporarily
    ext = file.filename.split(".")[-1]
    temp_path = f"{UPLOAD_DIR}/{uuid.uuid4()}.{ext}"

    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        result = process_passport(temp_path, model=model)
        return JSONResponse(content=result.model_dump())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.remove(temp_path)  # Clean up temp file

@app.get("/passports", summary="Retrieve all stored passport records")
def list_passports():
    records = get_all_passports()
    return [
        {
            "id": r.id,
            "surname": r.surname,
            "given_names": r.given_names,
            "nationality": r.nationality,
            "date_of_birth": r.date_of_birth,
            "passport_number": r.passport_number,
            "date_of_expiry": r.date_of_expiry,
            "mrz_valid": r.mrz_valid,
        }
        for r in records
    ]

@app.get("/health")
def health():
    return {"status": "ok"}