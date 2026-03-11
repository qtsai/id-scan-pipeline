# 🛂 Dutch Passport OCR → Structured Database Pipeline
## Step-by-Step Installation & Build Guide

> **Environment**: Windows | Python 3.10+ | NVIDIA RTX 4060 (8GB VRAM) | Ollama installed

---

## ⚠️ Privacy & Legal Notice

Dutch passport data is **highly sensitive personal data** under GDPR (AVG in NL).
- Only process passports you are **legally authorized** to handle
- Never commit real passport images to git (add `test_images/` to `.gitignore`)
- Store the database **encrypted** in any production environment
- This guide is for **development/learning purposes only**

---

## 📐 Architecture Overview

```
Passport Image (.jpg/.png/.pdf)
        ↓
[1] Image Preprocessing     (OpenCV — deskew, enhance, crop)
        ↓
[2] VLM Field Extraction    (Ollama + minicpm-v)
        ↓
[3] MRZ OCR + Validation    (EasyOCR + mrz checksum library)
        ↓
[4] Data Validation         (Pydantic)
        ↓
[5] Structured Storage      (SQLite via SQLAlchemy)
        ↓
[6] REST API                (FastAPI)
```

---

## STEP 1 — Prerequisites

### 1.1 — Install Python 3.10+
Download from https://www.python.org/downloads/  
✅ Check **"Add Python to PATH"** during install

Verify:
```bash
python --version
```

### 1.2 — Install Ollama
Download from https://ollama.com  
After install, verify Ollama is running:
```bash
ollama --version
```

### 1.3 — Pull Recommended VLM Models

```bash
# Best accuracy/VRAM balance for RTX 4060 (fits in ~5GB)
ollama pull minicpm-v

# Alternatives (already installed or lighter options):
ollama pull moondream        # ~2GB VRAM — fastest
ollama pull llava:7b         # ~4GB VRAM — good quality
ollama pull llava-phi3       # ~3GB VRAM — good balance
```

> **Recommendation**: Use `minicpm-v` as primary. Fall back to `moondream` if VRAM is tight.

---

## STEP 2 — Project Setup

### 2.1 — Create Project Directory

```bash
mkdir id-scan-pipeline
cd id-scan-pipeline
```

### 2.2 — Create Virtual Environment

```bash
python -m venv id-scan-pipeline-env

id-scan-pipeline-env\Scripts\activate

```

You should see `(id-scan-pipeline-env)` in your terminal prompt.

### 2.3 — Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

> ⚠️ **Do NOT install `paddleocr` or `paddlepaddle-gpu`** — these cause DLL conflicts on Windows with CUDA. This guide uses **EasyOCR** instead, which works natively on Windows with NVIDIA GPUs.

---

## STEP 3 — Project File Structure

Create the following structure:

```
id-scan-pipeline/
├── main.py               ← Entry point / orchestrator
├── preprocessor.py       ← Image cleanup & enhancement
├── extractor.py          ← VLM extraction via Ollama
├── mrz_parser.py         ← MRZ line parsing & checksum validation
├── models.py             ← Pydantic + SQLAlchemy models
├── database.py           ← Database setup & save logic
├── api.py                ← FastAPI REST endpoints
├── requirements.txt      ← Dependencies
├── .gitignore
└── test_images/          ← Put test images here (gitignored)
```

Create the gitignore:
```bash
echo "test_images/" >> .gitignore
echo "*.db" >> .gitignore
echo "id-scan-pipeline-env/" >> .gitignore
echo "__pycache__/" >> .gitignore
```

---

## STEP 4 — Write the Code

### 4.1 — `models.py`

```python
from pydantic import BaseModel
from typing import Optional
from sqlalchemy import Column, String, Integer, create_engine
from sqlalchemy.orm import DeclarativeBase

class PassportData(BaseModel):
    surname: Optional[str] = None
    given_names: Optional[str] = None
    nationality: Optional[str] = None
    date_of_birth: Optional[str] = None
    sex: Optional[str] = None
    date_of_expiry: Optional[str] = None
    passport_number: Optional[str] = None
    place_of_birth: Optional[str] = None
    personal_number: Optional[str] = None
    mrz_line1: Optional[str] = None
    mrz_line2: Optional[str] = None
    mrz_valid: bool = False

class Base(DeclarativeBase):
    pass

class PassportRecord(Base):
    __tablename__ = "passports"
    id               = Column(Integer, primary_key=True, autoincrement=True)
    surname          = Column(String)
    given_names      = Column(String)
    nationality      = Column(String)
    date_of_birth    = Column(String)
    sex              = Column(String)
    date_of_expiry   = Column(String)
    passport_number  = Column(String)
    place_of_birth   = Column(String)
    personal_number  = Column(String)
    mrz_line1        = Column(String)
    mrz_line2        = Column(String)
    mrz_valid        = Column(String)
```

---

### 4.2 — `database.py`

```python
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from models import Base, PassportRecord, PassportData

engine = create_engine("sqlite:///passports.db", echo=False)
Base.metadata.create_all(engine)

def save_passport(data: PassportData) -> int:
    with Session(engine) as session:
        record = PassportRecord(**data.model_dump())
        session.add(record)
        session.commit()
        session.refresh(record)
        print(f"✅ Saved record ID {record.id}: {data.surname}, {data.given_names}")
        return record.id

def get_all_passports() -> list[PassportRecord]:
    with Session(engine) as session:
        return session.query(PassportRecord).all()
```

---

### 4.3 — `preprocessor.py`

```python
import cv2
import numpy as np

def preprocess_passport(image_path: str) -> str:
    """
    Enhance passport image quality for better VLM/OCR recognition.
    Returns path to enhanced image.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    # Convert to grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, h=10)

    # CLAHE contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # Save enhanced version
    output_path = image_path.rsplit(".", 1)[0] + "_enhanced.jpg"
    cv2.imwrite(output_path, enhanced)
    print(f"📸 Enhanced image saved: {output_path}")
    return output_path
```

---

### 4.4 — `extractor.py`

```python
import ollama
import json
import base64

EXTRACTION_PROMPT = """You are a document data extraction assistant.
Extract ALL visible text fields from this passport image and return ONLY a valid JSON object.
Use exactly these keys:

{
  "surname": "",
  "given_names": "",
  "nationality": "",
  "date_of_birth": "DD MMM YYYY",
  "sex": "M or F",
  "date_of_expiry": "DD MMM YYYY",
  "passport_number": "",
  "place_of_birth": "",
  "personal_number": "",
  "mrz_line1": "",
  "mrz_line2": ""
}

Return ONLY the JSON object. No explanation, no markdown, no preamble."""

def extract_with_vlm(image_path: str, model: str = "minicpm-v") -> dict:
    with open(image_path, "rb") as f:
        image_data = base64.b64encode(f.read()).decode("utf-8")

    print(f"🤖 Running VLM extraction with model: {model}")
    response = ollama.chat(
        model=model,
        messages=[{
            "role": "user",
            "content": EXTRACTION_PROMPT,
            "images": [image_data]
        }]
    )

    raw = response["message"]["content"]

    # Extract JSON safely
    start = raw.find("{")
    end = raw.rfind("}") + 1
    if start == -1 or end == 0:
        raise ValueError(f"No JSON found in VLM response: {raw}")

    return json.loads(raw[start:end])
```

---

### 4.5 — `mrz_parser.py`

```python
import easyocr
import numpy as np
import cv2

# MRZ is always in the bottom ~20% of the passport image
def extract_mrz_region(image_path: str) -> np.ndarray:
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    mrz_region = img[int(h * 0.75):h, 0:w]  # bottom 25%
    return mrz_region

def ocr_mrz_lines(image_path: str) -> tuple[str, str]:
    """Use EasyOCR to read MRZ lines from passport."""
    reader = easyocr.Reader(["en"], gpu=True)  # RTX 4060 ✅
    mrz_img = extract_mrz_region(image_path)
    results = reader.readtext(mrz_img, detail=0, paragraph=False)

    # MRZ lines contain only A-Z, 0-9 and < characters, and are 44 chars long
    mrz_lines = [
        r.upper().replace(" ", "<")
        for r in results
        if len(r.replace(" ", "")) >= 30 and all(c.isalnum() or c in "< " for c in r)
    ]

    if len(mrz_lines) >= 2:
        return mrz_lines[0][:44], mrz_lines[1][:44]
    return "", ""

def validate_mrz(line1: str, line2: str) -> dict:
    """Validate MRZ checksums using the mrz library."""
    try:
        from mrz.checker.td3 import TD3CodeChecker
        checker = TD3CodeChecker(line1 + "\n" + line2)
        fields = checker.fields()
        return {
            "mrz_valid": checker.valid(),
            "passport_number": str(fields.document_number).strip("<"),
            "nationality": str(fields.nationality),
            "date_of_birth": str(fields.birth_date),
            "sex": str(fields.sex),
            "date_of_expiry": str(fields.expiry_date),
            "surname": str(fields.surname).replace("<", " ").strip(),
            "given_names": str(fields.names).replace("<", " ").strip(),
        }
    except Exception as e:
        print(f"⚠️  MRZ validation failed: {e}")
        return {"mrz_valid": False}
```

---

### 4.6 — `main.py`

```python
from preprocessor import preprocess_passport
from extractor import extract_with_vlm
from mrz_parser import ocr_mrz_lines, validate_mrz
from models import PassportData
from database import save_passport

def process_passport(image_path: str, model: str = "minicpm-v") -> PassportData:
    print(f"\n{'='*50}")
    print(f"Processing: {image_path}")
    print(f"{'='*50}")

    # Step 1: Preprocess image
    enhanced_path = preprocess_passport(image_path)

    # Step 2: VLM extraction
    vlm_data = extract_with_vlm(enhanced_path, model=model)
    print(f"📋 VLM extracted: {vlm_data}")

    # Step 3: MRZ OCR + checksum validation (ground truth if valid)
    line1, line2 = ocr_mrz_lines(image_path)
    if line1 and line2:
        mrz_data = validate_mrz(line1, line2)
        vlm_data["mrz_line1"] = line1
        vlm_data["mrz_line2"] = line2
        if mrz_data.get("mrz_valid"):
            print("✅ MRZ checksum valid — using MRZ data as ground truth")
            vlm_data.update(mrz_data)
        else:
            print("⚠️  MRZ invalid, keeping VLM data")
    else:
        print("⚠️  Could not extract MRZ lines")

    # Step 4: Validate with Pydantic
    passport = PassportData(**vlm_data)

    # Step 5: Save to database
    save_passport(passport)

    return passport


if __name__ == "__main__":
    import sys
    image = sys.argv[1] if len(sys.argv) > 1 else "test_images/passport.jpg"
    result = process_passport(image)
    print(f"\n✅ Final result:\n{result.model_dump_json(indent=2)}")
```

---

### 4.7 — `api.py` (FastAPI)

```python
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import shutil
import os
import uuid

from main import process_passport
from database import get_all_passports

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
```

---

## STEP 5 — Run the Application

### 5.1 — Start Ollama (if not already running as a service)

```bash
# In a separate terminal
ollama serve
```

### 5.2 — Start FastAPI

```bash
# In your project terminal (with venv activated)
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

### 5.3 — Open API Docs

Navigate to: **http://localhost:8000/docs**

You'll see the interactive Swagger UI where you can upload a passport image directly in the browser.

### 5.4 — Test via command line

```bash
# Direct script test
python main.py test_images/your_passport.jpg

# Or with curl
curl -X POST "http://localhost:8000/scan" \
  -H "accept: application/json" \
  -F "file=@test_images/your_passport.jpg"
```

---

## STEP 6 — Query Your Database

```python
from database import get_all_passports

records = get_all_passports()
for r in records:
    print(f"[{r.id}] {r.surname}, {r.given_names} | {r.nationality} | expires {r.date_of_expiry} | MRZ valid: {r.mrz_valid}")
```

Or open `passports.db` directly with [DB Browser for SQLite](https://sqlitebrowser.org/).

---

## 🔧 Troubleshooting

| Error | Cause | Fix |
|---|---|---|
| `DLL WinError 127` | PaddlePaddle CUDA conflict | Don't install PaddlePaddle; use EasyOCR only |
| `ollama.ResponseError` | Model not pulled | Run `ollama pull minicpm-v` |
| `No JSON found in VLM response` | Model returned text instead of JSON | Try a larger model or adjust prompt |
| `CUDA out of memory` | VRAM exceeded | Switch to `moondream` (2GB) or set `gpu=False` in EasyOCR |
| `FileNotFoundError` | Wrong image path | Check path, use forward slashes or raw strings `r"C:\..."` |
| `mrz validation failed` | Low quality scan / MRZ not readable | Improve scan quality; pipeline falls back to VLM data |

### Force CPU-only (if GPU issues persist)

In `extractor.py` — no GPU flag needed (Ollama handles this).  
In `mrz_parser.py`, change:
```python
reader = easyocr.Reader(["en"], gpu=False)  # CPU fallback
```

---

## 🚀 Next Steps (Optional Improvements)

- **PDF support**: Add `pdf2image` to convert scanned PDF passports to images before processing
- **Confidence scoring**: Flag extractions where VLM and MRZ data disagree
- **Web frontend**: Add a simple HTML upload form to `api.py` using FastAPI's `StaticFiles`
- **Encryption**: Use SQLCipher (`sqlcipher3`) for encrypted database storage
- **Batch processing**: Add a `/scan-batch` endpoint that accepts a ZIP of images
- **Docker**: Containerize the app (note: Ollama needs to run as a separate service)