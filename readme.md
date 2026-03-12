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
id-scan-pipeline/src/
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

## STEP 5 — Run the Application

### 5.1 — Start Ollama (if not already running as a service)

```bash
# In a separate terminal
ollama serve
```

### 5.2 — Start FastAPI

```bash
# In your project terminal (with venv activated)
cd src && uvicorn api:app --reload --host 127.0.0.1 --port 8000
```

### 5.3 — Open API Docs

Navigate to: **http://localhost:8000/docs**

You'll see the interactive Swagger UI where you can upload a passport image directly in the browser.

### 5.4 — Test via command line

```bash
# Direct script test
python main.py test_images/your_passport.jpg

# Or with curl
curl -X POST "http://localhost:8000/scan" -H "accept: application/json" -F "file=@test_images/your_passport.jpg"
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