import cv2
import easyocr
import numpy as np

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
