import ollama
import json
import base64

EXTRACTION_PROMPT = """You are an expert document validator and analyzer specializing in identity documents.

PRIMARY TASK: First validate if this is an ID document, then extract data if valid.

DOCUMENT VALIDATION:
1. Check for ID document characteristics:
   - Passport: "PASPOORT", "PASSPORT", photo page, MRZ lines at bottom
   - ID Card: "IDENTITEITSKAART", "IDENTITY CARD", similar structure
   - Driver's License: "RIJBEWIJS", "DRIVING LICENSE", license format
2. Reject non-ID documents: animals, objects, nature, text documents, receipts, etc.
3. If ANY doubt about being an ID document, set is_valid_document to False

EXTRACTION RULES (only if valid ID document):
- Dutch passports: "PASPOORT", "KONINKRIJK DER NEDERLANDEN", MRZ lines
- Fields: "Naam/Voornamen", "Nationaliteit", "Geboortedatum", "Geslacht", "Geldig tot"
- Dates: preserve exact format (e.g., "12 JAN 1990")
- Sex: "M" for Man/Vrouw, "F" for Vrouw/Female
- Nationality: "NLD" for Dutch
- MRZ: extract exactly (44 chars each, uppercase)

OUTPUT FORMAT - Return ONLY this JSON:
{
  "is_valid_document": true/false,
  "document_type": "passport/id_card/driver_license/other",
  "surname": "",
  "given_names": "",
  "nationality": "",
  "date_of_birth": "",
  "sex": "",
  "date_of_issue": "",
  "date_of_expiry": "",
  "passport_number": "",
  "place_of_birth": "",
  "personal_number": "",
  "mrz_line1": "",
  "mrz_line2": "",
  "additional_fields": {
    "issuing_authority": "",
    "height": "",
    "document_number": ""
  },
  "rejection_reason": ""
}


ACCURACY CHECK:
- Cross-reference MRZ data with visual fields
- Ensure passport numbers match between visual and MRZ
- Verify dates are consistent
- If fields conflict, prioritize MRZ data (machine-readable)

VALIDATION LOGIC:
- If is_valid_document = false: leave all extraction fields empty, explain in rejection_reason
- If is_valid_document = true: fill all possible fields, leave rejection_reason empty
- Common rejections: "Not an ID document", "Animal image", "Object/Scene", "Text document", "No photo found"

Return ONLY the JSON object. No explanations, no markdown, no preamble."""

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