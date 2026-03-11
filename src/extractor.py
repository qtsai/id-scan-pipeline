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