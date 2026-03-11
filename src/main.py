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