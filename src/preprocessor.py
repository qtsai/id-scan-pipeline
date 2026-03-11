import cv2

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