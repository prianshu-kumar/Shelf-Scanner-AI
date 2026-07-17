import cv2
from ultralytics import YOLO
import re
from paddleocr import PaddleOCR
import numpy as np 

# Loading the Models
model = YOLO("yolov8n.pt")
ocr = PaddleOCR(use_textline_orientation=True,lang='en')

# Text cleaning 
def clean_text(text):
    text = text.upper()

    # keep letters/numbers/spaces only
    text = re.sub(r"[^A-Z0-9 ]", " ", text)

    # remove extra spaces
    text = " ".join(text.split())

    return text.strip()

# Preprocess
def preprocess_for_ocr(img):

    # upscale image (VERY IMPORTANT)
    img = cv2.resize(
        img,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC
    )

    # grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # contrast enhancement
    gray = cv2.equalizeHist(gray)

    # slight blur removal / sharpening
    sharpen_kernel = np.array([
        [-1,-1,-1],
        [-1, 9,-1],
        [-1,-1,-1]
    ])

    sharp = cv2.filter2D(gray, -1, sharpen_kernel)

    # PaddleOCR expects a 3-channel image for normalization
    sharp_rgb = cv2.cvtColor(sharp, cv2.COLOR_GRAY2RGB)
    return sharp_rgb

# OCR 
def extract_text(crop):

    angles = [0, 90, 270]

    best_text = "UNKNOWN"
    best_conf = 0

    for angle in angles:

        # rotate
        if angle == 90:
            rotated = cv2.rotate(crop, cv2.ROTATE_90_CLOCKWISE)

        elif angle == 270:
            rotated = cv2.rotate(crop, cv2.ROTATE_90_COUNTERCLOCKWISE)

        else:
            rotated = crop.copy()

        # preprocess
        processed = preprocess_for_ocr(rotated)

        # OCR result
        result = ocr.predict(processed)

        if result is None:
            continue

        # parse PaddleOCR output defensively (different versions/outputs exist)
        for line in result:
            if not line:
                continue

            for word_info in line:
                # Typical PaddleOCR entry: [bbox, (text, confidence)]
                # But some outputs can vary; handle gracefully.
                try:
                    text = word_info[1][0]
                    confidence = float(word_info[1][1])
                except Exception:
                    # Fallbacks for unexpected shapes
                    if isinstance(word_info, (list, tuple)) and len(word_info) >= 2:
                        second = word_info[1]
                        if isinstance(second, (list, tuple)) and len(second) >= 2:
                            text = str(second[0])
                            try:
                                confidence = float(second[1])
                            except Exception:
                                confidence = 0.0
                        elif isinstance(second, str):
                            text = second
                            confidence = 1.0
                        else:
                            # give up on this entry
                            continue
                    else:
                        continue

                if confidence > 0.1:
                    cleaned = clean_text(text)
                    if len(cleaned) > 2 and confidence > best_conf:
                        best_conf = confidence
                        best_text = cleaned

    return best_text

# Main pipeline 
def process_image(image_path):
    image = cv2.imread(image_path)

    if image is None: 
        print("the image is not found")
        exit()

    orignial = image.copy()


    #YOLO
    results = model(image)

    detected_books = []

    for r in results:
        boxes  = r.boxes

        for box in boxes:
            conf = float(box.conf[0])
            if conf < 0.3:
                continue

            x1,y1,x2,y2 = map(int,box.xyxy[0])

            pad = 5
            h, w, _ = image.shape

            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)

            crop = image[y1:y2,x1:x2]
            # cv2.imshow("crop", crop)
            # cv2.waitKey(0)
            # Skip invalid crops
            if crop.size == 0 or crop.shape[0] == 0 or crop.shape[1] == 0:
                continue

            # OCR Stage
            title = extract_text(crop)
            detected_books.append(title)

            # Draw bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, title[:20], (x1, y1 - 5),cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    # Show output
    print("\n📚 DETECTED BOOKS:")
    for i,book in enumerate(detected_books,1):
        print(f"{i}. {book}")

    cv2.imshow("Shelf Scanner AI", image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# Run
process_image("image.jpg")