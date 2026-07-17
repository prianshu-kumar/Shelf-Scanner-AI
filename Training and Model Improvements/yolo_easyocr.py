import cv2
import easyocr
from ultralytics import YOLO
import matplotlib.pyplot as plt
import numpy as np
import re
from difflib import SequenceMatcher

# Loading the Models
model = YOLO("yolov8n.pt")
reader = easyocr.Reader(['en'])

# Image preprocessing for ocr
def preprocess_image(img):
    gray = cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    blurred = cv2.GaussianBlur(enhanced,(3,3),0)

    return blurred


# Roatate helper 
def rotate_image(img,angle):
    if angle == 90:
        return cv2.rotate(img,cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img,cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img,cv2.ROTATE_90_COUNTERCLOCKWISE)
    return img

# Cleaning the text
def clean_text(text):
    text = text.upper()
    text = re.sub(r"[^A-Z0-9 ]", " ", text)
    text = " ".join(text.split())
    return text.strip()

# OCR with rotation handling : Gives the raw text
def run_ocr_all(img):
    results_all = []

    for angle in [0, 90, 180, 270]:
        rotated = rotate_image(img, angle)
        results = reader.readtext(rotated)

        for bbox, text, conf in results:
            if conf > 0.3: # type: ignore
                cleaned = clean_text(text)
                if len(cleaned) > 2:
                    results_all.append(cleaned)

    return results_all

# Find Similarity : helper for cluster_text
def similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

#  Cluster Similar texts
def cluster_texts(texts, threshold=0.7):
    clusters = []

    for text in texts:
        placed = False

        for cluster in clusters:
            if similarity(text, cluster[0]) > threshold:
                cluster.append(text)
                placed = True
                break

        if not placed:
            clusters.append([text])

    return clusters

# Helper for run get_clean_book_title
def pick_best(cluster):
    return max(cluster, key=len)

# OCR Main
def get_clean_book_title(img):
    raw_texts = run_ocr_all(img)

    if not raw_texts:
        return "UNKNOWN"

    clusters = cluster_texts(raw_texts)

    best_candidates = [pick_best(c) for c in clusters]

    return max(best_candidates, key=len)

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

            # OCR Stage
            preprocessed = preprocess_image(crop)
            title = get_clean_book_title(preprocessed)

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
    cv2.destroyAllWindows

#Run
process_image("image.jpg")