from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

image = cv2.imread("image.jpg")

if image is None:
    print("the image is not located at the path")
    exit()

results = model(image)

# annotated_frame = results[0].plot()

# # cv2.imshow("YOLO",annotated_frame)
# # cv2.waitKey(0)
# # cv2.destroyAllWindows()

# for r in results:
#     boxes = r.boxes

#     for box in boxes:
#         x1,y1,x2,y2 = map(int, box.xyxy[0])

#         crop = image[y1:y2, x1:x2]

#         cv2.imshow("Book crop", crop)
#         cv2.waitKey(0)

# Improving crop by padding

for r in results:
    boxes = r.boxes

    for box in boxes:
        conf = float(box.conf[0])
        if conf < 0.4:
            continue

        x1,y1,x2,y2 = map(int, box.xyxy[0])

        pad = 5 

        h, w, _ = image.shape

        x1 = max(0, x1 - pad)
        y1 = max(0, y1 - pad)
        x2 = min(w, x2 + pad)
        y2 = min(h, y2 + pad)

        crop = image[y1:y2, x1:x2]

        cv2.imshow("Book crop", crop)
        cv2.waitKey(0)