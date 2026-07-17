import cv2
import matplotlib.pyplot as plt
import easyocr

image = cv2.imread("image.jpg")

if image is None:
    print("image not found at the path")
    exit()

image_rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

cropped = image_rgb[300:570,300:350]
rotated = cv2.rotate(cropped, cv2.ROTATE_90_COUNTERCLOCKWISE)

reader = easyocr.Reader(['en'])

results = reader.readtext(rotated)

print(results)

plt.imshow(rotated)
plt.title("Book Crop")
plt.axis("off")
plt.show()