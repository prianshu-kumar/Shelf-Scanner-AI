import cv2
import matplotlib.pyplot as plt
import os

print("Current Folder:", os.getcwd())

image = cv2.imread("image.jpg")

if image is None:
    print("image not found at the path")
    exit()


print("Image Shape : ",image.shape)

image_rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

# plt.imshow(image_rgb)
# plt.title('Book Shelf')
# plt.axis("off")
# plt.show()


# cropped = image_rgb[300:570, 300:350]


# plt.imshow(cropped)
# plt.title("Cropped Section")
# plt.axis("off")
# plt.show()


image_copy = image_rgb.copy()


x1, y1 = 300, 300
x2, y2 = 350, 570


cv2.rectangle(
    image_copy,
    (x1, y1),
    (x2, y2),
    (0, 255, 0),   
    3              
)

# Show image
plt.imshow(image_copy)
plt.title("Bounding Box")
plt.axis("off")
plt.show()