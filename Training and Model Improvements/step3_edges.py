import cv2
import matplotlib.pyplot as plt 

image = cv2.imread("image.jpg")

if image is None:
    print("image not found at the path")
    exit()

image_rgb = cv2.cvtColor(image,cv2.COLOR_BGR2RGB)

gray = cv2.cvtColor(image_rgb,cv2.COLOR_RGB2GRAY)

# plt.imshow(gray, cmap='gray')
# plt.title("GrayScale Image")
# plt.axis("off")
# plt.show()

edges = cv2.Canny(gray, 100 ,200)

# plt.imshow(edges, cmap='gray')
# plt.title("Edge Detection")
# plt.axis("off")
# plt.show()

contours, hiearchy = cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

print("the number of contours found: ", len(contours))

contour_image = image_rgb.copy()

cv2.drawContours(
    contour_image,
    contours,
    -1,
    (0, 255, 0),
    2
)

# plt.imshow(contour_image)
# plt.title("Contours Detected")
# plt.axis("off")
# plt.show()

box_image = image_rgb.copy()

for contour in contours: 

    x,y,w,h = cv2.boundingRect(contour)

    cv2.rectangle(box_image,(x,y),(x+w,y+h),(0,255,0),2)


# plt.imshow(box_image)
# plt.title("Bounding Boxes")
# plt.axis("off")
# plt.show()

filtered_image = image_rgb.copy()

for contour in contours:

    x,y,w,h = cv2.boundingRect(contour)

    if w >30 and h > 100:
        cv2.rectangle(filtered_image,(x,y),(x+w,y+h),(0,255,0),2)

plt.imshow(filtered_image)
plt.title("filtered Image")
plt.axis("off")
plt.show()