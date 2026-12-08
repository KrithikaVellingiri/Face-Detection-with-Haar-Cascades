# Face-Detection-with-Haar-Cascades

##  Developed By

- **Name:** Krithika V
- **Register No:** 212225040194

## Aim

To develop a Python program using OpenCV to perform the following image processing and computer vision operations:

1. Extract Region of Interest (ROI) from an image.
2. Perform face detection using Haar Cascades in static images.
3. Perform eye detection in images.
4. Perform real-time face detection with labels using a webcam.
   
---

## Software Required

Python 3.7 or above
Anaconda
OpenCV (opencv-python)
NumPy
Matplotlib
Jupyter Notebook or Python IDE (VS Code / PyCharm)

---

##  Algorithm

I. Load and Display Images
- Import the required libraries: NumPy, OpenCV, and Matplotlib.
- Load grayscale images using cv2.imread() with flag 0.
- Display the images using plt.imshow() with cmap='gray'.

II. Load Haar Cascade Classifiers
- Load the pre-trained Haar Cascade XML files for face detection and eye detection.
- Initialize the classifiers using cv2.CascadeClassifier().

III. Perform Face Detection in Images
- Define a function named detect_face() that creates a copy of the input image.
- Use face_cascade.detectMultiScale() to detect faces.
- Draw white rectangles around the detected faces with thickness 10.
- Return the processed image containing the detected faces.

IV. Perform Eye Detection in Images
- Define a function named detect_eyes() that creates a copy of the input image.
- Use eye_cascade.detectMultiScale() to detect eyes.
- Draw white rectangles around the detected eyes with thickness 10.
- Return the processed image containing the detected eyes.

V. Display Detection Results on Images
- Call the detect_face() or detect_eyes() function on the loaded images.
- Display the processed images using plt.imshow() with cmap='gray'.
- Highlight the detected regions using rectangular bounding boxes.

VI. Perform Real-Time Face Detection Using Webcam
- Capture video from the webcam using cv2.VideoCapture(0).
- Create a loop to continuously read frames from the webcam.
- Apply the detect_face() function to each video frame.
- Display the video frames with rectangles around detected faces.
- Press the ESC key (key code 27) to exit the loop.
- Release the video capture using cap.release().
- Close all OpenCV windows using cv2.destroyAllWindows().
   
---

## PROGRAM

```

import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('udhaya.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

roi = image[480:700, 360:520]
mask = np.zeros_like(image)
mask[480:700, 360:520] = roi

segmented_roi = cv2.bitwise_and(image, mask)

segmented_roi_rgb = cv2.cvtColor(segmented_roi, cv2.COLOR_BGR2RGB)
plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


import cv2
import numpy as np
import matplotlib.pyplot as plt

image = cv2.imread('img.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

blurred_image = cv2.GaussianBlur(gray_image, (5, 5), 0)

edges = cv2.Canny(blurred_image, 50, 150)

plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

contours, _ = cv2.findContours(
    edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:
        x, y, w, h = cv2.boundingRect(contour)
        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

plt.imshow(cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB))
plt.title("Handwriting Detection")
plt.axis('off')


import urllib.request

url1 = "https://raw.githubusercontent.com/chuanqi305/MobileNet-SSD/master/deploy.prototxt"

url2 = "https://github.com/chuanqi305/MobileNet-SSD/raw/master/mobilenet_iter_73000.caffemodel"

urllib.request.urlretrieve(url1, "deploy.prototxt")
urllib.request.urlretrieve(url2, "mobilenet_iter_73000.caffemodel")


import cv2
import matplotlib.pyplot as plt

config_file = "deploy.prototxt"
weights = "mobilenet_iter_73000.caffemodel"

net = cv2.dnn.readNetFromCaffe(config_file, weights)

image = cv2.imread("img_2.jpeg")

if image is None:
    print("Error: Image not found. Check the image path.")

else:
    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=0.007843,
        size=(300, 300),
        mean=127.5
    )

    net.setInput(blob)
    detections = net.forward()

    classes = [
        "background", "aeroplane", "bicycle", "bird", "boat",
        "bottle", "bus", "car", "cat", "chair", "cow",
        "diningtable", "dog", "horse", "motorbike", "person",
        "pottedplant", "sheep", "sofa", "train", "tvmonitor"
    ]

    height, width = image.shape[:2]

    for i in range(detections.shape[2]):
        confidence = detections[0, 0, i, 2]

        if confidence > 0.5:
            class_id = int(detections[0, 0, i, 1])

            x1 = int(detections[0, 0, i, 3] * width)
            y1 = int(detections[0, 0, i, 4] * height)
            x2 = int(detections[0, 0, i, 5] * width)
            y2 = int(detections[0, 0, i, 6] * height)

            label = classes[class_id]
            text = f"{label}: {confidence * 100:.2f}%"

            cv2.rectangle(
                image, (x1, y1), (x2, y2),
                (0, 255, 0), 2
            )

            cv2.putText(
                image, text, (x1, max(y1 - 10, 20)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0), 2
            )

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(image_rgb)
    plt.title("Object Detection using MobileNet-SSD")
    plt.axis("off")
    plt.show()

```

---

##  Output

![Output image](output_4_0.png)
![Output image](output_7_0.png)
![Output image](output_11_0.png)
![Output image](output_15_0.png)
![Output image](output_18_0.png)
![Output image](output_32_0.png)

---

##  Result

Thus, face detection, eye detection, ROI extraction, and real-time face detection using Haar Cascade classifiers were implemented successfully using OpenCV and Matplotlib.
