# Object Detection with OpenCV DNN Module

This project demonstrates real-time object detection using a pre-trained TensorFlow SSD MobileNet model. The application captures video from your webcam, detects objects, and displays bounding boxes and labels with their confidence scores.

## Features

- Real-time object detection using a webcam.
- Supports SSD MobileNet v2 COCO model for accurate and efficient object recognition.
- Displays object class names, confidence scores, and bounding boxes in real-time.

## Prerequisites

Before running the code, ensure you have the following installed:

- Python 3.6 or higher
- OpenCV 4.x
- Numpy
- Matplotlib

### Model and Class Labels

The following files are required in the working directory:

1. `frozen_inference_graph.pb`: Pre-trained model file for object detection.
2. `ssd_mobilenet_v2_coco_2018_03_29.pbtxt`: Configuration file for the model.
3. `object_detection_classes_coco.txt`: Text file containing class labels for the COCO dataset.

## Sample 

![IMG_4996](https://github.com/user-attachments/assets/f91d4458-d0cd-4076-8f45-11d4c65dd63a)

## Install and run

Use a fresh virtual environment on a desktop with a webcam. LiveDetect needs OpenCV 4.x to load the TensorFlow model with `cv2.dnn.readNetFromTensorflow` and the desktop build to display video with `cv2.imshow`.

```bash
python -m pip install "opencv-python>=4,<5" numpy matplotlib
```

From the project directory, run the detector and press **Esc** in the video window to quit.

```bash
python main.py
```
