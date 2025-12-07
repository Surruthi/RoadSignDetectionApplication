# RoadSignDetectionApplication
Real-time road sign detection using YOLOv8 and Faster RCNN trained on 22 classes. Signs with >=80% confidence trigger audio alerts via pyttsx3. Speed limit signs use OCR (EasyOCR/Tesseract) to extract numerical values.

# Features

- Detects 22 types of road signs in real-time.
- Audio alerts for high-confidence detections.
- Extracts numerical speed limits from speed limit signs using EasyOCR and Tesseract.
- Supports both **YOLOv8** and **Faster R-CNN** models.
- Easy-to-use Streamlit interface for testing images.

# Folder Structure

roadSigns/

├── code/ # Python scripts for detection and Streamlit app

├── dataset/ # Training, validation, and test images , labels & annotations

└── trainedModel/ # YOLOv8 and Faster R-CNN trained models

# Installation

1. Clone the repository
2. Move the directory to roadSigns
3. Create a virtual environment:
      1. python3 -m venv venv
      2. source venv/bin/activate # Mac/Linux
      3. venv\Scripts\activate   # Windows
5. Install requirements
   1. pip install -r requirements.txt
6. Run the application
   2. streamlit run code/DetectRoadSigns.py or python3 -m streamlit run code/DetectRoadSigns.py

# Road Sign Detection Application
1. Upload an image / use webcam to capture an image
2. Predictions from YOLOv8 and Faster R-CNN are displayed.
3. Speed limit signs are read using EasyOCR and terresact.
4. Inference time of each model is displayed.
5. If confidence ≥ 80%, the detected sign is announced via audio.

# Results
The Road Sign Detection system was tested on real-world images using both YOLOv8 and Faster R-CNN models. The key outcomes are:
  1. Detection Accuracy: The models can accurately detect 22 types of road signs in real-time.
       1. YOLOv8: Achieved high detection accuracy with an average confidence above 96% for most road signs.
       2. Faster R-CNN: Struggles to detect signs correctly with the average accuracy of 82%.
  2. Confidence-based Alerts: When a sign is detected with confidence ≥ 80%, an audio alert is triggered using pyttsx3.
  3. Speed Limit Recognition: For speed limit signs, the system extracts numerical values using OCR:
      1. EasyOCR: Correctly recognized the speed limit numbers with 74% of accuracy.
      2. Tesseract OCR: Struggled to recognize the speed limit numbers with accuracy of ~ 48%.
  4. Inference Time: Average processing time per image is optimized for real-time usage.
      1. YOLOv8 was faster with 0.1 sec
      2. Faster R-CNN took 0.98 sec
      3. Easy OCR took 0.89
      4. Terresact OCR was faster with 0.44 sec
  5. Visual Results: Detected signs are highlighted with bounding boxes and labels for easy visualization.

# Conclusion
The combination of YOLOv8 for detection and EasyOCR for numeric recognition provides an optimal balance of accuracy, speed, and reliability. The confidence-based speech module ensures only high-certainty signs are announced, supporting practical deployment in driver assistance systems. These results demonstrate that YOLOv8 with EasyOCR is the most effective approach among the evaluated models for real-time road sign detection and speed-limit extraction.
