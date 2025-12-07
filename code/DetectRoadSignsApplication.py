# Importing the neccessary libraries
import streamlit as st
import torch
import time
import easyocr
import cv2
import pytesseract
import pyttsx3
import threading 
import re 
import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import torchvision.transforms as T


# Model paths
fastercnnModelPath = "../trainedModel/faster_rcnn_trained.pth"
yolov8ModelPath = "../trainedModel/yolov8_best.torchscript"

# Mapping road signs with advice
SIGN_MEANING = {
    "Bus Stop" : "Bus stop ahead.",
    "No Entry": "Do not enter.",
    "Do Not Stop": "Do Not Stop Here",
    "Do Not Turn Left": "Left turn is prohibited.",
    "Do Not Turn Right": "Right turn is prohibited.",
    "Do Not U Turn": "U tune is prohibited",
    "Enter Left": "Take Left",
    "Green Light": "Keep Going",
    "Split ways": "Connection ahead",
    "No Parking": "Parking is not allowed here.",
    "Parking": "Parking ahead",
    "Pedestrian Crossing": "Pedestrian crossing ahead.",
    "Zebra Crossing": "Crossing ahead. slow down",
    "Railway Crossing": "Railway Crossing ahead",
    "Red Light" : "Stop! Wait for Green!",
    "Stop": "Stop.",
    "Intersection": "Intersection ahead.",
    "Traffic Light": "Traffic Light ahead",
    "U Turn" : "U turn is allowed",
    "Warning": "Warning ahead",
    "Yellow Light" : "Slow Down !",
    "Animal Crossing": "Animal Crossing ahead",
    "Dead End": "Dead End",
    "No Horn": "Horn is prohibited",
    "Roundabout": "Roundabout ahead",
    "Spead Breaker": "Slow down, Speed Breaker ahead",
    "Speed Limit": "Speed limit detected.",
    "School Zone": "School zone. Slow down."
}

# Load FasterRCNN
@st.cache_resource
def loadFasterRCNN(numClasses=23):
    model = fasterrcnn_resnet50_fpn(pretrained=True)
    inFeatures = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(inFeatures, numClasses)
    stateDict = torch.load(fastercnnModelPath, map_location="cpu")
    filtered_dict = {k: v for k, v in stateDict.items()
                 if not k.startswith("roi_heads.box_predictor")}
    
    model.load_state_dict(filtered_dict, strict=False)
    model.eval()
    return model

# Load YOLO V8 model
@st.cache_resource
def loadYoloV8Model():
    model = YOLO(yolov8ModelPath) 
    return model

# Load Easy OCR
@st.cache_resource
def loadEasyOCRReader():
    return easyocr.Reader(['en'], gpu=False)

# Loading the models
yoloModel = loadYoloV8Model()
fasterRCNNModel = loadFasterRCNN()
easyOCRReader = loadEasyOCRReader()

# Annouce the detected road sign
def speak_now(text):
    def _speak_thread():
        try:
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            
            engine.say(text) 
            engine.runAndWait()
            engine.stop()
        except Exception as e:
            print(f"Audio Error: {e}")

    thread = threading.Thread(target=_speak_thread)
    thread.start()

# Preprocess the image for OCR
def preProcessTheImage(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    lap = cv2.Laplacian(gray, cv2.CV_8U)
    gray = cv2.addWeighted(gray, 0.75, lap, 0.25, 0)
    kernel = np.array([[0, -1, 0],
                        [-1, 5, -1],
                        [0, -1, 0]])
    sharp = cv2.filter2D(gray, -1, kernel)
    thresh = cv2.adaptiveThreshold(
        sharp, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        31, 10
    )

    h, w = thresh.shape
    scale = 3
    thresh = cv2.resize(thresh, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)

    kernel = np.ones((3, 3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    return thresh


# extract the speed limit using easy OCR
def extractSpeedLimitUsingEasyOCR(crop):
    start = time.time()
    thresh = preProcessTheImage(crop)
    results = easyOCRReader.readtext(thresh, detail=1)
    for (bbox, text, prob) in results:
        clean = text.upper().replace(" ", "")
        # Search for 2 or 3 digit number
        match = re.search(r'\d{2,3}', clean)

        if match:
            end = time.time()
            return match.group(), end - start
        
    end = time.time()   
    return None, end - start

# extract the speed limit using tesseract
def extractSpeedLimitUsingTesseract(crop):
    start = time.time()
    thresh = preProcessTheImage(crop)
    # Filter the numbers alone
    custom_config = r"-c tessedit_char_whitelist=0123456789 --psm 7"
    text = pytesseract.image_to_string(thresh, config=custom_config)
    # Search for 2 or 3 digit number
    match = re.search(r'\b\d{2,3}\b', text)
    end = time.time()
    if match:
        return match.group(), end - start

    return None, end - start

def addToSpokenQueue(topScore, meaning, spokenQueue, modelType):
    # Announce only if the confidence gate is greater than and equal to above 80 percent
    if topScore >= 0.80:
        spokenQueue.append(modelType + "says  ")
        spokenQueue.append(meaning)
        st.success("This road sign meets the 80% confidence threshold and will be announced.")
    else:
        st.warning(f"Confidence is {topScore:.2f}. Not announcing (requires 0.80+).")

def speedLimitEasyOCR(cropNp):
    # extract speed value using easy OCR
    speedValueEasyOCR,timeTaken = extractSpeedLimitUsingEasyOCR(cropNp)
    st.write(f"Easy OCR detected Speed limit is {speedValueEasyOCR}")
    if (timeTaken > 0):
        st.write(f"**Time Taken By Easy OCR :** {timeTaken:.4f} sec")
    if speedValueEasyOCR is not None:
        meaning = "Speed Limit "+ speedValueEasyOCR
        return meaning
    else :
        return "Speed Limit Detected"

def speedLimitTerresact(cropNp):
    # extract speed value using tesseract OCR
    speedValueTesseract,timeTaken = extractSpeedLimitUsingTesseract(cropNp)
    st.write(f"Tesseract OCR detected Speed limit is {speedValueTesseract}")
    if (timeTaken > 0):
        st.write(f"**Time Taken By Tesseract OCR :** {timeTaken:.4f} sec")

# detecting the sign in the uploaded image using faster RCNN
def detectUsingFasterRCNN(img, img_np, spokenQueue):
    # Convert to tensor
    transform = T.Compose([T.ToTensor()])
    imgTensor = transform(img_np)

    start = time.time()
    with torch.no_grad():
        outputs = fasterRCNNModel([imgTensor])
    end = time.time()
    # Calculating the time take by faster RCNN
    fasterRCNNTime = end - start

    # Draw bounding boxes
    draw = ImageDraw.Draw(img)
    boxes = outputs[0].get("boxes", torch.empty((0, 4))).cpu().numpy()
    labels = outputs[0].get("labels", torch.empty((0,), dtype=torch.int64)).cpu().numpy()
    scores = outputs[0].get("scores", torch.empty((0,), dtype=torch.float32)).cpu().numpy()

    if len(scores) == 0:
        st.write("No detections found.")
    else:
        topIdx = scores.argmax()
        topScore = scores[topIdx].item()
        topBox = boxes[topIdx]
        topLabel = labels[topIdx].item()
        topName = list(SIGN_MEANING.keys())[topLabel-1]

        draw = ImageDraw.Draw(img)
        x1, y1, x2, y2 = topBox
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        draw.text((x1, y1-10), f"{topName}: {topScore:.2f}", fill="red")
        st.image(img, caption="Detection", use_container_width=True)
        st.subheader("Detected Signs")

        meaning = SIGN_MEANING.get(topName, topName)

        # OCR logic for extracting speed limit
        if "speed limit" in topName.lower():
            #Cropping the detected sign
            crop = img.crop((x1, y1, x2, y2))
            cropNp = np.array(crop)

            # extract speed value using easy OCR
            meaning = speedLimitEasyOCR(cropNp)

            # extract speed value using terresact OCR
            speedLimitTerresact(cropNp)

        st.write(f"**Prediction:** {topName}")
        st.info(meaning)
        st.write(f"**Confidence:** {topScore:.2f}")
        st.write(f"**Faster RCNN Time:** {fasterRCNNTime:.4f} sec")

        addToSpokenQueue(topScore, meaning, spokenQueue, "Faster RCNN")

# detecting the sign in the uploaded image using yolov8
def detectUsingYoloV8(img_np, spokenQueue):
    start = time.time()
    results = yoloModel(img_np)[0]
    end = time.time()
    #calculate the time taken by yolo
    timeTookByYolo = end - start

    # Display original image with boxes
    detected_img = results[0].plot()
    st.image(detected_img, caption="Detection", use_container_width=True)
    st.subheader("Detected Signs")

    if len(results.boxes) > 0:
        best = results.boxes[0]
        clsId = int(best.cls[0])
        label = yoloModel.names[clsId]
        conf = float(best.conf[0])
        
        # Coordinate handling
        x1, y1, x2, y2 = map(int, best.xyxy[0].tolist())
        crop = img_np[y1:y2, x1:x2]

        # Determine meaning
        meaning = SIGN_MEANING.get(label, label)

        # Cropping the detected sign
        crop = img_np[y1:y2, x1:x2]

        if "speed limit" in label.lower():

            # extract speed value using easy OCR
            meaning = speedLimitEasyOCR(crop)

            # extract speed value using terresact OCR
            speedLimitTerresact(crop)

        st.write(f"**Prediction:** {label}")
        st.info(meaning)
        st.write(f"**Confidence:** {conf:.2f}")
        st.write(f"**YoloV8 Time:** {timeTookByYolo:.4f} sec")

        addToSpokenQueue(conf, meaning, spokenQueue, "Yolo V8")

    else:
        st.write("No detections found.")

    return spokenQueue

# Streamlit UI
st.title("Road Sign Detection")
st.write("\n\n_________________________________________________________")
st.write("Sign Detection : YOLOv8 vs FasterRCNN")
st.write("Speed Limit Extraction : Easy OCR vs Tesseract OCR")
st.write("Voice Assistance : pyttsx3  (when confidence is >= 80%)")
st.write("_________________________________________________________\n\n")

option = st.radio("Choose input method:", ["Upload Image", "Use Webcam"])

uploaded_file = None

if option == "Upload Image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

elif option == "Use Webcam":
    uploaded_file = st.camera_input("Capture an image")

if uploaded_file:
    img = Image.open(uploaded_file).convert("RGB")
    img_np = np.array(img)
    
    st.image(img, caption="Uploaded Image", use_container_width=True)

    col1, col2 = st.columns(2)
    spokenQueue = []

    # YOLOv8 Prediction
    with col1:
        st.header("YOLOv8 Prediction")
        detectUsingYoloV8(img_np, spokenQueue)

    # Faster RCNN Prediction
    with col2:
        st.header("F - RCNN Prediction")
        detectUsingFasterRCNN(img, img_np, spokenQueue)

    # Speech
    if spokenQueue:
        clean_queue = [str(item) for item in spokenQueue]
        final_speech = ". ".join(clean_queue)
        st.toast(f"Speaking: {final_speech}")
        speak_now(final_speech)

# The below command is used to train and evaluate the yolo v8 model
# & "C:\Users\P260118\AppData\Roaming\Python\Python311\Scripts\yolo" detect train data=dataset/roadSigns/data.yaml model=yolov8s.pt epochs=30 imgsz=640 batch=16 device=0 workers=0
# & "C:\Users\P260118\AppData\Roaming\Python\Python311\Scripts\yolo" val model=runs/detect/train/weights/best.pt data=dataset/roadSigns/data.yaml 