import tkinter as tk
from tkinter import filedialog
from PIL import Image, ImageTk
import cv2
import numpy as np
import joblib
import torch
from facenet_pytorch import MTCNN as FaceNetMTCNN, InceptionResnetV1
from sklearn.preprocessing import normalize

# ================================
# 1. Load SVM và FaceNet
# ================================
svm_loaded = joblib.load("svm_model.pkl")

# Load model FaceNet (InceptionResnetV1)
facenet = InceptionResnetV1(pretrained='vggface2').eval()

# FaceNet MTCNN để detect
mtcnn = FaceNetMTCNN(image_size=160, margin=20)

# Mapping ID -> tên
id_to_name = {
    "1": "Minh Anh",
    "2": "Linh",
    "3": "Vu",
    "4": "Son"
}

# Ngưỡng Unknown
UNKNOWN_THRESHOLD = 0.6


# ================================
# 2. Extract features với FaceNet
# ================================
def extract_features(faces):
    features = []
    facenet.eval()

    with torch.no_grad():
        for face in faces:
            face_tensor = torch.FloatTensor(face).permute(2, 0, 1)  # HWC -> CHW
            face_tensor = (face_tensor - 0.5) / 0.5  # scale về [-1, 1]
            face_tensor = face_tensor.unsqueeze(0)

            embedding = facenet(face_tensor)
            features.append(embedding.cpu().numpy().flatten())

    return np.array(features)


# ================================
# 3. Detect faces
# ================================
def detect_and_crop_faces(img):
    face_list = []
    bboxes = []

    # Detect bbox bằng MTCNN
    boxes, probs = mtcnn.detect(img)

    if boxes is not None:
        for box in boxes:
            x1, y1, x2, y2 = [int(b) for b in box]
            face = img[y1:y2, x1:x2]
            if face.size == 0:
                continue
            face_resized = cv2.resize(face, (160, 160))
            face_normalized = face_resized.astype(np.float32) / 255.0
            face_list.append(face_normalized)
            bboxes.append((x1, y1, x2, y2))

    # fallback nếu không detect được
    if len(face_list) == 0:
        face_resized = cv2.resize(img, (160, 160))
        face_normalized = face_resized.astype(np.float32) / 255.0
        face_list.append(face_normalized)
        h, w = img.shape[:2]
        bboxes.append((0, 0, w, h))

    return face_list, bboxes


# ================================
# 4. Recognize với Unknown class
# ================================
def recognize_and_show(frame_bgr):
    img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    faces, bboxes = detect_and_crop_faces(img_rgb)

    for face, bbox in zip(faces, bboxes):
        feat = extract_features([face])
        feat_norm = normalize(feat, norm='l2')
        pred_label = svm_loaded.predict(feat_norm)[0]
        pred_prob = svm_loaded.predict_proba(feat_norm).max()

        # Check Unknown
        if pred_prob < UNKNOWN_THRESHOLD:
            name = "Unknown"
            color = (255, 0, 0)  # Red
        else:
            name = id_to_name.get(str(pred_label), f"ID {pred_label}")
            color = (0, 255, 0)  # Green

        x1, y1, x2, y2 = bbox
        cv2.rectangle(img_rgb, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img_rgb, f"{name} ({pred_prob*100:.2f}%)",
                    (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    return img_rgb


# ================================
# 5. GUI
# ================================
root = tk.Tk()
root.title("FaceNet Face Recognition")
root.geometry("900x700")

panel = tk.Label(root, bg="gray")
panel.pack(pady=20)
cap = None


def open_file():
    global panel, cap
    if cap is not None:
        cap.release()
        cap = None

    file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.jpg;*.png")])
    if not file_path:
        return

    img_bgr = cv2.imread(file_path)
    img_rgb = recognize_and_show(img_bgr)
    img_rgb = cv2.resize(img_rgb, (640, 480))
    img_tk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
    panel.config(image=img_tk)
    panel.image = img_tk


def open_camera():
    global cap
    if cap is None:
        cap = cv2.VideoCapture(0)
    show_frame()


def show_frame():
    global cap, panel
    if cap is not None and cap.isOpened():
        ret, frame = cap.read()
        if ret:
            img_rgb = recognize_and_show(frame)
            img_rgb = cv2.resize(img_rgb, (640, 480))
            img_tk = ImageTk.PhotoImage(Image.fromarray(img_rgb))
            panel.config(image=img_tk)
            panel.image = img_tk
        panel.after(10, show_frame)


btn_frame = tk.Frame(root)
btn_frame.pack()

btn_file = tk.Button(btn_frame, text="Chọn file", command=open_file, width=15, height=2, bg="#FF9800", fg="white")
btn_file.pack(side="left", padx=10)

btn_cam = tk.Button(btn_frame, text="Mở camera", command=open_camera, width=15, height=2, bg="#4CAF50", fg="white")
btn_cam.pack(side="left", padx=10)

root.mainloop()
