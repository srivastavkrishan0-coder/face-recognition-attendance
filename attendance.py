"""
Face Recognition Attendance System (OpenCV only, no dlib / face_recognition / pandas)

Usage:
    python attendance.py register    -> naye bande ka face save karo
    python attendance.py run         -> webcam se pehchaan kar attendance lagao

Zaroori model files (isi folder mein honi chahiye):
    face_detection_yunet_2023mar.onnx
    face_recognition_sface_2021dec.onnx
"""
import csv
import json
import os
import sys
from collections import deque
from datetime import datetime

import cv2
import numpy as np

DET_MODEL = "face_detection_yunet_2023mar.onnx"
REC_MODEL = "face_recognition_sface_2021dec.onnx"
DB_FILE = "faces.json"
CSV_FILE = "attendance.csv"
COSINE_THRESHOLD = 0.363   # isse zyada score = same person (SFace ka recommended value)
SAMPLES_PER_PERSON = 5
BLINK_MAX_FRAMES = 10      # itne frames se zyada aankh band rahe to blink nahi maanenge
BLINK_DROP = 0.7           # aankh ka score normal ke 70% se neeche gaya = aankh band (bahut jaldi/der detect ho to ise badlo)
FORGET_AFTER_SEC = 3       # itni der chehra na dikhe to blink ki progress reset


# ---------- Models ----------
def load_models():
    for f in (DET_MODEL, REC_MODEL):
        if not os.path.exists(f):
            sys.exit(f"Model file nahi mili: {f}\nPehle usse download karke is folder mein rakho.")
    detector = cv2.FaceDetectorYN.create(DET_MODEL, "", (320, 320), 0.8, 0.3, 5000)
    recognizer = cv2.FaceRecognizerSF.create(REC_MODEL, "")
    return detector, recognizer


def detect_faces(detector, frame):
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    return [] if faces is None else faces


def get_embedding(recognizer, frame, face):
    aligned = recognizer.alignCrop(frame, face)
    return recognizer.feature(aligned)   # shape (1, 128)


# ---------- Face database (faces.json) ----------
def load_db():
    if not os.path.exists(DB_FILE):
        return {}
    with open(DB_FILE, "r") as f:
        raw = json.load(f)
    return {name: [np.array(e, dtype=np.float32) for e in embs] for name, embs in raw.items()}


def save_db(db):
    raw = {name: [e.reshape(-1).tolist() for e in embs] for name, embs in db.items()}
    with open(DB_FILE, "w") as f:
        json.dump(raw, f)


# ---------- Attendance (csv module) ----------
def already_marked_today():
    today = datetime.now().strftime("%Y-%m-%d")
    marked = set()
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, "r", newline="") as f:
            for row in csv.reader(f):
                if len(row) >= 2 and row[1] == today:
                    marked.add(row[0])
    return marked


def mark_attendance(name):
    now = datetime.now()
    new_file = not os.path.exists(CSV_FILE)
    with open(CSV_FILE, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["Name", "Date", "Time"])
        w.writerow([name, now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")])
    print(f"Attendance lag gayi: {name} at {now.strftime('%H:%M:%S')}")


# ---------- Register ----------
def register():
    name = input("Naam likho: ").strip()
    if not name:
        sys.exit("Naam khali nahi ho sakta.")

    detector, recognizer = load_models()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("Webcam nahi khul rahi.")

    samples = []
    print(f"'s' dabao sample lene ke liye ({SAMPLES_PER_PERSON} chahiye), 'q' dabao band karne ke liye.")
    while len(samples) < SAMPLES_PER_PERSON:
        ok, frame = cap.read()
        if not ok:
            break
        faces = detect_faces(detector, frame)
        for face in faces:
            x, y, w, h = face[:4].astype(int)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(frame, f"{name}: {len(samples)}/{SAMPLES_PER_PERSON}  (s=save, q=quit)",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("Register", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s"):
            if len(faces) != 1:
                print("Frame mein bilkul ek hi face hona chahiye.")
                continue
            samples.append(get_embedding(recognizer, frame, faces[0]))
            print(f"Sample {len(samples)} save hua.")

    cap.release()
    cv2.destroyAllWindows()

    if samples:
        db = load_db()
        db.setdefault(name, []).extend(samples)
        save_db(db)
        print(f"{name} register ho gaya ({len(samples)} samples).")


# ---------- Run ----------
def eye_openness(gray, face):
    """Dono aankhon ke aas-paas ke patch ka score. Khuli aankh = zyada contrast, band aankh = sapaat."""
    fh, fw = gray.shape[:2]
    hw = max(int(face[2] * 0.13), 6)
    hh = max(int(face[2] * 0.08), 4)
    vals = []
    for ex, ey in ((face[4], face[5]), (face[6], face[7])):
        ex, ey = int(ex), int(ey)
        x1, x2 = max(ex - hw, 0), min(ex + hw, fw)
        y1, y2 = max(ey - hh, 0), min(ey + hh, fh)
        patch = gray[y1:y2, x1:x2]
        if patch.size < 20:
            continue
        vals.append(float(patch.std()) / (float(patch.mean()) + 1e-6))
    return sum(vals) / len(vals) if vals else None


def update_blink(state, value):
    """Score achanak gir ke wapas upar aaye to True (blink hua)."""
    if value is None:
        return False
    hist = state["hist"]
    baseline = float(np.percentile(hist, 80)) if len(hist) >= 10 else None
    hist.append(value)
    state["baseline"] = baseline
    if baseline is None:
        return False
    if value < baseline * BLINK_DROP:
        state["closed"] += 1
        return False
    blinked = 1 <= state["closed"] <= BLINK_MAX_FRAMES
    state["closed"] = 0
    return blinked


def run():
    db = load_db()
    if not db:
        sys.exit("Koi registered face nahi hai. Pehle: python attendance.py register")

    detector, recognizer = load_models()
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        sys.exit("Webcam nahi khul rahi.")

    marked = already_marked_today()
    blink_state = {}   # naam -> {"seen_open", "closed", "last_seen"}
    print("Chal raha hai... pehchaan ke baad palak jhapkao. Band karne ke liye 'q' dabao.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = datetime.now().timestamp()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for face in detect_faces(detector, frame):
            emb = get_embedding(recognizer, frame, face)

            best_name, best_score = "Unknown", 0.0
            for name, embs in db.items():
                for known in embs:
                    score = recognizer.match(emb, known.reshape(1, -1), cv2.FaceRecognizerSF_FR_COSINE)
                    if score > best_score:
                        best_name, best_score = name, score

            if best_score < COSINE_THRESHOLD:
                best_name = "Unknown"

            x, y, w, h = face[:4].astype(int)
            label = f"{best_name} ({best_score:.2f})"
            color = (0, 0, 255)

            if best_name != "Unknown":
                if best_name in marked:
                    color = (0, 255, 0)
                    label += " - attendance lag chuki"
                else:
                    color = (0, 200, 255)
                    label += " - palak jhapkao"
                    st = blink_state.get(best_name)
                    if st is None or now - st["last_seen"] > FORGET_AFTER_SEC:
                        st = {"hist": deque(maxlen=30), "closed": 0, "baseline": None, "last_seen": now}
                        blink_state[best_name] = st
                    st["last_seen"] = now

                    value = eye_openness(gray, face)
                    if update_blink(st, value):
                        mark_attendance(best_name)
                        marked.add(best_name)
                        blink_state.pop(best_name, None)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, label, (x, max(y - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Attendance", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in ("register", "run"):
        sys.exit("Use: python attendance.py register   ya   python attendance.py run")
    register() if sys.argv[1] == "register" else run()