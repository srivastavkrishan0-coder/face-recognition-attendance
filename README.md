# Face Recognition Attendance System (OpenCV + Blink Detection)

A simple attendance system that recognises faces through the webcam and saves attendance to a CSV file.
It uses **only OpenCV, NumPy and Python's built-in `csv`/`json`** (no dlib, no face_recognition, no pandas),
so it also runs on Windows laptops where compiled packages like dlib are blocked.

## Features
- Face detection with **YuNet** and face recognition with **SFace** (both from OpenCV)
- Register as many people as you want (5 samples per person)
- **Blink check:** attendance is marked only after the person blinks, so a still photo does not work
- One attendance entry per person per day, saved in `attendance.csv` (Name, Date, Time)

## Setup
1. Install Python 3.9+ and create a virtual environment:
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. Install the requirements:
   ```
   python -m pip install -r requirements.txt
   ```
3. Download the two model files and put them in the same folder as `attendance.py`:
   - `face_detection_yunet_2023mar.onnx`
     https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx
   - `face_recognition_sface_2021dec.onnx`
     https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx

## Usage
Register a new person (press `s` 5 times in the camera window, `q` to quit):
```
python attendance.py register
```
Start marking attendance (look at the camera, then blink; press `q` to quit):
```
python attendance.py run
```

## How it works
1. YuNet finds the face and its landmarks in each webcam frame.
2. SFace turns the face into a 128-number embedding, which is compared (cosine similarity) with the saved ones in `faces.json`.
3. When a registered person is recognised, the system waits for a blink: the contrast around the eyes drops when the eyes close and rises again when they open.
4. After the blink, the name, date and time are written to `attendance.csv`.

## Settings (top of `attendance.py`)
| Setting | Meaning |
|---|---|
| `COSINE_THRESHOLD` | Higher = stricter matching (default 0.363) |
| `BLINK_DROP` | Lower = a bigger eye change is needed to count as a blink (default 0.7) |
| `SAMPLES_PER_PERSON` | Face samples taken while registering (default 5) |

## Limitations
- The blink check stops simple photo attacks, but a **video of a person blinking** can still fool it.
- Glasses reflections and poor lighting can make blink detection less reliable.
- Not meant to be a high-security system.

## Privacy
`faces.json` stores face data of the registered people. Do not upload it to a public repository.
