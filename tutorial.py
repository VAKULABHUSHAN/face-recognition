import cv2
import os
import numpy as np
import pickle

# ──────────────────────────────────────────────
# CONFIG
# ──────────────────────────────────────────────
DATASET_PATH      = "dataset"
MODEL_OUTPUT      = "face_embeddings.pkl"

DETECTOR_PROTO    = "deploy.prototxt"
DETECTOR_WEIGHTS  = "res10_300x300_ssd_iter_140000.caffemodel"
EMBEDDER_MODEL    = "openface_nn4.small2.v1.t7"

# LBF landmark model — needed for face alignment
# Download: https://github.com/kurnianggoro/GSOC2017/raw/master/data/lbfmodel.yaml
LANDMARK_MODEL    = "lbfmodel.yaml"

# Lower = detects more faces (including angled). Raise if false positives appear.
DETECT_CONFIDENCE = 0.45

# Cosine similarity threshold (tune between 0.65–0.85)
MATCH_THRESHOLD   = 0.72

# ──────────────────────────────────────────────
# DOWNLOAD INSTRUCTIONS
# ──────────────────────────────────────────────
# Run these in PowerShell inside your project folder:
#
# Invoke-WebRequest -Uri "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt" -OutFile "deploy.prototxt" -UseBasicParsing
# Invoke-WebRequest -Uri "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel" -OutFile "res10_300x300_ssd_iter_140000.caffemodel" -UseBasicParsing
# Invoke-WebRequest -Uri "https://github.com/pyannote/pyannote-data/raw/master/openface.nn4.small2.v1.t7" -OutFile "openface_nn4.small2.v1.t7" -UseBasicParsing
# Invoke-WebRequest -Uri "https://github.com/kurnianggoro/GSOC2017/raw/master/data/lbfmodel.yaml" -OutFile "lbfmodel.yaml" -UseBasicParsing


# ──────────────────────────────────────────────
# LOAD MODELS
# ──────────────────────────────────────────────
def load_models():
    required = [DETECTOR_PROTO, DETECTOR_WEIGHTS, EMBEDDER_MODEL, LANDMARK_MODEL]
    for path in required:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing model file: {path}\n"
                "See DOWNLOAD INSTRUCTIONS at the top of this script."
            )

    detector  = cv2.dnn.readNetFromCaffe(DETECTOR_PROTO, DETECTOR_WEIGHTS)
    embedder  = cv2.dnn.readNetFromTorch(EMBEDDER_MODEL)

    # Facial landmark detector (68 points)
    landmarker = cv2.face.createFacemarkLBF()
    landmarker.loadModel(LANDMARK_MODEL)

    return detector, embedder, landmarker


# ──────────────────────────────────────────────
# FACE DETECTION
# Returns list of (x, y, w, h, confidence)
# ──────────────────────────────────────────────
def detect_faces(frame, detector, min_confidence=DETECT_CONFIDENCE):
    h, w = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        scalefactor=1.0,
        size=(300, 300),
        mean=(104.0, 177.0, 123.0),
        swapRB=False,
        crop=False
    )
    detector.setInput(blob)
    detections = detector.forward()

    boxes = []
    for i in range(detections.shape[2]):
        conf = float(detections[0, 0, i, 2])
        if conf < min_confidence:
            continue
        box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
        x1, y1, x2, y2 = box.astype(int)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1, conf))

    return boxes


# ──────────────────────────────────────────────
# FACE ALIGNMENT using 68 facial landmarks
#
# Steps:
#   1. Detect 68 landmarks on the face region
#   2. Compute the angle between the two eye centres
#   3. Rotate the face image so both eyes are horizontal
#   4. Crop a fixed-size aligned patch
#
# This makes recognition robust to head tilts, turns,
# and partial side-profiles.
# ──────────────────────────────────────────────
def align_face(frame, box, landmarker, output_size=96):
    x, y, w, h = int(box[0]), int(box[1]), int(box[2]), int(box[3])

    # LBF expects (x, y, w, h) as integer rect
    rect = np.array([[x, y, w, h]], dtype=np.int32)

    ok, landmarks = landmarker.fit(frame, rect)

    if ok and len(landmarks) > 0:
        pts = landmarks[0][0]   # shape: (68, 2)

        # Eye landmark indices (LBF 68-point model)
        LEFT_EYE_IDX  = list(range(36, 42))   # left eye corners
        RIGHT_EYE_IDX = list(range(42, 48))   # right eye corners

        left_eye_centre  = pts[LEFT_EYE_IDX].mean(axis=0)
        right_eye_centre = pts[RIGHT_EYE_IDX].mean(axis=0)

        # Angle between the two eye centres
        dx = right_eye_centre[0] - left_eye_centre[0]
        dy = right_eye_centre[1] - left_eye_centre[1]
        angle = np.degrees(np.arctan2(dy, dx))

        # Centre of both eyes
        eye_centre = (
            int((left_eye_centre[0] + right_eye_centre[0]) / 2),
            int((left_eye_centre[1] + right_eye_centre[1]) / 2)
        )

        # Rotation matrix — rotate around eye centre
        M = cv2.getRotationMatrix2D(eye_centre, angle, scale=1.0)
        rotated = cv2.warpAffine(
            frame, M, (frame.shape[1], frame.shape[0]),
            flags=cv2.INTER_LINEAR
        )

        # Crop the face region from the rotated image with slight padding
        pad  = int(0.15 * max(w, h))
        rx   = max(0, x - pad)
        ry   = max(0, y - pad)
        rx2  = min(frame.shape[1], x + w + pad)
        ry2  = min(frame.shape[0], y + h + pad)
        face = rotated[ry:ry2, rx:rx2]

    else:
        # Landmark detection failed — fall back to raw crop
        face = frame[y:y+h, x:x+w]

    if face.size == 0:
        return None

    return cv2.resize(face, (output_size, output_size))


# ──────────────────────────────────────────────
# FACE EMBEDDING → 128-D unit vector
# ──────────────────────────────────────────────
def get_embedding(face_bgr, embedder):
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    blob = cv2.dnn.blobFromImage(
        face_rgb,
        scalefactor=1.0 / 255.0,
        size=(96, 96),
        mean=(0, 0, 0),
        swapRB=False,
        crop=False
    )
    embedder.setInput(blob)
    vec = embedder.forward().flatten()
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# ──────────────────────────────────────────────
# COSINE SIMILARITY (both vectors L2-normalised)
# ──────────────────────────────────────────────
def cosine_sim(a, b):
    return float(np.dot(a, b))


# ══════════════════════════════════════════════
# PHASE 1 — TRAINING
# ══════════════════════════════════════════════
def train(detector, embedder, landmarker):
    if not os.path.isdir(DATASET_PATH):
        print(f"❌ Dataset folder '{DATASET_PATH}' not found.")
        return

    person_embeddings = {}   # name → [128-D vectors]

    for person_name in sorted(os.listdir(DATASET_PATH)):
        person_path = os.path.join(DATASET_PATH, person_name)
        if not os.path.isdir(person_path):
            continue

        print(f"  Processing: {person_name}")
        vecs = []

        for img_name in os.listdir(person_path):
            img_path = os.path.join(person_path, img_name)
            frame = cv2.imread(img_path)
            if frame is None:
                continue

            boxes = detect_faces(frame, detector)
            if len(boxes) != 1:
                continue   # skip multi-face or no-face images

            face = align_face(frame, boxes[0], landmarker)
            if face is None:
                continue

            vecs.append(get_embedding(face, embedder))

        if vecs:
            person_embeddings[person_name] = vecs
            print(f"    ✅ {len(vecs)} face(s) enrolled")
        else:
            print(f"    ⚠️  No valid faces — skipping {person_name}")

    if not person_embeddings:
        print("❌ No embeddings generated. Check dataset structure.")
        return

    # Mean embedding per person (normalised)
    mean_embeddings = {}
    for name, vecs in person_embeddings.items():
        mean_vec = np.mean(vecs, axis=0)
        norm = np.linalg.norm(mean_vec)
        mean_embeddings[name] = mean_vec / norm if norm > 0 else mean_vec

    with open(MODEL_OUTPUT, "wb") as f:
        pickle.dump(mean_embeddings, f)

    print(f"\n✅ Training complete — {len(mean_embeddings)} identities saved.")


# ══════════════════════════════════════════════
# PHASE 2 — REAL-TIME RECOGNITION
# ══════════════════════════════════════════════
def recognize(detector, embedder, landmarker):
    if not os.path.exists(MODEL_OUTPUT):
        print(f"❌ '{MODEL_OUTPUT}' not found. Run training first.")
        return

    with open(MODEL_OUTPUT, "rb") as f:
        mean_embeddings = pickle.load(f)

    names = list(mean_embeddings.keys())
    print(f"✅ Loaded {len(names)} identities: {names}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Cannot open camera.")
        return

    print("Press ESC to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes = detect_faces(frame, detector)

        for box in boxes:
            x, y, w, h, det_conf = box

            face = align_face(frame, box, landmarker)
            if face is None:
                continue

            query_vec = get_embedding(face, embedder)

            # Best match
            best_name  = "Unknown"
            best_score = -1.0
            for name, ref_vec in mean_embeddings.items():
                score = cosine_sim(query_vec, ref_vec)
                if score > best_score:
                    best_score = score
                    best_name  = name

            # Classify
            if best_score >= MATCH_THRESHOLD:
                label = best_name
                color = (0, 210, 0)           # Green
            elif best_score >= MATCH_THRESHOLD - 0.08:
                label = f"Maybe {best_name}"
                color = (0, 190, 255)         # Yellow
            else:
                label = "Unknown"
                color = (0, 0, 210)           # Red

            # Bounding box
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)

            # Label background + text
            text = f"{label}  {best_score:.2f}"
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 1)
            cv2.rectangle(frame, (x, y - th - 12), (x + tw + 8, y), color, -1)
            cv2.putText(frame, text, (x + 4, y - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imshow("Face Recognition  [ESC = quit]", frame)
        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


# ══════════════════════════════════════════════
# ENTRY POINT
# ══════════════════════════════════════════════
if __name__ == "__main__":
    print("Loading models…")
    detector, embedder, landmarker = load_models()

    print("\n[1] Training…")
    train(detector, embedder, landmarker)

    print("\n[2] Starting recognition…")
    recognize(detector, embedder, landmarker)