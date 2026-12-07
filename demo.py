
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


# ============================================================
# SETTINGS
# ============================================================

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights/gesture_cnn_120f_7class (2).pt"
HAND_MODEL = ROOT / "weights/hand_landmarker.task"

NAMES = [
    "No Gesture", "Swipe Left", "Swipe Right",
    "Open Twice", "Grab", "Swipe Up", "Swipe Down"
]

FRAMES = 120
FRAME_OPTIONS = (30, 40, 20, 120)
PREDICT_EVERY = 0.15
EMA_WEIGHT = 0.80
MIN_TRACKED = 0.10

COOLDOWN = 1.0
RELEASE_TIME = 0.25
NEUTRAL_COUNT = 2

# Confidence, margin. Grab (4) is intentionally absent.
THRESHOLDS = {
    1: (0.60, 0.04),
    2: (0.60, 0.04),
    3: (0.45, 0.12),
    5: (0.45, 0.18),
    6: (0.53, 0.22),
}

ACTIONS = tuple(THRESHOLDS)


# ============================================================
# CNN - SAME CHECKPOINT KEYS AND ARCHITECTURE
# ============================================================

class CausalConv1d(nn.Conv1d):
    def forward(self, x):
        p = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(x, (p, 0)))


class GestureCNN(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(63, hidden), nn.ReLU())

        layers = [CausalConv1d(hidden, hidden, 5), nn.ReLU()]
        for d in (2, 4, 8, 16, 32):
            layers += [CausalConv1d(hidden, hidden, 3, dilation=d), nn.ReLU()]

        self.temporal = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden, 7)

    def forward(self, x):
        x = self.projection(x).transpose(1, 2)
        return self.classifier(self.temporal(x)[:, :, -1])


def load_model():
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)

    state = checkpoint
    for key in ("model_state_dict", "state_dict", "model", "weights"):
        if isinstance(checkpoint, dict) and isinstance(checkpoint.get(key), dict):
            state = checkpoint[key]
            break

    state = {k.removeprefix("module."): v for k, v in state.items()}
    hidden = state["projection.0.weight"].shape[0]

    model = GestureCNN(hidden)
    model.load_state_dict(state, strict=True)
    model.eval()

    print(f"Loaded {WEIGHTS.name} | hidden={hidden}")
    return model


# ============================================================
# BUFFER AND CLASSIFICATION
# ============================================================

def add_frame(buffer, features, detected, observed):
    for _ in range(FRAMES // observed):
        buffer.append((features.copy(), detected))


def clear_to_no_hand(buffer):
    buffer.clear()
    zero = np.zeros(63, dtype=np.float32)
    buffer.extend((zero.copy(), False) for _ in range(FRAMES))


def infer(model, buffer):
    x = np.stack([features for features, _ in buffer])
    with torch.inference_mode():
        logits = model(torch.from_numpy(x).unsqueeze(0))
        return logits.softmax(dim=-1)[0].numpy()


def classify(p):
    winner = int(np.argmax(p))

    if winner == 0:
        return None, "NO GESTURE"
    if winner == 4:
        return None, "GRAB IGNORED"

    confidence = float(p[winner])
    runner = max(float(p[i]) for i in ACTIONS if i != winner)
    margin = confidence - runner
    min_conf, min_margin = THRESHOLDS[winner]

    if confidence < min_conf:
        return None, "LOW CONFIDENCE"
    if margin < min_margin:
        return None, "LOW MARGIN"

    return winner, f"{confidence:.0%} / margin {margin:.0%}"


# ============================================================
# THREE-STATE NAVIGATION MACHINE
# ============================================================

class Navigation:
    def __init__(self):
        self.mode = "DEFAULT"
        self.status = "READY"
        self.last_event = 0
        self.event_at = float("-inf")
        self.events = 0
        self.no_hand_since = None
        self.released = False
        self.neutral = 0

    def set_mode(self, mode):
        if mode != self.mode:
            print(f"STATE: {self.mode} -> {mode}")
        self.mode = mode
        self.no_hand_since = None
        self.released = False
        self.neutral = 0
        self.status = mode

    def try_rearm(self, now):
        if (
            self.mode == "REARMING"
            and now - self.event_at >= COOLDOWN
            and (self.released or self.neutral >= NEUTRAL_COUNT)
        ):
            self.set_mode("DEFAULT")

    def observe(self, detected, now):
        if self.mode != "REARMING":
            return

        if detected:
            self.no_hand_since = None
        else:
            if self.no_hand_since is None:
                self.no_hand_since = now
            if now - self.no_hand_since >= RELEASE_TIME:
                self.released = True

        self.try_rearm(now)

    def predict(self, probabilities, now):
        if self.mode == "PAUSED":
            return None

        if self.mode == "REARMING":
            self.neutral = (
                self.neutral + 1 if np.argmax(probabilities) == 0 else 0
            )
            self.try_rearm(now)
            return None

        gesture, detail = classify(probabilities)
        self.status = detail

        if gesture is None:
            return None

        self.last_event = gesture
        self.event_at = now
        self.events += 1

        print(f"EVENT #{self.events}: {NAMES[gesture]} | {detail}")
        self.set_mode("REARMING")
        return gesture


# ============================================================
# DISPLAY
# ============================================================

LINKS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]


def display(frame, landmarks, scores, nav, observed, tracked, now):
    h, w = frame.shape[:2]

    if landmarks is not None:
        pts = [(int(x * w), int(y * h)) for x, y, z in landmarks]
        for a, b in LINKS:
            cv2.line(frame, pts[a], pts[b], (100, 225, 100), 2)
        for pt in pts:
            cv2.circle(frame, pt, 3, (100, 225, 100), -1)

    panel = np.full((h, 410, 3), 28, dtype=np.uint8)

    def label(s, x, y, color=(235, 235, 235), size=0.43):
        cv2.putText(panel, str(s), (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    colors = {
        "DEFAULT": (100, 225, 100),
        "REARMING": (80, 175, 255),
        "PAUSED": (160, 160, 160),
    }
    color = colors[nav.mode]

    label(f"MODE: {nav.mode}", 12, 30, color, 0.65)
    label(f"INPUT: {observed} x {FRAMES // observed}", 12, 57)
    label(f"TRACKED: {tracked}/{FRAMES}", 12, 81)
    label(f"STATUS: {nav.status[:30]}", 12, 107, color, 0.38)

    current = (
        NAMES[nav.last_event]
        if now - nav.event_at < 0.9 else "No Gesture"
    )
    label(f"ACTION: {current}", 12, 139, color, 0.49)
    label(f"EVENTS: {nav.events}", 12, 164)

    for i, name in enumerate(NAMES):
        y = 192 + 19 * i
        score = float(scores[i]) if scores is not None else 0.0
        label(name + (" (off)" if i == 4 else ""), 12, y,
              (140, 140, 140) if i == 4 else (235, 235, 235), 0.34)
        cv2.rectangle(panel, (150, y - 9), (320, y + 2), (60, 60, 60), -1)
        cv2.rectangle(panel, (150, y - 9),
                      (150 + int(170 * score), y + 2),
                      (110, 110, 110) if i == 4 else color, -1)
        label(f"{score:.0%}", 332, y, size=0.35)

    label("D: default   SPACE: pause/resume", 12, h - 31, size=0.36)
    label("W: frame mode   Q: quit", 12, h - 12, size=0.36)
    return cv2.hconcat((frame, panel))


# ============================================================
# MAIN
# ============================================================

def main():
    torch.set_num_threads(2)
    model = load_model()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Cannot open webcam")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 480)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
    )
    tracker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    buffer = deque(maxlen=FRAMES)
    nav = Navigation()
    observed = FRAME_OPTIONS[0]
    smooth = None
    last_prediction = float("-inf")
    mp_timestamp = -1
    minimum = int(np.ceil(FRAMES * MIN_TRACKED))

    print("D=DEFAULT | SPACE=PAUSE | W=FRAMES | Q=QUIT")

    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                time.sleep(0.01)
                continue

            now = time.monotonic()
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )

            mp_timestamp = max(mp_timestamp + 1, int(now * 1000))
            result = tracker.detect_for_video(image, mp_timestamp)

            landmarks = None
            features = np.zeros(63, dtype=np.float32)

            if result.hand_landmarks:
                landmarks = np.array([
                    (p.x, p.y, p.z) for p in result.hand_landmarks[0]
                ], dtype=np.float32)
                features = landmarks.reshape(63)

            detected = landmarks is not None
            add_frame(buffer, features, detected, observed)
            tracked = sum(flag for _, flag in buffer)
            nav.observe(detected, now)

            ready = (
                nav.mode != "PAUSED"
                and len(buffer) == FRAMES
                and detected
                and tracked >= minimum
                and now - last_prediction >= PREDICT_EVERY
            )

            if ready:
                last_prediction = now
                raw = infer(model, buffer)
                smooth = raw if smooth is None else (
                    EMA_WEIGHT * raw + (1 - EMA_WEIGHT) * smooth
                )

                event = nav.predict(smooth, now)

                if event is not None:
                    clear_to_no_hand(buffer)
                    smooth = None
                    tracked = 0

            screen = display(
                frame, landmarks, smooth, nav, observed, tracked, now
            )
            cv2.imshow("Gesture Navigation", screen)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key in (ord("d"), ord(" ")):
                mode = (
                    "DEFAULT" if key == ord("d")
                    else "DEFAULT" if nav.mode == "PAUSED"
                    else "PAUSED"
                )
                nav.set_mode(mode)
                clear_to_no_hand(buffer)
                smooth = None
                last_prediction = now

            if key == ord("w"):
                i = FRAME_OPTIONS.index(observed)
                observed = FRAME_OPTIONS[(i + 1) % len(FRAME_OPTIONS)]
                buffer.clear()
                smooth = None
                last_prediction = float("-inf")
                print(f"FRAME MODE: {observed} x {FRAMES // observed}")

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
