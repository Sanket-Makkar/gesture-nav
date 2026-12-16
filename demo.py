import time
import json
import os
import sys
from queue import Empty, Queue
from threading import Event, Thread
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from model import INPUT_DIM, WINDOW_SIZE as FRAMES, CLASSES as NAMES
from model import load_model as load_cnn
from landmarker import HandLandmarker
from display import PreviewWindow


# Settings
ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "weights/gesture_cnn_120f_7class (2).pt"
OBSERVED_FRAMES = 30
PREDICT_EVERY = 0.025
EMA_WEIGHT = 0.44
MIN_TRACKED = 0.50

COOLDOWN = 0.025
RELEASE_TIME = 0.025
NEUTRAL_COUNT = 2

THRESHOLDS = {
    1: (0.60, 0.04),
    2: (0.50, 0.04),
    3: (0.45, 0.12),
    5: (0.45, 0.18),
    6: (0.53, 0.22),
}
ACTIONS = tuple(THRESHOLDS)

CAMERA_INDEX = 0
CAMERA_WIDTH = 480
CAMERA_HEIGHT = 360

def load_model():
    model = load_cnn(WEIGHTS)
    hidden = model.projection[0].out_features
    print(f"Loaded {WEIGHTS.name} | hidden={hidden}")
    return model


# Buffer helpers
def add_frame(buffer, features, detected, observed):
    # Repeat live observations to match the training input length.
    for _ in range(FRAMES // observed):
        buffer.append((features.copy(), detected))
def clear_to_no_hand(buffer):
    buffer.clear()
    zero = np.zeros(INPUT_DIM, dtype=np.float32)
    buffer.extend((zero.copy(), False) for _ in range(FRAMES))

# classification helpers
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


# Gesture rearming setup - rearm if gesture, then wait for no hand or neutral gesture before allowing another gesture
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

def main(view_commands=None):
    torch.set_num_threads(2)
    model = load_model()
    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        camera.release()
        raise RuntimeError("Cannot open webcam")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)

    try:
        tracker = HandLandmarker(download=False)
    except Exception:
        camera.release()
        raise

    buffer = deque(maxlen=FRAMES)
    nav = Navigation()
    observed = OBSERVED_FRAMES
    smooth = None
    last_prediction = float("-inf")
    minimum = int(np.ceil(FRAMES * MIN_TRACKED))

    view = PreviewWindow(view_commands)
    print("CAMERA READY", flush=True)

    try:
        while view.poll():
            ok, frame = camera.read()
            if not ok:
                time.sleep(0.01)
                continue

            now = time.monotonic()
            landmarks = tracker.detect(frame, now=now)
            features = (landmarks.reshape(INPUT_DIM) if landmarks is not None
                        else np.zeros(INPUT_DIM, dtype=np.float32))

            detected = landmarks is not None
            add_frame(buffer, features, detected, observed)
            tracked = sum(flag for _, flag in buffer)
            nav.observe(detected, now)

            ready = (
                len(buffer) == FRAMES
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

            if not view.show(frame, landmarks, smooth, nav, observed, tracked, now):
                break

    finally:
        camera.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()