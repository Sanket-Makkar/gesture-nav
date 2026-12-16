import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from model import CLASSES, INPUT_DIM, WINDOW_SIZE, load_model

MODEL_PATH = Path(__file__).resolve().parent / "weights" / "gesture_cnn.pt"
PREDICT_EVERY = 0.025
EMA_WEIGHT = 0.44
MIN_TRACKED = 0.50
COOLDOWN = 0.025
RELEASE_TIME = 0.025
NEUTRAL_COUNT = 2

# Existing demo thresholds; these have not been recalibrated.
THRESHOLDS = {
    1: (0.60, 0.04), 2: (0.50, 0.04), 3: (0.45, 0.12),
    5: (0.45, 0.18), 6: (0.53, 0.22),
}


def classify(probabilities):
    winner = int(np.argmax(probabilities))
    if winner == 0:
        return None, "NO GESTURE"
    if winner == 4:
        return None, "GRAB IGNORED"
    confidence = float(probabilities[winner])
    margin = confidence - float(np.max(np.delete(probabilities, winner)))
    min_confidence, min_margin = THRESHOLDS[winner]
    if confidence < min_confidence:
        return None, "LOW CONFIDENCE"
    if margin < min_margin:
        return None, "LOW MARGIN"
    return winner, f"{confidence:.0%} / margin {margin:.0%}"


class Navigation:
    def __init__(self):
        self.mode = "DEFAULT"
        self.status = "READY"
        self.last_event = 0
        self.event_at = float("-inf")
        self.events = 0
        self.no_hand_since = None
        self.neutral = 0

    def _rearm(self, now, released=False):
        if now - self.event_at >= COOLDOWN and (released or self.neutral >= NEUTRAL_COUNT):
            self.mode = "DEFAULT"
            self.status = "READY"
            self.neutral = 0
            self.no_hand_since = None
            print("STATE: REARMING -> DEFAULT", flush=True)

    def observe(self, detected, now):
        if self.mode != "REARMING":
            return
        if detected:
            self.no_hand_since = None
            return
        self.neutral = 0
        if self.no_hand_since is None:
            self.no_hand_since = now
        self._rearm(now, now - self.no_hand_since >= RELEASE_TIME)

    def predict(self, probabilities, now):
        if self.mode == "REARMING":
            self.neutral = self.neutral + 1 if np.argmax(probabilities) == 0 else 0
            self._rearm(now)
            return None
        gesture, self.status = classify(probabilities)
        if gesture is None:
            return None
        self.last_event = gesture
        self.event_at = now
        self.events += 1
        self.mode = "REARMING"
        self.no_hand_since = None
        self.neutral = 0
        print(f"EVENT #{self.events}: {CLASSES[gesture]} | {self.status}", flush=True)
        return gesture


class FrameBuffer:
    def __init__(self, observations=WINDOW_SIZE):
        if observations not in (30, WINDOW_SIZE):
            raise ValueError("observations must be 30 or 120")
        self.observations = observations
        self.frames = deque(maxlen=observations)

    def append(self, landmarks):
        detected = landmarks is not None
        features = (np.asarray(landmarks, dtype=np.float32).reshape(INPUT_DIM).copy()
                    if detected else np.zeros(INPUT_DIM, dtype=np.float32))
        self.frames.append((features, detected))

    @property
    def tracked(self):
        return sum(detected for _, detected in self.frames)

    @property
    def ready(self):
        return (len(self.frames) == self.observations
                and self.tracked >= self.observations * MIN_TRACKED)

    def model_input(self):
        if not self.ready:
            raise ValueError("window is not ready")
        samples = np.stack([features for features, _ in self.frames])
        if self.observations == WINDOW_SIZE:
            return samples
        # Legacy comparison mode: repeat 30 observations into 120 timesteps.
        return np.repeat(samples, WINDOW_SIZE // self.observations, axis=0)

    def clear(self):
        self.frames.clear()


class GestureRuntime:
    def __init__(self, device=None, weights=MODEL_PATH, observations=WINDOW_SIZE,
                 download=True):
        from landmarker import HandLandmarker

        self.device = torch.device(device or "cpu")
        self.model = load_model(weights, self.device)
        self.buffer = FrameBuffer(observations)
        self.nav = Navigation()
        self.landmarker = HandLandmarker(download=download)
        self.landmarks = None
        self.scores = None
        self.prediction = None
        self.last_prediction = float("-inf")
        self.latency = {"Total": 0.0, "Spatial": 0.0, "Temporal": 0.0}

    @property
    def landmark_window(self):
        return [features for features, _ in self.buffer.frames]

    def process_frame(self, frame, now=None):
        start = time.perf_counter()
        now = time.monotonic() if now is None else now
        self.landmarks = self.landmarker.detect(frame, now=now)
        spatial_end = time.perf_counter()
        detected = self.landmarks is not None
        self.buffer.append(self.landmarks)
        self.nav.observe(detected, now)
        self.prediction = None

        if not detected:
            self.scores = None
            self.prediction = {"label": CLASSES[0], "confidence": 1.0,
                               "probabilities": [1.0] + [0.0] * (len(CLASSES) - 1)}
        elif self.buffer.ready and now - self.last_prediction >= PREDICT_EVERY:
            self.last_prediction = now
            x = torch.from_numpy(self.buffer.model_input()).unsqueeze(0).to(self.device)
            with torch.inference_mode():
                scores = self.model(x).softmax(dim=-1)[0].cpu().numpy()
            self.scores = (scores if self.scores is None else
                           EMA_WEIGHT * scores + (1 - EMA_WEIGHT) * self.scores)
            index = int(self.scores.argmax())
            self.prediction = {"label": CLASSES[index],
                               "confidence": float(self.scores[index]),
                               "probabilities": self.scores.tolist()}
            if self.nav.predict(self.scores, now) is not None:
                # Do not reuse observations that already triggered an action.
                self.buffer.clear()
                self.scores = None

        end = time.perf_counter()
        self.latency = {"Total": (end - start) * 1000,
                        "Spatial": (spatial_end - start) * 1000,
                        "Temporal": (end - spatial_end) * 1000}
        return self.prediction

    def close(self):
        self.landmarker.close()
