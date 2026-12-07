
"""Real-time gesture recognition runtime."""

import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch

from model import get_model, WINDOW_SIZE, CLASSES


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "weights/gesture_cnn_10f.pt"
LANDMARKER_PATH = ROOT / "weights/hand_landmarker.task"

SAMPLE_INTERVAL = 0.20
HISTORY_SECONDS = (WINDOW_SIZE - 1) * SAMPLE_INTERVAL
MAX_SAMPLE_AGE = 0.2
SMOOTHING = 0.35


class GestureRuntime:
    def __init__(self, device=None):
        # For this small CNN, CPU is a sensible default.
        self.device = torch.device(device or "cpu")

        self.model = get_model().to(self.device).eval()
        self.trained = MODEL_PATH.is_file()

        if self.trained:
            state = torch.load(
                MODEL_PATH,
                map_location="cpu",
                weights_only=True,
            )
            self.model.load_state_dict(state)
            print("Loaded model:", MODEL_PATH.name)
        else:
            print("No trained model found:", MODEL_PATH)

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(LANDMARKER_PATH)
            ),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
        )

        self.landmarker = (
            mp.tasks.vision.HandLandmarker.create_from_options(options)
        )

        self.landmarks = None
        self.prediction = None

        # Full timestamped history, covering approximately 3.6 seconds.
        self._history = deque()

        # Ten temporally spaced samples for the CNN and demo display.
        self.landmark_window = deque(maxlen=WINDOW_SIZE)

        self._smoothed = None
        self._last_timestamp_ms = -1

        self.latency = {
            "Total": 0.0,
            "Spatial": 0.0,
            "Temporal": 0.0,
        }

        print(
            f"Temporal sampling: {WINDOW_SIZE} frames, "
            f"{SAMPLE_INTERVAL:.1f}s apart, "
            f"{HISTORY_SECONDS:.1f}s history"
        )

    def _sample_window(self, now):
        """Select frames approximately 0.4 seconds apart."""

        if not self._history:
            return None

        timestamps = np.array(
            [row[0] for row in self._history],
            dtype=np.float64,
        )

        available = now - timestamps[0]

        count = min(
            WINDOW_SIZE,
            1 + int((available + 1e-6) / SAMPLE_INTERVAL),
        )

        targets = now - (
            np.arange(count - 1, -1, -1) * SAMPLE_INTERVAL
        )

        # Use the most recent recorded frame at or before each target.
        indices = np.searchsorted(
            timestamps, targets, side="right"
        ) - 1

        self.landmark_window.clear()

        if np.any(indices < 0):
            return None

        # Avoid selecting stale frames if processing falls behind.
        ages = targets - timestamps[indices]

        if np.any(ages > MAX_SAMPLE_AGE):
            return None

        samples = np.stack(
            [self._history[int(i)][1] for i in indices]
        ).astype(np.float32)

        self.landmark_window.extend(samples)

        if count < WINDOW_SIZE:
            return None

        return samples

    def process_frame(self, frame):
        start = time.perf_counter()
        now = time.monotonic()

        # MediaPipe VIDEO mode requires strictly increasing timestamps.
        timestamp_ms = max(
            int(now * 1000),
            self._last_timestamp_ms + 1,
        )
        self._last_timestamp_ms = timestamp_ms

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb),
        )

        result = self.landmarker.detect_for_video(
            image, timestamp_ms
        )

        if result.hand_landmarks:
            self.landmarks = np.array(
                [
                    (point.x, point.y, point.z)
                    for point in result.hand_landmarks[0]
                ],
                dtype=np.float32,
            )

            features = self.landmarks.reshape(-1)
        else:
            self.landmarks = None
            features = np.zeros(63, dtype=np.float32)
            self._smoothed = None

        spatial_end = time.perf_counter()

        # Store each processed frame with its actual timestamp.
        self._history.append((now, features))

        # Keep the frame immediately preceding the oldest target.
        cutoff = now - HISTORY_SECONDS

        while (
            len(self._history) > 2
            and self._history[1][0] <= cutoff
        ):
            self._history.popleft()

        samples = self._sample_window(now)

        self.prediction = None

        if self.trained and self.landmarks is None:
            # No visible hand: avoid reporting stale gestures.
            probabilities = [1.0] + [0.0] * (len(CLASSES) - 1)

            self.prediction = {
                "label": CLASSES[0],
                "confidence": 1.0,
                "probabilities": probabilities,
            }

        elif self.trained and samples is not None:
            x = torch.from_numpy(
                samples.copy()
            ).unsqueeze(0).to(self.device)

            with torch.inference_mode():
                logits = self.model(x)
                probabilities = torch.softmax(
                    logits, dim=-1
                )[0].cpu().numpy()

            # Smooth consecutive probability distributions.
            if self._smoothed is None:
                self._smoothed = probabilities
            else:
                self._smoothed = (
                    SMOOTHING * self._smoothed
                    + (1 - SMOOTHING) * probabilities
                )

            index = int(np.argmax(self._smoothed))

            self.prediction = {
                "label": CLASSES[index],
                "confidence": float(self._smoothed[index]),
                "probabilities": self._smoothed.tolist(),
            }

        if self.device.type == "mps":
            torch.mps.synchronize()

        end = time.perf_counter()

        self.latency = {
            "Total": (end - start) * 1000,
            "Spatial": (spatial_end - start) * 1000,
            "Temporal": (end - spatial_end) * 1000,
        }

        return self.prediction

    def close(self):
        self.landmarker.close()
