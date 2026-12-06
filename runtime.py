"""Real-time gesture recognition pipeline."""

import time
from collections import deque
from pathlib import Path

import numpy as np
import torch

from model import load_model, INPUT_DIM, WINDOW_SIZE, CLASSES
from landmarker import HandLandmarker


MODEL_PATH = Path(__file__).resolve().parent / "weights/gesture_cnn_15f.pt"


class GestureRuntime:
    def __init__(self, device=None):
        self.device = torch.device(
            device or ("mps" if torch.backends.mps.is_available() else "cpu")
        )

        # load trained weights if available
        self.trained = MODEL_PATH.exists()
        self.model = load_model(
            MODEL_PATH if self.trained else None, self.device
        )

        self.landmarker = HandLandmarker()
        self.landmark_window = deque(maxlen=WINDOW_SIZE)

        self.landmarks = None
        self.prediction = None
        self.latency = {}

    @torch.inference_mode()
    def process_frame(self, frame):
        start = time.perf_counter()

        # extract landmarks from incoming frame
        self.landmarks = self.landmarker.detect(frame)

        coordinates = (
            self.landmarks.flatten()
            if self.landmarks is not None
            else np.zeros(INPUT_DIM, dtype=np.float32)
        )

        self.landmark_window.append(coordinates)

        spatial_end = time.perf_counter()
        self.latency = {"Spatial": (spatial_end - start) * 1000}

        # wait until the ring buffer is full
        if len(self.landmark_window) < WINDOW_SIZE:
            return None

        # construct input (batch, time, features)
        sequence = torch.from_numpy(np.stack(self.landmark_window))
        sequence = sequence.unsqueeze(0).to(self.device)

        # predict using the latest 15 frames
        probabilities = self.model(sequence).softmax(dim=-1)[0].cpu()
        index = probabilities.argmax().item()

        self.prediction = {
            "label": CLASSES[index],
            "confidence": probabilities[index].item(),
            "probabilities": probabilities.tolist(),
            "hand_detected": self.landmarks is not None,
            "trained": self.trained
        }

        end = time.perf_counter()
        self.latency.update({
            "Temporal": (end - spatial_end) * 1000,
            "Total": (end - start) * 1000
        })

        return self.prediction

    def close(self):
        self.landmarker.close()
