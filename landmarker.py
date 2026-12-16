import time
from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np

WEIGHTS_PATH = Path(__file__).resolve().parent / "weights" / "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/"
             "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")


class HandLandmarker:
    def __init__(self, download=True):
        if not WEIGHTS_PATH.is_file():
            if not download:
                raise FileNotFoundError(WEIGHTS_PATH)
            WEIGHTS_PATH.parent.mkdir(parents=True, exist_ok=True)
            partial = WEIGHTS_PATH.with_suffix(".part")
            try:
                urlretrieve(MODEL_URL, partial)
                partial.replace(WEIGHTS_PATH)
            finally:
                partial.unlink(missing_ok=True)

        vision = mp.tasks.vision
        base = mp.tasks.BaseOptions(model_asset_path=str(WEIGHTS_PATH),
                                    delegate=mp.tasks.BaseOptions.Delegate.CPU)
        options = vision.HandLandmarkerOptions(
            base_options=base, running_mode=vision.RunningMode.VIDEO, num_hands=1)
        self.detector = vision.HandLandmarker.create_from_options(options)
        self.last_timestamp = -1

    def detect(self, frame, now=None):
        rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp = int((time.monotonic() if now is None else now) * 1000)
        # MediaPipe requires increasing timestamps, even within one millisecond.
        self.last_timestamp = max(timestamp, self.last_timestamp + 1)
        result = self.detector.detect_for_video(image, self.last_timestamp)
        if not result.hand_landmarks:
            return None
        return np.asarray([(p.x, p.y, p.z) for p in result.hand_landmarks[0]],
                          dtype=np.float32)

    def close(self):
        self.detector.close()
