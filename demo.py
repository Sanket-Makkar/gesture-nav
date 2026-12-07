
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parent

WEIGHTS = ROOT / "weights/gesture_cnn_120f_7class (2).pt"
HAND_MODEL = ROOT / "weights/hand_landmarker.task"

CLASSES = [
    "No Gesture",
    "Swipe Left",
    "Swipe Right",
    "Open Twice",
    "Grab",
    "Swipe Up",
    "Swipe Down",
]

MODEL_FRAMES = 120

# Actual camera frames used in a 120-frame window.
# Press W to cycle through these modes.
FRAME_OPTIONS = (30, 40, 20, 120)
OBSERVED_FRAMES = 120

PREDICT_EVERY = 0.1
PREDICTION_EMA = 0.80

COOLDOWN_SECONDS = 0.65
EVENT_DISPLAY_SECONDS = 0.90

# After resetting to 120 no-hand frames, wait until at
# least this fraction has been replaced by tracked frames.
MIN_TRACKED_FRACTION = 0.60


# ============================================================
# LIGHTER CONFIDENCE THRESHOLDS
# (minimum confidence, minimum margin)
# ============================================================

ACTION_THRESHOLDS = {
    1: (0.60, 0.04),  # Swipe Left
    2: (0.60, 0.04),  # Swipe Right
    3: (0.45, 0.12),  # Open Twice
    4: (0.60, 0.10),  # Grab
    5: (0.45, 0.18),  # Swipe Up
    6: (0.53, 0.22),  # Swipe Down
}


# ============================================================
# MODEL
# ============================================================

class CausalConv1d(nn.Conv1d):
    def forward(self, x):
        padding = (
            (self.kernel_size[0] - 1)
            * self.dilation[0]
        )

        return super().forward(
            F.pad(x, (padding, 0))
        )


class GestureCNN(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()

        self.projection = nn.Sequential(
            nn.Linear(63, hidden_dim),
            nn.ReLU(),
        )

        self.temporal = nn.Sequential(
            CausalConv1d(hidden_dim, hidden_dim, 5),
            nn.ReLU(),

            CausalConv1d(
                hidden_dim, hidden_dim, 3, dilation=2
            ),
            nn.ReLU(),

            CausalConv1d(
                hidden_dim, hidden_dim, 3, dilation=4
            ),
            nn.ReLU(),

            CausalConv1d(
                hidden_dim, hidden_dim, 3, dilation=8
            ),
            nn.ReLU(),

            CausalConv1d(
                hidden_dim, hidden_dim, 3, dilation=16
            ),
            nn.ReLU(),

            CausalConv1d(
                hidden_dim, hidden_dim, 3, dilation=32
            ),
            nn.ReLU(),
        )

        self.classifier = nn.Linear(
            hidden_dim, 7
        )

    def forward(self, x):
        x = self.projection(x)
        x = self.temporal(x.transpose(1, 2))
        return self.classifier(x[:, :, -1])


def load_model():
    checkpoint = torch.load(
        WEIGHTS,
        map_location="cpu",
        weights_only=True,
    )

    state = checkpoint

    for key in (
        "model_state_dict",
        "state_dict",
        "model",
        "weights",
    ):
        if (
            isinstance(checkpoint, dict)
            and isinstance(checkpoint.get(key), dict)
        ):
            state = checkpoint[key]
            break

    if all(k.startswith("module.") for k in state):
        state = {
            k.removeprefix("module."): v
            for k, v in state.items()
        }

    hidden_dim = int(
        state["projection.0.weight"].shape[0]
    )

    model = GestureCNN(hidden_dim)
    model.load_state_dict(state, strict=True)
    model.eval()

    return model


# ============================================================
# BUFFER
# ============================================================

def add_frame(buffer, features, detected, count):
    """
    Insert a real camera observation into the buffer.
    Repetition is used only to produce 120 model frames.
    """
    repeats = MODEL_FRAMES // count

    for _ in range(repeats):
        buffer.append((
            features.copy(),
            detected,
        ))


def erase_buffer_to_no_hand(buffer):
    """
    IMMEDIATELY replace all 120 entries with the same
    representation used when MediaPipe detects no hand.

    No waiting for the next camera frame.
    No copying a previous hand pose.
    """
    empty = np.zeros(
        63,
        dtype=np.float32,
    )

    buffer.clear()

    for _ in range(MODEL_FRAMES):
        buffer.append((
            empty.copy(),
            False,
        ))

    assert len(buffer) == MODEL_FRAMES


def predict(model, buffer):
    sequence = np.stack(
        [features for features, _ in buffer]
    ).astype(np.float32)

    tensor = torch.from_numpy(
        sequence
    ).unsqueeze(0)

    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.softmax(
            logits, dim=1
        )[0].cpu().numpy()

    return probabilities


# ============================================================
# CONFIDENCE AND MARGIN FILTER
# ============================================================

def evaluate_gesture(probabilities):
    """
    Evaluate gesture confidence and margin.

    Grab (class 4) is completely ignored:
        - Never triggers an event
        - Never resets the buffer
        - Is not reassigned to another gesture

    Returns:
        gesture_class or None,
        confidence,
        margin,
        rejection_reason
    """

    # Highest-probability class across all 7 classes.
    winner = int(np.argmax(probabilities))

    # Ignore No Gesture.
    if winner == 0:
        return None, 0.0, 0.0, "NO GESTURE"

    # Ignore Grab entirely.
    if winner == 4:
        return (
            None,
            float(probabilities[4]),
            0.0,
            "GRAB IGNORED",
        )

    confidence = float(probabilities[winner])

    # Find the strongest competing actionable gesture.
    # Grab and No Gesture are excluded from margin.
    runner = max(
        (
            cls
            for cls in range(1, 7)
            if cls not in (winner, 4)
        ),
        key=lambda cls: float(probabilities[cls]),
    )

    margin = confidence - float(probabilities[runner])

    min_conf, min_margin = ACTION_THRESHOLDS[winner]

    if confidence < min_conf:
        return (
            None,
            confidence,
            margin,
            "LOW CONFIDENCE",
        )

    if margin < min_margin:
        return (
            None,
            confidence,
            margin,
            "LOW MARGIN",
        )

    return (
        winner,
        confidence,
        margin,
        "ACCEPTED",
    )


# ============================================================
# DISPLAY
# ============================================================

def draw_display(
    frame,
    landmarks,
    smooth,
    status,
    event,
    event_until,
    count,
    tracked,
    now,
):
    h, w = frame.shape[:2]

    # Draw hand landmarks.
    if landmarks is not None:
        points = []

        for x, y, z in landmarks:
            px = int(x * w)
            py = int(y * h)

            points.append((px, py))

            cv2.circle(
                frame,
                (px, py),
                3,
                (100, 230, 100),
                -1,
            )

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (5, 9), (9, 10), (10, 11), (11, 12),
            (9, 13), (13, 14), (14, 15), (15, 16),
            (13, 17), (17, 18), (18, 19), (19, 20),
            (0, 17),
        ]

        for a, b in connections:
            cv2.line(
                frame,
                points[a],
                points[b],
                (100, 230, 100),
                2,
            )

    panel = np.full(
        (h, 410, 3),
        (28, 28, 28),
        dtype=np.uint8,
    )

    def write(message, x, y, color=(240, 240, 240), size=0.45):
        cv2.putText(
            panel,
            message,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            size,
            color,
            1,
            cv2.LINE_AA,
        )

    write(
        "GESTURE NAV - SIMPLE",
        14, 27,
        (120, 230, 120),
        0.60,
    )

    write(
        f"INPUT: {count} x {MODEL_FRAMES // count}",
        14, 53,
    )

    write(
        f"TRACKED MODEL FRAMES: {tracked}/120",
        14, 78,
    )

    write(
        f"STATUS: {status[:32]}",
        14, 105,
        (100, 180, 255),
        0.39,
    )

    active_event = (
        event
        if now < event_until
        else 0
    )

    write(
        "LAST EVENT:",
        14, 137,
        (165, 165, 165),
    )

    write(
        CLASSES[active_event],
        14, 168,
        (
            (120, 230, 120)
            if active_event
            else (230, 230, 230)
        ),
        0.70,
    )

    for cls, name in enumerate(CLASSES):
        y = 197 + cls * 19

        score = (
            float(smooth[cls])
            if smooth is not None
            else 0.0
        )

        write(
            name,
            14, y,
            (225, 225, 225),
            0.36,
        )

        cv2.rectangle(
            panel,
            (146, y - 9),
            (319, y + 2),
            (65, 65, 65),
            -1,
        )

        cv2.rectangle(
            panel,
            (146, y - 9),
            (146 + int(173 * score), y + 2),
            (120, 220, 110),
            -1,
        )

        write(
            f"{score:.0%}",
            331, y,
            (225, 225, 225),
            0.36,
        )

    write(
        "W: frame mode   Q: quit",
        14, h - 12,
        (165, 165, 165),
        0.38,
    )

    return cv2.hconcat([
        frame,
        panel,
    ])


# ============================================================
# MAIN
# ============================================================

def main():
    torch.set_num_threads(2)

    model = load_model()

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open camera."
        )

    cap.set(
        cv2.CAP_PROP_FRAME_WIDTH, 480
    )
    cap.set(
        cv2.CAP_PROP_FRAME_HEIGHT, 360
    )

    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(HAND_MODEL)
        ),
        running_mode=(
            mp.tasks.vision.RunningMode.VIDEO
        ),
        num_hands=1,
    )

    landmarker = (
        mp.tasks.vision.HandLandmarker.create_from_options(
            options
        )
    )

    history = deque(
        maxlen=MODEL_FRAMES
    )

    count = OBSERVED_FRAMES

    smoothed = None

    last_prediction_time = float("-inf")
    last_event_time = float("-inf")

    last_event = 0
    event_until = 0.0

    previous_mp_timestamp = -1
    status = "STARTING"

    print("\nGESTURE NAV")
    print("---------------")
    print("No voting")
    print("No motion gating")
    print("Confidence + margin filtering")
    print("Accepted gesture -> 120 no-hand frames")
    print("Predictions every 0.30 seconds")
    print("W: change frame mode")
    print("Q: quit\n")

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                continue

            now = time.monotonic()

            # ----------------------------------------
            # Hand landmarks
            # ----------------------------------------

            rgb = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB,
            )

            mp_image = mp.Image(
                image_format=mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb),
            )

            mp_timestamp = max(
                int(now * 1000),
                previous_mp_timestamp + 1,
            )

            previous_mp_timestamp = mp_timestamp

            result = landmarker.detect_for_video(
                mp_image,
                mp_timestamp,
            )

            landmarks = None

            features = np.zeros(
                63,
                dtype=np.float32,
            )

            if result.hand_landmarks:
                landmarks = np.asarray(
                    [
                        (p.x, p.y, p.z)
                        for p in result.hand_landmarks[0]
                    ],
                    dtype=np.float32,
                )

                features = landmarks.reshape(63)

            detected = (
                landmarks is not None
            )

            # ----------------------------------------
            # Normal rolling buffer update
            # ----------------------------------------

            add_frame(
                history,
                features,
                detected,
                count,
            )

            tracked = sum(
                detected_flag
                for _, detected_flag in history
            )

            # ----------------------------------------
            # Prediction
            # ----------------------------------------

            can_predict = (
                len(history) == MODEL_FRAMES
                and detected
                and tracked >= int(
                    np.ceil(
                        MODEL_FRAMES
                        * MIN_TRACKED_FRACTION
                    )
                )
                and now - last_prediction_time
                >= PREDICT_EVERY
            )

            if can_predict:
                last_prediction_time = now

                raw = predict(
                    model,
                    history,
                )

                if smoothed is None:
                    smoothed = raw.copy()
                else:
                    smoothed = (
                        PREDICTION_EMA * raw
                        + (1 - PREDICTION_EMA)
                        * smoothed
                    )

                (
                    gesture,
                    confidence,
                    margin,
                    reason,
                ) = evaluate_gesture(smoothed)

                status = reason

                # ------------------------------------
                # ACCEPTED GESTURE
                # ------------------------------------

                if gesture is not None:
                    if (
                        now - last_event_time
                        >= COOLDOWN_SECONDS
                    ):
                        last_event = gesture
                        last_event_time = now

                        event_until = (
                            now + EVENT_DISPLAY_SECONDS
                        )

                        status = (
                            f"EVENT: {CLASSES[gesture]}"
                        )

                        print(
                            f"EVENT: {CLASSES[gesture]}"
                            f" | confidence={confidence:.1%}"
                            f" | margin={margin:.1%}"
                        )

                        # ============================
                        # IMMEDIATE EMPTY BUFFER RESET
                        # ============================

                        erase_buffer_to_no_hand(
                            history
                        )

                        # Old scores must not influence
                        # the newly emptied buffer.
                        smoothed = None

                        tracked = 0

                        print(
                            "BUFFER RESET:"
                            " 120 no-hand frames"
                        )

                    else:
                        status = "COOLDOWN"

            elif len(history) < MODEL_FRAMES:
                status = (
                    f"WARMUP {len(history)}/120"
                )

            elif not detected:
                status = "NO HAND"

            elif tracked < int(
                np.ceil(
                    MODEL_FRAMES
                    * MIN_TRACKED_FRACTION
                )
            ):
                status = (
                    f"REFILLING {tracked}/120"
                )

            # ----------------------------------------
            # Display
            # ----------------------------------------

            display = draw_display(
                frame=frame,
                landmarks=landmarks,
                smooth=smoothed,
                status=status,
                event=last_event,
                event_until=event_until,
                count=count,
                tracked=tracked,
                now=now,
            )

            cv2.imshow(
                "Gesture Navigation",
                display,
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("w"):
                index = FRAME_OPTIONS.index(
                    count
                )

                count = FRAME_OPTIONS[
                    (index + 1) % len(FRAME_OPTIONS)
                ]

                history.clear()
                smoothed = None

                last_prediction_time = (
                    float("-inf")
                )

                status = "MODE CHANGED"

                print(
                    f"FRAME MODE: {count}"
                    f" x {MODEL_FRAMES // count}"
                )

    finally:
        cap.release()
        landmarker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
