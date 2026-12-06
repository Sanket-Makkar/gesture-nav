"""Live gesture recognition demo."""

import time
import argparse
from pathlib import Path
from collections import deque

import cv2
import numpy as np

from runtime import GestureRuntime
from model import WINDOW_SIZE, CLASSES


CAMERA_FPS = 30
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
PANEL_WIDTH = 420
LATENCY_HISTORY = 120
CONFIDENCE_THRESHOLD = 0.50

# hand skeleton connections
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

GREEN = (180, 230, 85)
BLUE = (225, 160, 85)
ORANGE = (75, 170, 255)
RED = (90, 90, 230)
WHITE = (240, 240, 240)
GRAY = (165, 165, 165)
BACKGROUND = (26, 28, 30)
TRACK = (55, 57, 60)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def text(frame, value, x, y, color=WHITE, scale=0.5):
    cv2.putText(
        frame, str(value), (x, y),
        FONT, scale, color, 1, cv2.LINE_AA
    )


# draw hand skeleton over camera feed
def draw_hand(frame, landmarks):
    if landmarks is None:
        return

    h, w = frame.shape[:2]
    points = [(int(x * w), int(y * h)) for x, y, z in landmarks]

    for a, b in CONNECTIONS:
        cv2.line(frame, points[a], points[b], GREEN, 2, cv2.LINE_AA)

    for point in points:
        cv2.circle(frame, point, 4, GREEN, -1, cv2.LINE_AA)
        cv2.circle(frame, point, 2, WHITE, -1, cv2.LINE_AA)


# draw rolling inference latency
def draw_latency(panel, history):
    left, right = 18, PANEL_WIDTH - 18
    top, bottom = 389, panel.shape[0] - 15

    if bottom <= top:
        return

    cv2.rectangle(panel, (left, top), (right, bottom), TRACK, 1)

    if not history:
        text(panel, "Waiting for first prediction...",
             left + 12, top + 28, GRAY, 0.43)
        return

    frame_budget = 1000 / CAMERA_FPS
    max_ms = max(40.0, max(row[0] for row in history) * 1.15)

    def y_position(ms):
        return bottom - int(
            min(ms, max_ms) / max_ms * (bottom - top)
        )

    # 30 FPS processing budget
    budget_y = y_position(frame_budget)
    cv2.line(panel, (left, budget_y), (right, budget_y), RED, 1)
    text(panel, f"{frame_budget:.1f} ms",
         right - 65, budget_y - 5, RED, 0.35)

    # plot total, MediaPipe and CNN latency
    for column, color in [
        (0, GREEN),
        (1, BLUE),
        (2, ORANGE)
    ]:
        points = []

        for i, values in enumerate(history):
            x = right - int(
                (len(history) - 1 - i)
                * (right - left) / (LATENCY_HISTORY - 1)
            )
            points.append((x, y_position(values[column])))

        if len(points) > 1:
            cv2.polylines(
                panel,
                [np.array(points, dtype=np.int32)],
                False, color, 2, cv2.LINE_AA
            )

    text(panel, f"{max_ms:.0f} ms", left + 5, top + 13, GRAY, 0.34)


# draw predictions, probabilities and performance panel
def draw_panel(frame, runtime, fps, history):
    panel = np.full(
        (frame.shape[0], PANEL_WIDTH, 3),
        BACKGROUND, dtype=np.uint8
    )

    text(panel, "GESTURE NAVIGATION", 18, 29, GREEN, 0.65)

    text(
        panel,
        f"FPS {fps:.1f}/{CAMERA_FPS}   |   CNN {str(runtime.device).upper()}   |   "
        f"BUFFER {len(runtime.landmark_window)}/{WINDOW_SIZE}",
        18, 52, GRAY, 0.42
    )

    status = "HAND DETECTED" if runtime.landmarks is not None else "NO HAND"
    text(panel, status, 18, 73,
         GREEN if runtime.landmarks is not None else ORANGE, 0.44)

    if not runtime.trained:
        text(panel, "UNTRAINED MODEL", 260, 73, ORANGE, 0.42)

    # main prediction
    text(panel, "CURRENT PREDICTION", 18, 101, GRAY, 0.43)

    prediction = runtime.prediction
    probabilities = [0.0] * len(CLASSES)
    selected_index = -1

    if prediction is not None and runtime.trained:
        probabilities = prediction["probabilities"]

        raw_index = int(np.argmax(probabilities))
        raw_confidence = probabilities[raw_index]

        accepted = (
            raw_index == 0
            or (
                runtime.landmarks is not None
                and raw_confidence >= CONFIDENCE_THRESHOLD
            )
        )

        selected_index = raw_index if accepted else 0
        selected_label = CLASSES[selected_index]

        text(panel, selected_label, 18, 133, WHITE, 0.85)

        if accepted:
            text(panel, f"{raw_confidence:.1%} confidence",
                 18, 155, GREEN, 0.52)
        else:
            text(
                panel,
                f"No gesture accepted ({raw_confidence:.1%} raw)",
                18, 155, ORANGE, 0.45
            )

    elif prediction is not None:
        text(panel, "Model not trained", 18, 133, ORANGE, 0.65)

    else:
        text(panel, "Filling buffer...", 18, 133, WHITE, 0.65)

    cv2.line(panel, (18, 169), (PANEL_WIDTH - 18, 169), TRACK, 1)

    # confidence bars for every class
    text(panel, "CLASS PROBABILITIES", 18, 190, GRAY, 0.43)

    for i, (label, probability) in enumerate(zip(CLASSES, probabilities)):
        y = 211 + i * 21
        selected = i == selected_index

        text(panel, label, 18, y,
             WHITE if selected else GRAY, 0.43)

        cv2.rectangle(panel, (143, y - 11), (321, y + 1), TRACK, -1)

        width = int(178 * probability)
        if width > 0:
            cv2.rectangle(
                panel, (143, y - 11), (143 + width, y + 1),
                GREEN if selected else BLUE, -1
            )

        text(panel, f"{probability:.1%}", 334, y,
             GREEN if selected else WHITE, 0.41)

    # latency summary and graph
    cv2.line(panel, (18, 351), (PANEL_WIDTH - 18, 351), TRACK, 1)

    text(panel, "INFERENCE LATENCY", 18, 371, GRAY, 0.43)

    total = runtime.latency.get("Total", 0)
    spatial = runtime.latency.get("Spatial", 0)
    temporal = runtime.latency.get("Temporal", 0)

    text(panel, f"Total {total:.1f}", 18, 384, GREEN, 0.38)
    text(panel, f"MediaPipe {spatial:.1f}", 134, 384, BLUE, 0.38)
    text(panel, f"CNN {temporal:.1f} ms", 296, 384, ORANGE, 0.38)

    draw_latency(panel, history)

    return cv2.hconcat([frame, panel])


def demo(device=None, camera_id=0):
    runtime = GestureRuntime(device=device)

    # initialize camera
    camera = cv2.VideoCapture(camera_id)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    camera.set(cv2.CAP_PROP_FPS, CAMERA_FPS)

    fps = 0
    latency_history = deque(maxlen=LATENCY_HISTORY)

    try:
        if not camera.isOpened():
            raise RuntimeError("Unable to open webcam")

        while True:
            start = time.perf_counter()

            # grab next frame
            success, frame = camera.read()
            if not success:
                break

            # run inference
            prediction = runtime.process_frame(frame)

            if prediction is not None:
                latency_history.append((
                    runtime.latency["Total"],
                    runtime.latency["Spatial"],
                    runtime.latency["Temporal"]
                ))

            # visualize results
            draw_hand(frame, runtime.landmarks)
            display = draw_panel(frame, runtime, fps, latency_history)

            cv2.imshow("Gesture Navigation", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("s"):
                Path("figures").mkdir(exist_ok=True)
                cv2.imwrite("figures/demo_snapshot.png", display)
                print("Saved figures/demo_snapshot.png")

            # measure actual processing FPS
            elapsed = time.perf_counter() - start
            current_fps = 1 / elapsed if elapsed > 0 else 0
            fps = 0.9 * fps + 0.1 * current_fps

    finally:
        camera.release()
        runtime.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "mps"])
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    demo(device=args.device, camera_id=args.camera)
