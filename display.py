import json
import os
import sys
from collections import deque
from threading import Thread
import cv2
import numpy as np
from model import WINDOW_SIZE as FRAMES, CLASSES as NAMES

LINKS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17)
]

WINDOW_NAME = "Gesture Navigation"
MINI_SIZE = (320, 240)

def display(frame, landmarks, scores, nav, observed, tracked, now, *, mini=False):
    h, w = frame.shape[:2]
    frame = frame.copy()

    color = (100, 225, 100) if nav.mode == "DEFAULT" else (80, 175, 255)

    if landmarks is not None:
        pts = [(int(x * w), int(y * h)) for x, y, z in landmarks]
        for a, b in LINKS:
            cv2.line(frame, pts[a], pts[b], (100, 225, 100), 2)
        for pt in pts:
            cv2.circle(frame, pt, 3, (100, 225, 100), -1)

    frame = cv2.flip(frame, 1)

    # miniview mode
    if mini:
        scale = min(MINI_SIZE[0] / w, MINI_SIZE[1] / h)
        size = (round(w * scale), round(h * scale))
        resized = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        preview = np.zeros((MINI_SIZE[1], MINI_SIZE[0], 3), dtype=np.uint8)
        x, y = (MINI_SIZE[0] - size[0]) // 2, (MINI_SIZE[1] - size[1]) // 2
        preview[y:y + size[1], x:x + size[0]] = resized
        center = (MINI_SIZE[0] - 13, 13)
        cv2.circle(preview, center, 7, (20, 20, 20), -1, cv2.LINE_AA)
        cv2.circle(preview, center, 5, color, -1, cv2.LINE_AA)
        return preview

    panel = np.full((h, 410, 3), 28, dtype=np.uint8)

    def label(s, x, y, color=(235, 235, 235), size=0.43):
        cv2.putText(panel, str(s), (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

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

    return cv2.hconcat((frame, panel))


class PreviewWindow:
    def __init__(self, commands=None):
        self.mode = "normal"
        self.requests = deque(maxlen=1)
        self.running = True
        self.started = False
        self.managed = commands is not None
        if self.managed:
            Thread(target=self.read_commands, args=(commands,), daemon=True).start()

    def read_commands(self, stream):
        # Keep the background reader from locking stdin during shutdown.
        with os.fdopen(os.dup(stream.fileno()), "rb", buffering=0) as stream:
            for line in stream:
                message = json.loads(line)
                if message["command"] == "stop":
                    break
                if message["command"] == "view":
                    self.request(message["mode"])
        self.running = False

    def request(self, mode):
        self.requests.append(mode)

    def poll(self):
        return self.running

    def native_window(self):
        import AppKit
        for window in AppKit.NSApplication.sharedApplication().windows():
            if str(window.title()) == WINDOW_NAME:
                return window

    def save_normal(self):
        window = self.native_window()
        self.normal = (window.frame(), window.styleMask(), window.level(),
                       window.collectionBehavior(), window.hidesOnDeactivate(),
                       window.canHide(), window.ignoresMouseEvents())

    def switch_view(self, mode):
        if sys.platform != "darwin":
            cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_TOPMOST, int(mode == "mini"))
            if mode == "mini":
                cv2.moveWindow(WINDOW_NAME, 16, 16)
            return

        import AppKit
        window = self.native_window()
        if mode == "mini":
            screen = window.screen().visibleFrame()
            w, h = MINI_SIZE
            x = screen.origin.x + screen.size.width - w - 16
            y = screen.origin.y + 16
            window.setStyleMask_(AppKit.NSWindowStyleMaskBorderless)
            window.setLevel_(AppKit.NSFloatingWindowLevel)
            window.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                | getattr(AppKit, "NSWindowCollectionBehaviorCanJoinAllApplications", 0)
            )
            window.setHidesOnDeactivate_(False)
            window.setCanHide_(False)
            window.setIgnoresMouseEvents_(True)
            window.setFrame_display_(((x, y), (w, h)), True)
            window.orderFrontRegardless()
        else:
            frame, style, level, behavior, hide, can_hide, mouse = self.normal
            window.setStyleMask_(style)
            window.setLevel_(level)
            window.setCollectionBehavior_(behavior)
            window.setHidesOnDeactivate_(hide)
            window.setCanHide_(can_hide)
            window.setIgnoresMouseEvents_(mouse)
            window.setFrame_display_(frame, True)

    def show(self, frame, landmarks, scores, nav, observed, tracked, now):
        args = (frame, landmarks, scores, nav, observed, tracked, now)
        requested = self.requests.popleft() if self.requests else None
        target = requested if requested is not None else self.mode

        if not self.started:
            cv2.imshow(WINDOW_NAME, display(*args))
            if sys.platform == "darwin":
                import AppKit
                window = self.native_window()
                window.setStyleMask_(window.styleMask() | AppKit.NSWindowStyleMaskClosable)
            self.started = True

        if target != self.mode and target == "mini" and sys.platform == "darwin":
            self.save_normal()

        cv2.imshow(WINDOW_NAME, display(*args, mini=target == "mini"))
        if target != self.mode:
            self.switch_view(target)
            self.mode = target

        if requested is not None and self.managed:
            print(json.dumps({"event": "view", "mode": self.mode, "error": None}), flush=True)

        cv2.waitKey(1)
        try:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1:
                return True
        except cv2.error:
            pass

        if sys.platform == "darwin":
            import AppKit
            window = self.native_window()
            if window is not None:
                return bool(window.isMiniaturized() or AppKit.NSApplication.sharedApplication().isHidden())
        return False
