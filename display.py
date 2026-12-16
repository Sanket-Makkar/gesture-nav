import json
import os
import sys
from queue import Empty, Queue
from threading import Event, Thread
import AppKit
import cv2
import numpy as np

from model import WINDOW_SIZE as FRAMES, CLASSES as NAMES

LINKS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
WINDOW_NAME = 'Gesture Navigation'
MINI_SIZE = (320, 240)


def display(frame, landmarks, scores, nav, observed, tracked, now, *,
            mini=False, buffer_full=True):
    h, w = frame.shape[:2]
    frame = frame.copy()
    color = (100, 225, 100) if nav.mode == 'DEFAULT' else (80, 175, 255)
    if landmarks is not None:
        pts = [(int(x * w), int(y * h)) for x, y, z in landmarks]
        for a, b in LINKS:
            cv2.line(frame, pts[a], pts[b], (100, 225, 100), 2)
        for pt in pts:
            cv2.circle(frame, pt, 3, (100, 225, 100), -1)
    frame = cv2.flip(frame, 1)
    if mini:
        scale = min(MINI_SIZE[0] / w, MINI_SIZE[1] / h)
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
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
        cv2.putText(panel, str(s), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                    size, color, 1, cv2.LINE_AA)

    label(f'MODE: {nav.mode}', 12, 30, color, 0.65)
    label(f'INPUT: {observed} x {FRAMES // observed}', 12, 57)
    label(f'TRACKED: {tracked}/{FRAMES}', 12, 81)
    label(f'STATUS: {nav.status[:30]}', 12, 107, color, 0.38)
    current = NAMES[nav.last_event] if now - nav.event_at < 0.9 else 'No Gesture'
    label(f'ACTION: {current}', 12, 139, color, 0.49)
    label(f'EVENTS: {nav.events}', 12, 164)
    for i, name in enumerate(NAMES):
        y = 192 + 19 * i
        score = float(scores[i]) if scores is not None else 0.0
        label(name + (' (off)' if i == 4 else ''), 12, y,
              (140, 140, 140) if i == 4 else (235, 235, 235), 0.34)
        cv2.rectangle(panel, (150, y - 9), (320, y + 2), (60, 60, 60), -1)
        cv2.rectangle(panel, (150, y - 9), (150 + int(170 * score), y + 2),
                      (110, 110, 110) if i == 4 else color, -1)
        label(f'{score:.0%}', 332, y, size=0.35)
    return cv2.hconcat((frame, panel))


class PreviewWindow:
    def __init__(self, commands=None):
        self.mode = 'normal'
        self.requested = 'normal'
        self._commands = Queue(maxsize=1)
        self._stop = Event()
        self._normal = None
        self._ack_pending = False
        self._managed = commands is not None
        self._window_initialized = False
        if commands is not None:
            Thread(target=self._read_commands, args=(commands,), daemon=True).start()

    def _read_commands(self, stream):
        owned = False
        try:
            # Duplicate the pipe so the daemon cannot lock buffered stdin at shutdown
            # This is a workaround for a bug in python 3.11
            stream = os.fdopen(os.dup(stream.fileno()), 'rb', buffering=0)
            owned = True
        except (AttributeError, OSError, ValueError):
            pass
        try:
            for line in stream:
                try:
                    message = json.loads(line)
                except (ValueError, TypeError):
                    continue
                if not isinstance(message, dict):
                    continue
                if message.get('command') == 'stop':
                    return
                mode = message.get('mode')
                if message.get('command') == 'view' and mode in ('normal', 'mini'):
                    self.request(mode)
        finally:
            if owned:
                stream.close()
            self._stop.set()

    def request(self, mode):
        if mode not in ('normal', 'mini'):
            raise ValueError('Choose normal or mini view.')
        try:
            self._commands.get_nowait()
        except Empty:
            pass
        self._commands.put_nowait(mode)

    def poll(self):
        try:
            self.requested = self._commands.get_nowait()
            self._ack_pending = True
        except Empty:
            pass
        return not self._stop.is_set()

    def _emit(self, error=None):
        if self._managed:
            print(json.dumps({'event': 'view', 'mode': self.mode, 'error': error}),
                  flush=True)
        self._ack_pending = False

    @staticmethod
    def _native_window():
        import AppKit
        for window in AppKit.NSApplication.sharedApplication().windows():
            if str(window.title()) == WINDOW_NAME:
                return window
        raise RuntimeError('Camera window is unavailable.')

    def _remember_normal(self):
        window = self._native_window()
        frame = window.frame()
        self._normal = {
            'frame': ((frame.origin.x, frame.origin.y), (frame.size.width, frame.size.height)),
            'style': window.styleMask(), 'level': window.level(),
            'behavior': window.collectionBehavior(), 'mouse': window.ignoresMouseEvents(),
            'hide': window.hidesOnDeactivate(), 'can_hide': window.canHide(),
        }

    def _show_frame(self, frame):
        cv2.imshow(WINDOW_NAME, frame)
        if self._window_initialized:
            return
        self._window_initialized = True
        if sys.platform == 'darwin':
            try:
                import AppKit
                window = self._native_window()
                window.setStyleMask_(window.styleMask() | AppKit.NSWindowStyleMaskClosable)
            except Exception:
                pass

    def _apply_window_mode(self, mode):
        window = self._native_window()
        if mode == 'mini':
            screen = window.screen() or AppKit.NSScreen.mainScreen()
            visible = screen.visibleFrame()
            width, height = MINI_SIZE
            frame = ((visible.origin.x + visible.size.width - width - 16,
                      visible.origin.y + 16), (width, height))
            window.setStyleMask_(AppKit.NSWindowStyleMaskBorderless)
            window.setLevel_(AppKit.NSFloatingWindowLevel)
            window.setCollectionBehavior_(
                AppKit.NSWindowCollectionBehaviorCanJoinAllSpaces
                | AppKit.NSWindowCollectionBehaviorFullScreenAuxiliary
                | getattr(AppKit, 'NSWindowCollectionBehaviorCanJoinAllApplications', 0))
            window.setHidesOnDeactivate_(False)
            window.setCanHide_(False)
            window.setIgnoresMouseEvents_(True)
            window.setFrame_display_(frame, True)
            window.orderFrontRegardless()
        elif self._normal is not None:
            saved = self._normal
            window.setStyleMask_(saved['style'])
            window.setLevel_(saved['level'])
            window.setCollectionBehavior_(saved['behavior'])
            window.setHidesOnDeactivate_(saved['hide'])
            window.setCanHide_(saved['can_hide'])
            window.setIgnoresMouseEvents_(saved['mouse'])
            window.setFrame_display_(saved['frame'], True)

    def show(self, frame, landmarks, scores, nav, observed, tracked, now, *,
             buffer_full=True):
        args = (frame, landmarks, scores, nav, observed, tracked, now)
        target = self.requested
        changed = target != self.mode
        if changed and self.mode == 'normal':
            try:
                try:
                    self._remember_normal()
                except RuntimeError:
                    self._show_frame(display(*args))
                    self._remember_normal()
            except Exception:
                target = self.requested = self.mode
                changed = False
                self._emit('Could not switch camera view.')

        self._show_frame(display(*args, mini=target == 'mini', buffer_full=buffer_full))
        if changed:
            try:
                self._apply_window_mode(target)
            except Exception:
                self.requested = self.mode
                try:
                    self._apply_window_mode(self.mode)
                except Exception:
                    pass
                self._show_frame(display(*args, mini=self.mode == 'mini',
                                         buffer_full=buffer_full))
                self._emit('Could not switch camera view.')
            else:
                self.mode = target
                self._emit()
        elif self._ack_pending:
            self._emit()

        cv2.waitKey(1)
        try:
            if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) >= 1:
                return True
            if sys.platform == 'darwin':
                import AppKit
                window = self._native_window()
                return bool(window.isMiniaturized() or AppKit.NSApplication.sharedApplication().isHidden())
        except (cv2.error, RuntimeError):
            pass
        return False
