import json
import os
import re
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from threading import RLock, Thread

from mapping_actions import ValidationError


# camera demo process
class CameraController:

    def __init__(self, root, on_event):
        self.root = Path(root)
        self.on_event = on_event
        self._lock = RLock()
        self._process = None
        self._state=self._new_state('stopped', 'Stopped')

    # default camera status
    def _new_state(self, status, message):
        return {'status': status, 'message': message, 'last_event': None, 'last_action': None,
                'view': 'normal', 'view_pending': False, 'view_error': ''}

    def snapshot(self):
        with self._lock:
            return deepcopy(self._state)

    # start demo.py
    def start(self):
        with self._lock:
            if self._process and self._process.poll() is None:
                return self.snapshot()
            self._state = self._new_state('starting', 'Starting camera...')

            environment = os.environ.copy()
            environment.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gesture-controller-cache'))
            environment['PYTHONDONTWRITEBYTECODE'] = '1'
            launch = (
                'import sys\nfrom pathlib import Path\nimport demo\n'
                'fallback = Path(sys.argv[1])\n'
                'if not demo.WEIGHTS.is_file() and fallback.is_file():\n'
                '    demo.WEIGHTS = fallback\n'
                'demo.main(view_commands=sys.stdin)\n'
            )
            fallback=self.root / 'weights/gesture_cnn_120f_7class.pt'

            try:
                process = subprocess.Popen(
                    [sys.executable, '-u', '-c', launch, str(fallback)], cwd=self.root,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1, env=environment)
            except OSError:
                self._state.update(status='error', message='Could not start demo.py.')
                return self.snapshot()
            self._process = process
            Thread(target=self._read_worker, args=(process,), daemon=True).start()
            return self.snapshot()

    # switch camera window size
    def set_view(self, mode):
        if not isinstance(mode, str) or mode not in {'normal', 'mini'}:
            raise ValidationError('Choose normal or mini view.')
        with self._lock:
            process = self._process
            if not process or process.poll() is not None:
                raise ValidationError('Start the camera first.')
            try:
                process.stdin.write(json.dumps({'command': 'view', 'mode': mode}) + '\n')
                process.stdin.flush()
            except (OSError, ValueError):
                raise ValidationError('Camera controls are unavailable. Restart the camera.')
            self._state.update(view_pending=True, view_error='')
            return self.snapshot()

    # read demo output
    def _read_worker(self, process):
        try:
            for line in process.stdout:
                print(line.rstrip(), flush=True)
                with self._lock:
                    if process is not self._process:
                        continue
                    text = line.strip()
                    try:
                        control = json.loads(text)
                    except ValueError:
                        control = None

                    # view updates or gesture events
                    if isinstance(control, dict) and control.get('event') == 'view':
                        mode=control.get('mode')
                        if isinstance(mode, str) and mode in {'normal', 'mini'}:
                            self._state.update(view=mode, view_pending=False,
                                               view_error=control.get('error') or '')
                        continue

                    event=re.match(r'^EVENT(?: #\d+)?: (.+?)(?: \||$)', text)
                    if text in ('CAMERA READY', 'GESTURE NAV', 'D=DEFAULT | SPACE=PAUSE | W=FRAMES | Q=QUIT'):
                        self._state.update(status='running', message='Running')
                    elif event:
                        gesture = event.group(1)
                        result = self.on_event(gesture)
                        self._state.update(last_event=gesture, last_action={
                            'status': result['status'], 'message': result['message']})
            code = process.wait()
            with self._lock:
                if process is self._process:
                    self._state.update(status='stopped' if code == 0 else 'error',
                                       message='Stopped' if code == 0 else 'Demo stopped. Check terminal output.',
                                       view='normal', view_pending=False, view_error='')
                    self._process = None
        finally:
            process.stdout.close()

    # stop the camera process
    def stop(self):
        with self._lock:
            process = self._process
            self._process = None
            self._state = self._new_state('stopped', 'Stopped')
        if process and process.poll() is None:
            try:
                process.stdin.write(json.dumps({'command': 'stop'}) + '\n')
                process.stdin.flush()
                process.wait(timeout=1)
            except (OSError, ValueError, subprocess.TimeoutExpired):
                try:
                    process.terminate()
                    process.wait(timeout=3)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        if process and process.stdin:
            process.stdin.close()
        return self.snapshot()


