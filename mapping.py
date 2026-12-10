import string
import sys
import time
from threading import Condition, RLock, Thread

class ValidationError(ValueError):

    def __init__(self, message, field=''):
        super().__init__(message)
        self.field = field

class ActionError(RuntimeError):
    pass

class FailSafeTriggered(ActionError):
    pass
KEYS = set(string.ascii_lowercase + string.digits + "`-=[]\\;',./") | {'left', 'right', 'up', 'down', 'enter', 'space', 'tab', 'esc', 'backspace', 'delete', 'home', 'end', 'pageup', 'pagedown', 'command', 'shift', 'ctrl', 'alt', 'capslock'} | {f'f{i}' for i in range(1, 21)}
MODIFIERS = {'command', 'shift', 'ctrl', 'alt'}
ALIASES = {'cmd': 'command', 'option': 'alt', 'control': 'ctrl', 'return': 'enter', 'escape': 'esc', 'spacebar': 'space'}
ACTION_TYPES = {'key', 'hotkey', 'click', 'double_click', 'scroll', 'hscroll'}

def normalize_key(value, field):
    if not isinstance(value, str):
        raise ValidationError('Enter a keyboard key.', field)
    key = value.strip().lower()
    key = ALIASES.get(key, key)
    if key not in KEYS:
        raise ValidationError(f'Unsupported key: {value!r}.', field)
    return key

def parse_key_press(value, field='action.value'):
    if not isinstance(value, str):
        raise ValidationError('Enter a key, optionally followed by a duration, e.g. up + 3000.', field)
    parts = value.split('+')
    if len(parts) == 1:
        return normalize_key(parts[0], field), None
    if len(parts) != 2:
        raise ValidationError('Use a key followed by milliseconds, e.g. up + 3000.', field)
    key = normalize_key(parts[0], field)
    duration = parts[1].strip()
    digits = duration.lstrip('0')
    if (not duration.isascii() or not duration.isdigit() or len(digits) > 5
            or not 1 <= int(digits or '0') <= 30000):
        raise ValidationError('Hold duration must be a whole number from 1 to 30000 ms.', field)
    return key, int(digits)

def validate_action(action, field='action'):
    if not isinstance(action, dict) or set(action) != {'type', 'value'}:
        raise ValidationError('An action needs a type and value.', field)
    kind, value = (action['type'], action['value'])
    value_field = f'{field}.value'
    if not isinstance(kind, str) or kind not in ACTION_TYPES:
        raise ValidationError('Choose a supported action.', f'{field}.type')
    if kind == 'key':
        key, duration = parse_key_press(value, value_field)
        value = key if duration is None else f'{key} + {duration}'
    elif kind == 'hotkey':
        if not isinstance(value, list) or not 2 <= len(value) <= 5:
            raise ValidationError('Use a shortcut such as command+shift+s.', value_field)
        value = [normalize_key(key, value_field) for key in value]
        if len(set(value)) != len(value) or value[-1] in MODIFIERS or any((key not in MODIFIERS for key in value[:-1])):
            raise ValidationError('Use modifiers followed by one key, e.g. command+c.', value_field)
    elif kind in {'click', 'double_click'}:
        if not isinstance(value, str) or value not in {'left', 'right', 'middle'}:
            raise ValidationError('Choose left, right, or middle.', value_field)
    elif type(value) is not int or value == 0 or (not -100 <= value <= 100):
        raise ValidationError('Scroll must be a whole number from −100 to 100, excluding 0.', value_field)
    return {'type': kind, 'value': value}

def describe_action(action):
    kind, value = (action['type'], action['value'])
    labels = {'key': 'Key press', 'hotkey': 'Shortcut', 'click': 'Click', 'double_click': 'Double click', 'scroll': 'Scroll', 'hscroll': 'Scroll'}
    if kind == 'key':
        key, duration = parse_key_press(value)
        value = key.title() if duration is None else f'{key.title()} ({duration} ms)'
    elif kind == 'hotkey':
        value = ' + '.join((key.title() for key in value))
    elif kind == 'scroll':
        value = f"{('Up' if value > 0 else 'Down')} {abs(value)}"
    elif kind == 'hscroll':
        value = f"{('Right' if value > 0 else 'Left')} {abs(value)}"
    else:
        value = value.title()
    return f'{labels[kind]} · {value}'

class ActionController:

    def __init__(self, backend=None, *, clock=time.monotonic):
        self._backend = backend
        self._clock = clock
        self._condition = Condition(RLock())
        self._held = {}
        self._worker = None
        self.on_error = None

    def _get_backend(self):
        if self._backend is None:
            if sys.platform == 'darwin':
                try:
                    from Quartz import CGPreflightPostEventAccess
                    if not CGPreflightPostEventAccess():
                        raise ActionError('Allow control access for the app running Python in System Settings > Privacy & Security, then restart.')
                except ImportError as exc:
                    raise ActionError('Install requirements.txt before executing actions.') from exc
            try:
                import pyautogui
                self._backend = pyautogui
            except Exception as exc:
                raise ActionError('PyAutoGUI is unavailable. Check installation and desktop access.') from exc
        self._backend.FAILSAFE = True
        self._backend.PAUSE = 0.1
        return self._backend

    def execute(self, action):
        action = validate_action(action)
        with self._condition:
            backend = self._get_backend()
            kind, value = action['type'], action['value']
            try:
                if kind == 'key':
                    key, duration = parse_key_press(value)
                    if duration is not None:
                        self._start_hold(backend, key, duration)
                    elif key in self._held:
                        backend.keyDown(key, _pause=False)
                    else:
                        backend.press(key)
                elif kind == 'hotkey':
                    if self._held.keys() & set(value):
                        self._hotkey_with_held_keys(backend, value)
                    else:
                        backend.hotkey(*value, interval=0.05)
                elif kind == 'click':
                    backend.click(button=value)
                elif kind == 'double_click':
                    backend.doubleClick(button=value, interval=0.12)
                elif kind == 'hscroll':
                    self._horizontal_scroll(backend, value)
                else:
                    backend.scroll(value)
            except backend.FailSafeException as exc:
                try:
                    self._release_all_locked()
                except Exception:
                    pass
                raise FailSafeTriggered('Fail-safe triggered. Controller disabled.') from exc
            except Exception as exc:
                raise ActionError('Action failed. Check macOS Accessibility permission.') from exc

    def _start_hold(self, backend, key, duration_ms):
        deadline = self._clock() + duration_ms / 1000
        if key in self._held:
            backend.failSafeCheck()
            self._held[key] = max(self._held[key], deadline)
        else:
            self._held[key] = deadline
            try:
                backend.keyDown(key, _pause=False)
            except BaseException:
                self._release_key_locked(key)
                raise
        if self._worker is None:
            try:
                self._worker = Thread(target=self._release_loop, daemon=True)
                self._worker.start()
            except BaseException:
                self._worker = None
                self._release_all_locked()
                raise
        self._condition.notify_all()

    def _release_key_locked(self, key):
        backend = self._backend
        failsafe = backend.FAILSAFE
        try:
            # The corner fail-safe must never prevent releasing a key.
            backend.FAILSAFE = False
            backend.keyUp(key, _pause=False)
        finally:
            backend.FAILSAFE = failsafe
            self._held.pop(key, None)

    def _release_all_locked(self):
        error = None
        for key in list(self._held):
            try:
                self._release_key_locked(key)
            except Exception as exc:
                error = error or exc
        self._condition.notify_all()
        if error is not None:
            raise error

    def release_all(self):
        error = None
        with self._condition:
            try:
                self._release_all_locked()
            except Exception:
                error = ActionError('Could not release a held key. Controller disabled.')
        if error is not None and self.on_error is not None:
            self.on_error(error)

    def _release_loop(self):
        error = None
        while True:
            with self._condition:
                if not self._held:
                    self._worker = None
                    return
                try:
                    self._backend.failSafeCheck()
                    now = self._clock()
                    for key, deadline in list(self._held.items()):
                        if deadline <= now:
                            self._release_key_locked(key)
                except self._backend.FailSafeException:
                    error = FailSafeTriggered('Fail-safe triggered. Controller disabled.')
                except Exception:
                    error = ActionError('Key hold failed. Controller disabled.')
                if error is not None:
                    try:
                        self._release_all_locked()
                    except Exception:
                        pass
                    self._worker = None
                    break
                if self._held:
                    wait = max(0, min(self._held.values()) - self._clock())
                    self._condition.wait(timeout=min(wait, 0.05))
        # The handler takes its configuration lock, so notify outside this lock.
        if self.on_error is not None:
            self.on_error(error)

    def _hotkey_with_held_keys(self, backend, keys):
        pressed = []
        try:
            for key in keys:
                backend.keyDown(key, _pause=False)
                pressed.append(key)
                time.sleep(0.05)
        finally:
            for key in reversed(pressed):
                if key not in self._held:
                    failsafe = backend.FAILSAFE
                    try:
                        backend.FAILSAFE = False
                        backend.keyUp(key, _pause=False)
                    finally:
                        backend.FAILSAFE = failsafe

    @staticmethod
    def _horizontal_scroll(backend, amount):
        if sys.platform != 'darwin':
            backend.hscroll(amount)
            return
        import Quartz
        remaining = abs(amount)
        while remaining:
            backend.failSafeCheck()
            step = min(remaining, 10)
            delta = -step if amount > 0 else step
            event = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, 0, delta)
            if event is None:
                raise ActionError('Could not create a horizontal scroll event.')
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)
            remaining -= step
            time.sleep(backend.PAUSE)

from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
from threading import RLock
DEFAULT_CONFIG = {'enabled': False, 'mappings': [{'signal': 'Swipe Left', 'action': {'type': 'key', 'value': 'left'}, 'enabled': True}, {'signal': 'Swipe Right', 'action': {'type': 'key', 'value': 'right'}, 'enabled': True}, {'signal': 'Grab', 'action': {'type': 'click', 'value': 'left'}, 'enabled': True}]}

def validate_signal(value, field='gesture'):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 100:
        raise ValidationError('Enter a signal between 1 and 100 characters.', field)
    value = value.strip()
    if any((ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValidationError('Signals cannot contain control characters.', field)
    return value

def validate_config(data):
    if not isinstance(data, dict):
        raise ValidationError('Configuration must be a JSON object.')
    required = {'enabled', 'mappings'}
    legacy = {'cooldown_ms', 'rearm_policy', 'neutral_signal', 'active_profile'}
    if not required <= data.keys() or data.keys() - required - legacy:
        raise ValidationError('Configuration has missing or unsupported fields.')
    if type(data['enabled']) is not bool:
        raise ValidationError('Enabled must be true or false.', 'enabled')
    active = data.get('active_profile', 1)
    if type(active) is not int or not 1 <= active <= 3:
        raise ValidationError('Choose Profile 1, 2, or 3.', 'active_profile')
    mappings = data['mappings']
    if not isinstance(mappings, list) or len(mappings) > 100:
        raise ValidationError('Use no more than 100 mappings.', 'mappings')
    seen, clean = set(), []
    for index, mapping in enumerate(mappings):
        field = f'mappings.{index}'
        if not isinstance(mapping, dict) or set(mapping) != {'signal', 'action', 'enabled'}:
            raise ValidationError('Each mapping needs a signal, action, and enabled state.', field)
        signal = validate_signal(mapping['signal'], f'{field}.signal')
        if signal in seen:
            raise ValidationError('Signal strings must be unique.', f'{field}.signal')
        if type(mapping['enabled']) is not bool:
            raise ValidationError('Enabled must be true or false.', f'{field}.enabled')
        seen.add(signal)
        clean.append({'signal': signal, 'action': validate_action(mapping['action'], f'{field}.action'),
                      'enabled': mapping['enabled']})
    return {'enabled': data['enabled'], 'active_profile': active, 'mappings': clean}

class MappingManager:

    def __init__(self, path):
        self.path = Path(path)
        self.lock = RLock()
        self.revision = 0
        if self.path.exists():
            try:
                data = json.loads(self.path.read_text(encoding='utf-8'))
            except (OSError, ValueError) as exc:
                raise ValueError(f'Cannot read {self.path}. Fix the file before starting.') from exc
        else:
            data = deepcopy(DEFAULT_CONFIG)
        if isinstance(data, dict) and 'profiles' in data:
            if set(data) != {'enabled', 'active_profile', 'profiles'}:
                raise ValueError('Saved profile configuration has unsupported fields.')
            profiles = data['profiles']
            if not isinstance(profiles, list) or len(profiles) != 3:
                raise ValueError('Saved configuration must contain exactly three profiles.')
            self._profiles = []
            for profile in profiles:
                if not isinstance(profile, dict) or set(profile) != {'mappings'}:
                    raise ValueError('Each saved profile must contain mappings.')
                clean = validate_config({'enabled': data['enabled'], 'active_profile': data['active_profile'],
                                         'mappings': profile['mappings']})
                self._profiles.append(clean['mappings'])
            active = data['active_profile']
        else:
            clean = validate_config(data)
            active = clean['active_profile']
            self._profiles = [deepcopy(clean['mappings']) for _ in range(3)]
        self._config = {'enabled': False, 'active_profile': active,
                        'mappings': deepcopy(self._profiles[active - 1])}
        self._write(self._config)

    def _write(self, config):
        profiles = deepcopy(self._profiles)
        profiles[config['active_profile'] - 1] = deepcopy(config['mappings'])
        saved = {'enabled': config['enabled'], 'active_profile': config['active_profile'],
                 'profiles': [{'mappings': mappings} for mappings in profiles]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        name = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=self.path.parent,
                                             prefix='.config-', suffix='.tmp', delete=False) as handle:
                name = handle.name
                json.dump(saved, handle, indent=2, ensure_ascii=False)
                handle.write('\n')
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(name, self.path)
        finally:
            if name and os.path.exists(name):
                os.unlink(name)

    def snapshot(self):
        with self.lock:
            return deepcopy(self._config)

    def update(self, config):
        with self.lock:
            clean = validate_config(config)
            if 'active_profile' not in config:
                clean['active_profile'] = self._config['active_profile']
            if clean['active_profile'] != self._config['active_profile']:
                raise ValidationError('Switch profiles before editing their mappings.', 'active_profile')
            self._write(clean)
            self._profiles[clean['active_profile'] - 1] = deepcopy(clean['mappings'])
            self._config = clean
            self.revision += 1
            return deepcopy(clean)

    def switch_profile(self, profile):
        if type(profile) is not int or not 1 <= profile <= 3:
            raise ValidationError('Choose Profile 1, 2, or 3.', 'profile')
        with self.lock:
            if profile == self._config['active_profile']:
                return self.snapshot()
            clean = {'enabled': self._config['enabled'], 'active_profile': profile,
                     'mappings': deepcopy(self._profiles[profile - 1])}
            self._write(clean)
            self._config = clean
            self.revision += 1
            return deepcopy(clean)

    def emergency_disable(self):
        with self.lock:
            self._config['enabled'] = False
            self.revision += 1
            try:
                self._write(self._config)
            except OSError:
                pass

from collections import deque
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from threading import Timer
import time

class GestureHandler:

    def __init__(self, manager, controller):
        self.manager = manager
        self.controller = controller
        self._events = deque(maxlen=100)
        self._sequence = 0
        self._test_sequence = 0
        self._pending_test = None
        self._test_timer = None
        self._test_result = None
        if isinstance(controller, ActionController):
            controller.on_error = self._background_error

    def stop_actions(self):
        if isinstance(self.controller, ActionController):
            self.controller.release_all()

    def _background_error(self, error):
        with self.manager.lock:
            self.manager.emergency_disable()
            self.stop_actions()
            self._record({'gesture': 'Key hold', 'execute': True, 'matched': False,
                          'mapping': None, 'action': None, 'executed': False,
                          'controller_enabled': False,
                          'status': 'failsafe' if isinstance(error, FailSafeTriggered) else 'error',
                          'message': str(error)})

    def handle_gesture(self, gesture: str, execute: bool=True):
        gesture = validate_signal(gesture)
        if type(execute) is not bool:
            raise ValidationError('Execute must be true or false.', 'execute')
        with self.manager.lock:
            config = self.manager.snapshot()
            mapping = next((row for row in config['mappings'] if row['signal'] == gesture), None)
            result = {'gesture': gesture, 'execute': execute, 'matched': mapping is not None,
                      'mapping': mapping, 'action': describe_action(mapping['action']) if mapping else None,
                      'executed': False, 'controller_enabled': config['enabled']}
            reason = 'Controller disabled.' if not config['enabled'] else (
                'Mapping disabled.' if mapping and not mapping['enabled'] else None)
            if not mapping:
                result.update(status='no_mapping', message='No mapping found.')
            elif not execute:
                result.update(status='preview', message=f"Matched → {result['action']}",
                              can_execute=reason is None, blocked_reason=reason)
            elif reason:
                result.update(status='disabled' if not config['enabled'] else 'mapping_disabled', message=reason)
            else:
                try:
                    self.controller.execute(mapping['action'])
                    result.update(status='executed', executed=True, message='Executed.')
                except FailSafeTriggered as exc:
                    self.manager.emergency_disable()
                    self.stop_actions()
                    result.update(status='failsafe', message=str(exc), controller_enabled=False)
                except ActionError as exc:
                    result.update(status='error', message=str(exc))
            return self._record(result)

    def _record(self, result):
        self._sequence += 1
        result.update(id=self._sequence, timestamp=datetime.now(timezone.utc).isoformat())
        self._events.appendleft(deepcopy(result))
        return result

    def launch_test(self, gesture, execute=False, delay_ms=0):
        gesture = validate_signal(gesture)
        if type(execute) is not bool:
            raise ValidationError('Execute must be true or false.', 'execute')
        if type(delay_ms) is not int or not 0 <= delay_ms <= 30000:
            raise ValidationError('Delay must be between 0 and 30 seconds.', 'delay_ms')
        with self.manager.lock:
            if self._pending_test:
                raise ValidationError('Cancel the scheduled test before launching another.')
            if delay_ms == 0:
                result = self.handle_gesture(gesture, execute)
                self._test_result = deepcopy(result)
                return result
            config = self.manager.snapshot()
            mapping = next((row for row in config['mappings'] if row['signal'] == gesture), None)
            self._test_sequence += 1
            pending = {'test_id': self._test_sequence, 'gesture': gesture, 'execute': execute, 'status': 'scheduled', 'message': 'Scheduled.', 'executed': False, 'matched': mapping is not None, 'mapping': mapping, 'action': describe_action(mapping['action']) if mapping else None, 'controller_enabled': config['enabled'], 'delay_ms': delay_ms, 'scheduled_for': (datetime.now(timezone.utc) + timedelta(milliseconds=delay_ms)).isoformat()}
            self._pending_test = self._record(pending)
            self._test_timer = Timer(delay_ms / 1000, self._run_test, args=(pending['test_id'],))
            self._test_timer.daemon = True
            self._test_timer.start()
            return deepcopy(pending)

    def _run_test(self, test_id):
        with self.manager.lock:
            if not self._pending_test or self._pending_test['test_id'] != test_id:
                return
            pending = self._pending_test
            self._pending_test = self._test_timer = None
            result = self.handle_gesture(pending['gesture'], pending['execute'])
            result['test_id'] = test_id
            self._test_result = deepcopy(result)

    def cancel_test(self):
        with self.manager.lock:
            if not self._pending_test:
                return {'status': 'idle', 'message': 'No scheduled test.'}
            self._test_timer.cancel()
            pending = self._pending_test
            self._pending_test = self._test_timer = None
            result = {**pending, 'status': 'cancelled', 'message': 'Launch cancelled.', 'controller_enabled': self.manager.snapshot()['enabled']}
            self._test_result = self._record(result)
            return deepcopy(result)

    def activity(self):
        with self.manager.lock:
            return {'events': deepcopy(list(self._events)), 'enabled': self.manager.snapshot()['enabled'], 'revision': self.manager.revision, 'pending_test': deepcopy(self._pending_test), 'test_result': deepcopy(self._test_result)}

from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import re
import sys
import tempfile
from threading import RLock, Thread

class CameraController:
    def __init__(self, root, on_event):
        self.root = Path(root)
        self.on_event = on_event
        self._lock = RLock()
        self._process = None
        self._state = {'status': 'stopped', 'message': 'Stopped', 'last_event': None, 'last_action': None, 'view': 'normal', 'view_pending': False, 'view_error': ''}

    def snapshot(self):
        with self._lock:
            return deepcopy(self._state)

    def start(self):
        with self._lock:
            if self._process and self._process.poll() is None:
                return self.snapshot()
            self._state = {'status': 'starting', 'message': 'Starting camera...',
                           'last_event': None, 'last_action': None, 'view': 'normal', 'view_pending': False, 'view_error': ''}
            environment = os.environ.copy()
            environment.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'gesture-controller-cache'))
            environment['PYTHONDONTWRITEBYTECODE'] = '1'
            try:
                # Only the local checkpoint path is configured here. All recognition
                # functions and parameters are supplied by the unchanged demo module.
                launch = (
                    'import sys\nfrom pathlib import Path\nimport demo\n'
                    'fallback = Path(sys.argv[1])\n'
                    'if not demo.WEIGHTS.is_file() and fallback.is_file():\n'
                    '    demo.WEIGHTS = fallback\n'
                    'demo.main(view_commands=sys.stdin)\n')
                fallback = self.root / 'weights/gesture_cnn_120f_7class.pt'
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
                    if isinstance(control, dict) and control.get('event') == 'view':
                        mode = control.get('mode')
                        if isinstance(mode, str) and mode in {'normal', 'mini'}:
                            self._state.update(view=mode, view_pending=False, view_error=control.get('error') or '')
                        continue
                    event = re.match(r'^EVENT(?: #\d+)?: (.+?)(?: \||$)', text)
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
                                       message='Stopped' if code == 0 else 'Demo stopped. Check terminal output.', view='normal', view_pending=False, view_error='')
                    self._process = None
        finally:
            process.stdout.close()

    def stop(self):
        with self._lock:
            process = self._process
            self._process = None
            self._state.update(status='stopped', message='Stopped', last_event=None, last_action=None, view='normal', view_pending=False, view_error='')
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

PAGE_HTML = r'''
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="api-token" content="{{ api_token }}">
  <title>Gesture Controller</title>
  <link rel="icon" href="data:,">
  <link rel="stylesheet" href="{{ url_for('static', filename='style.css') }}">
  <script src="{{ url_for('static', filename='app.js') }}" defer></script>
</head>
<body>
  <main>
    <h1>Gesture Controller</h1>
    <div class="controls">
      <label><input type="checkbox" id="global-toggle" disabled> Enable control</label>
      <span id="status-text" role="status">Disabled</span>
    </div>
    <p id="connection-error" class="error" role="alert" hidden></p>

    <section aria-labelledby="camera-title">
      <h2 id="camera-title">Camera</h2>
      <div class="controls">
        <button id="camera-start" type="button" disabled>Start camera</button>
        <button id="camera-stop" type="button" disabled>Stop camera</button>
        <button id="camera-view" type="button" disabled>Mini view</button>
        <span id="camera-status" role="status">Stopped</span>
      </div>
      <p id="camera-event" hidden></p>
    </section>

    <section aria-labelledby="mappings-title">
      <div class="section-heading">
        <h2 id="mappings-title">Mappings</h2>
        <span id="save-status" role="status">Loading...</span>
      </div>
      <div class="controls">
        <label>Profile <select id="profile-select" disabled><option value="1">Profile 1</option><option value="2">Profile 2</option><option value="3">Profile 3</option></select></label>
      </div>
      <div class="table-scroll">
        <table class="mapping-table">
          <thead>
            <tr><th scope="col">Signal</th><th scope="col">Action</th><th scope="col">Enabled</th><th scope="col">Delete</th></tr>
          </thead>
          <tbody id="mapping-rows"></tbody>
        </table>
      </div>
      <p><button id="add-mapping" type="button" disabled>Add mapping</button></p>
      <p id="config-error" class="error" role="alert" hidden></p>
    </section>

    <section aria-labelledby="test-title">
      <h2 id="test-title">Test</h2>
      <div class="controls" role="group" aria-label="Test mode">
        <label><input type="radio" name="test-mode" value="preview" checked> Preview</label>
        <label><input type="radio" name="test-mode" value="execute"> Execute</label>
      </div>
      <form id="test-form">
        <input id="test-gesture" aria-label="Gesture string" placeholder="Gesture string" list="signal-options" maxlength="100" autocomplete="off" required>
        <label>Delay <input id="test-delay" type="number" min="0" max="30" step="0.5" value="3" aria-label="Delay in seconds" required> s</label>
        <button id="test-button" type="submit" disabled>Launch</button>
      </form>
      <p id="test-result" role="status" hidden></p>
    </section>

    <section aria-labelledby="activity-title">
      <h2 id="activity-title">Activity</h2>
      <div class="table-scroll activity-scroll">
        <table class="activity-table">
          <thead><tr><th scope="col">Time</th><th scope="col">Signal</th><th scope="col">Action</th><th scope="col">Status</th></tr></thead>
          <tbody id="activity-rows"><tr><td colspan="4">No activity</td></tr></tbody>
        </table>
      </div>
    </section>
  </main>
  <datalist id="signal-options"></datalist>
  <datalist id="key-options"><option value="left"><option value="right"><option value="up"><option value="down"><option value="space"><option value="enter"><option value="esc"><option value="tab"><option value="backspace"><option value="command"><option value="f1"></datalist>
</body>
</html>
'''

PAGE_CSS = r'''
body {
  margin: 20px;
  font-family: Arial, sans-serif;
  font-size: 16px;
  color: #000;
  background: #fff;
}

main { max-width: 960px; }
h1 { font-size: 24px; }
h2 { margin: 0; font-size: 18px; }
section { margin-top: 24px; }

button, input, select {
  box-sizing: border-box;
  font: inherit;
}

button, select, input:not([type="checkbox"]):not([type="radio"]) {
  padding: 3px 5px;
}

.controls, .settings, #test-form, .action-fields, .section-heading {
  display: flex;
  align-items: center;
  gap: 12px;
}

.controls, .settings, #test-form { flex-wrap: wrap; }
.controls, .section-heading { margin-bottom: 10px; }
.section-heading { justify-content: space-between; }
.settings label, #test-form label { white-space: nowrap; }
#test-gesture { width: 280px; max-width: 100%; }
#test-delay { width: 70px; }
.table-scroll { overflow-x: auto; }

table {
  width: 100%;
  border-collapse: collapse;
  text-align: left;
}

th, td {
  padding: 6px;
  border: 1px solid #999;
}

.mapping-table { min-width: 680px; }
.signal { width: 100%; min-width: 150px; }
.action-fields { gap: 6px; }
.action-type { width: 165px; }
.action-parameter { width: 150px; }
.activity-scroll { max-height: 260px; }
.activity-table { min-width: 520px; }
#test-result > span + span { margin-left: 8px; }
.error { color: #b00020; }
[aria-invalid="true"] { outline: 1px solid #b00020; }
[hidden] { display: none !important; }'''

PAGE_JS = r'''
"use strict";

const $ = (id) => document.getElementById(id);
let token = document.querySelector('meta[name="api-token"]').content;
let reconnectPromise = null, sessionGeneration = 0;
const actionNames = {key: "Key press", hotkey: "Shortcut", click: "Mouse click", double_click: "Double click", scroll: "Scroll up/down", hscroll: "Scroll left/right"};
const defaults = {key: "left", hotkey: ["command", "c"], click: "left", double_click: "left", scroll: 3, hscroll: 3};
const modelSignals = ["No Gesture", "Swipe Left", "Swipe Right", "Open Twice", "Grab", "Swipe Up", "Swipe Down"];
const statusNames = {preview: "Preview", executed: "Executed", disabled: "Disabled", mapping_disabled: "Mapping off", no_mapping: "No mapping", error: "Error", failsafe: "Fail-safe", scheduled: "Scheduled", cancelled: "Cancelled"};
let committed = null, draft = null, etag = null, writeChain = Promise.resolve();
let saveTimer = null, editVersion = 0, lastEventId = -1, conflicted = false;
let pendingTest = null, countdownTimer = null, lastTestResultId = 0, testBusy = false;
let cameraBusy = false;
let viewBusy = false;
let profileBusy = false;
let cameraRequestError = "";

function renderCamera(state) {
  const active = ["starting", "running"].includes(state.status);
  $("camera-start").disabled = cameraBusy || active;
  $("camera-stop").disabled = cameraBusy || state.status === "stopped";
  $("camera-view").disabled = cameraBusy || viewBusy || !!state.view_pending || state.status !== "running";
  $("camera-view").textContent = state.view === "mini" ? "Normal view" : "Mini view";
  $("camera-view").dataset.mode = state.view || "normal";
  $("camera-status").textContent = cameraRequestError || state.view_error || state.message;
  $("camera-status").classList.toggle("error", !!cameraRequestError || !!state.view_error || state.status === "error");
  $("camera-event").hidden = !state.last_event;
  $("camera-event").textContent = state.last_event ? `${state.last_event} — ${state.last_action.message}` : "";
}

async function controlCamera(start) {
  cameraBusy = true;
  cameraRequestError = "";
  $("camera-start").disabled = $("camera-stop").disabled = $("camera-view").disabled = true;
  try {
    const options = start ? {method: "POST", body: JSON.stringify({})} : {method: "DELETE"};
    const {data} = await api("/api/camera", options);
    cameraBusy = false;
    renderCamera(data);
  } catch (error) {
    cameraBusy = false;
    cameraRequestError = error.message;
    $("camera-start").disabled = false;
    $("camera-stop").disabled = false;
    $("camera-status").textContent = error.message;
    $("camera-status").classList.add("error");
  }
}

$("camera-view").addEventListener("click", async () => {
  if (viewBusy) return;
  viewBusy = true;
  cameraRequestError = "";
  $("camera-view").disabled = true;
  try {
    const mode = $("camera-view").dataset.mode === "mini" ? "normal" : "mini";
    const {data} = await api("/api/camera/view", {method: "POST", body: JSON.stringify({mode})});
    viewBusy = false;
    renderCamera(data);
  } catch (error) {
    cameraRequestError = error.message;
    $("camera-status").textContent = error.message;
    $("camera-status").classList.add("error");
  } finally {viewBusy = false;}
});

$("camera-start").addEventListener("click", () => controlCamera(true));
$("camera-stop").addEventListener("click", () => controlCamera(false));

function element(tag, className, content) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (content !== undefined) node.textContent = content;
  return node;
}

function sessionChangedError() {
  const error = new Error("Server restarted. Please try again.");
  error.code = "server_restarted";
  return error;
}

async function reconnectSession() {
  if (reconnectPromise) return reconnectPromise;
  reconnectPromise = (async () => {
    // The same-origin page supplies a fresh token; origin and token checks stay enabled.
    const page = await fetch("/", {cache: "no-store"});
    if (!page.ok) throw new Error("Could not reconnect. Reload the page.");
    const html = new DOMParser().parseFromString(await page.text(), "text/html");
    const freshToken = html.querySelector('meta[name="api-token"]')?.content;
    if (!freshToken || freshToken === token) throw new Error("Could not reconnect. Reload the page.");
    const response = await fetch("/api/config", {cache: "no-store", headers: {"X-API-Token": freshToken}});
    if (!response.ok) throw new Error("Could not reconnect. Reload the page.");
    const config = await response.json();
    const localEdits = committed && draft && JSON.stringify({...draft, enabled: committed.enabled}) !== JSON.stringify(committed);
    clearTimeout(saveTimer);
    token = freshToken;
    sessionGeneration += 1;
    committed = config;
    etag = response.headers.get("ETag");
    conflicted = false;
    lastEventId = -1;
    lastTestResultId = 0;
    setPendingTest(null);
    $("test-result").hidden = true;
    cameraRequestError = "";
    if (localEdits) {
      draft.enabled = config.enabled;
      setEnabled(config.enabled);
      saveState("Unsaved");
    } else {
      draft = structuredClone(config);
      renderConfig();
      configError(null);
      saveState("Saved");
    }
  })();
  try {await reconnectPromise;} finally {reconnectPromise = null;}
}

async function api(path, options = {}, retry = true) {
  if (reconnectPromise) await reconnectPromise;
  const generation = sessionGeneration;
  const requestToken = token;
  const readOnly = !options.method || options.method.toUpperCase() === "GET";
  const response = await fetch(path, {cache: "no-store", ...options, headers: {
    "X-API-Token": token, ...(options.body ? {"Content-Type": "application/json"} : {}), ...options.headers
  }});
  const data = await response.json();
  if (response.status === 403 && data.code === "invalid_token" && retry) {
    if (requestToken === token) await reconnectSession();
    else if (reconnectPromise) await reconnectPromise;
    // Never replay an action or configuration write across server sessions.
    if (readOnly) return api(path, options, false);
    throw sessionChangedError();
  }
  if (generation !== sessionGeneration) {
    if (readOnly && retry) return api(path, options, false);
    throw sessionChangedError();
  }
  if (!response.ok) {
    const error = new Error(data.error || "Request failed.");
    error.field = data.field;
    error.status = response.status;
    error.code = data.code;
    throw error;
  }
  return {data, etag: response.headers.get("ETag")};
}

function queueWrite(operation) {
  const generation = sessionGeneration;
  const job = writeChain.then(() => {
    if (generation !== sessionGeneration) throw sessionChangedError();
    return operation();
  });
  writeChain = job.catch(() => {});
  return job;
}

function saveState(text, failed = false) {
  $("save-status").textContent = text;
  $("save-status").classList.toggle("error", failed);
}

function configError(error) {
  document.querySelectorAll('[aria-invalid="true"]').forEach((node) => node.removeAttribute("aria-invalid"));
  $("config-error").hidden = !error;
  $("config-error").textContent = error?.message || "";
  if (!error) return;
  saveState("Not saved", true);
  const match = /^mappings\.(\d+)\.(signal|action|enabled)/.exec(error.field || "");
  const row = match ? $("mapping-rows").children[Number(match[1])] : null;
  const control = row ? row.querySelector(match[2] === "signal" ? ".signal" : match[2] === "enabled" ? ".mapping-enabled" : ".action-parameter") :
    null;
  control?.setAttribute("aria-invalid", "true");
  if (error.status === 409) conflicted = true;
}

function setEnabled(enabled) {
  $("global-toggle").checked = enabled;
  $("status-text").textContent = enabled ? "Active" : "Disabled";
}

function updateSignals() {
  const signals = new Set([...modelSignals, ...draft.mappings.map((row) => row.signal.trim()).filter(Boolean)]);
  $("signal-options").replaceChildren(...[...signals].map((value) => {
    const option = element("option"); option.value = value; return option;
  }));
  $("add-mapping").disabled = draft.mappings.length >= 100;
}

function changed() {
  editVersion += 1;
  clearTimeout(saveTimer);
  saveState("Unsaved");
  updateSignals();
  saveTimer = setTimeout(() => saveDraft().catch(configError), 500);
}

async function persist(config) {
  if (conflicted) throw new Error("Configuration changed elsewhere. Reload to continue.");
  const response = await api("/api/config", {method: "PUT", headers: {"If-Match": etag}, body: JSON.stringify(config)});
  committed = response.data;
  etag = response.etag;
  setEnabled(committed.enabled);
  return committed;
}

function saveDraft() {
  clearTimeout(saveTimer);
  return queueWrite(async () => {
    const snapshot = structuredClone(draft);
    snapshot.enabled = committed.enabled;
    if (JSON.stringify(snapshot) === JSON.stringify(committed)) {configError(null); saveState("Saved"); return;}
    const version = editVersion;
    saveState("Saving…");
    await persist(snapshot);
    if (version === editVersion) {configError(null); saveState("Saved");}
  });
}

function renderRows() {
  $("mapping-rows").replaceChildren();
  draft.mappings.forEach((mapping, index) => {
    const tr = element("tr");
    const signalCell = element("td");
    const signal = element("input", "signal");
    signal.type = "text"; signal.value = mapping.signal; signal.maxLength = 100;
    signal.placeholder = "Gesture string"; signal.setAttribute("aria-label", `Signal ${index + 1}`);
    signal.autocomplete = "off";
    signal.addEventListener("input", () => {mapping.signal = signal.value; changed();});
    signalCell.append(signal);
    const actionCell = element("td");
    const fields = element("div", "action-fields");
    const type = element("select", "action-type");
    type.setAttribute("aria-label", `Action type ${index + 1}`);
    for (const [value, label] of Object.entries(actionNames)) {const option = element("option", "", label); option.value = value; type.append(option);}
    type.value = mapping.action.type;
    function parameterControl() {
      const isMouse = ["click", "double_click"].includes(mapping.action.type);
      const parameter = element(isMouse ? "select" : "input", "action-parameter");
      parameter.setAttribute("aria-label", `Action value ${index + 1}`);
      if (isMouse) {
        for (const value of ["left", "right", "middle"]) {const option = element("option", "", value[0].toUpperCase() + value.slice(1)); option.value = value; parameter.append(option);}
      } else if (["scroll", "hscroll"].includes(mapping.action.type)) {
        parameter.type = "number"; parameter.min = -100; parameter.max = 100; parameter.step = 1;
        parameter.title = mapping.action.type === "hscroll" ? "Positive: right. Negative: left." : "Positive: up. Negative: down.";
      } else {
        parameter.type = "text"; parameter.autocomplete = "off"; parameter.maxLength = 80;
        parameter.placeholder = mapping.action.type === "hotkey" ? "command+c" : "up + 3000";
        if (mapping.action.type === "key") parameter.title = "Optional hold duration in milliseconds, e.g. up + 3000.";
        if (mapping.action.type === "key") parameter.setAttribute("list", "key-options");
      }
      parameter.value = Array.isArray(mapping.action.value) ? mapping.action.value.join("+") : mapping.action.value;
      parameter.addEventListener(isMouse ? "change" : "input", () => {
        mapping.action.value = mapping.action.type === "hotkey" ? parameter.value.split("+").map((part) => part.trim()) :
          ["scroll", "hscroll"].includes(mapping.action.type) ? (parameter.value === "" ? null : Number(parameter.value)) : parameter.value;
        changed();
      });
      return parameter;
    }
    type.addEventListener("change", () => {
      mapping.action = {type: type.value, value: structuredClone(defaults[type.value])};
      fields.lastElementChild.replaceWith(parameterControl()); changed();
    });
    fields.append(type, parameterControl()); actionCell.append(fields);
    const enabledCell = element("td");
    const enabled = element("input", "mapping-enabled"); enabled.type = "checkbox"; enabled.checked = mapping.enabled;
    enabled.setAttribute("aria-label", `Enable mapping ${index + 1}`);
    enabled.addEventListener("change", () => {mapping.enabled = enabled.checked; changed();});
    enabledCell.append(enabled);
    const deleteCell = element("td");
    const remove = element("button", "", "Delete"); remove.type = "button";
    remove.setAttribute("aria-label", `Delete mapping ${index + 1}`);
    remove.addEventListener("click", () => {draft.mappings.splice(index, 1); renderRows(); changed();});
    deleteCell.append(remove); tr.append(signalCell, actionCell, enabledCell, deleteCell); $("mapping-rows").append(tr);
  });
  updateSignals();
}

function statusLabel(status) {return element("span", "", statusNames[status] || status);}

function renderTestResult(data) {
  const result = $("test-result");
  result.classList.toggle("error", ["error", "failsafe"].includes(data.status));
  result.replaceChildren(statusLabel(data.status), element("span", "", data.action || data.message));
  const detail = data.blocked_reason || (data.action && !["preview", "executed"].includes(data.status) ? data.message : "");
  if (detail) result.append(element("span", "result-detail", detail));
  result.hidden = false;
  if (data.id) lastTestResultId = Math.max(lastTestResultId, data.id);
}

function renderCountdown() {
  if (!pendingTest) return;
  const seconds = Math.max(0, Math.ceil((Date.parse(pendingTest.scheduled_for) - Date.now()) / 1000));
  const text = seconds ? `Launch in ${seconds} s` : "Launching…";
  const detail = $("test-result").querySelector(".result-detail");
  if (detail && detail.textContent !== text) detail.textContent = text;
}

function setPendingTest(pending) {
  const changed = pending?.test_id !== pendingTest?.test_id;
  pendingTest = pending;
  $("test-button").type = pending ? "button" : "submit";
  $("test-button").replaceChildren(document.createTextNode(pending ? "Cancel" : "Launch"));
  $("test-button").disabled = testBusy || profileBusy;
  $("test-gesture").disabled = $("test-delay").disabled = !!pending;
  document.querySelectorAll('input[name="test-mode"]').forEach((input) => {input.disabled = !!pending;});
  if (pending && changed) {
    $("test-gesture").value = pending.gesture;
    $("test-delay").value = pending.delay_ms / 1000;
    document.querySelectorAll('input[name="test-mode"]').forEach((input) => {
      input.checked = input.value === (pending.execute ? "execute" : "preview");
    });
    clearInterval(countdownTimer);
    $("test-result").classList.remove("error");
    $("test-result").replaceChildren(statusLabel("scheduled"), element("span", "", pending.action || pending.gesture), element("span", "result-detail"));
    $("test-result").hidden = false;
    renderCountdown();
    countdownTimer = setInterval(renderCountdown, 250);
  } else if (!pending) {
    clearInterval(countdownTimer); countdownTimer = null;
  }
}

function syncTestState(data) {
  // An older activity response must not clear a launch just acknowledged by POST.
  if (pendingTest && (data.events[0]?.id || 0) < pendingTest.id) return;
  if (data.pending_test) {
    setPendingTest(data.pending_test);
  } else {
    setPendingTest(null);
    if (data.test_result && data.test_result.id > lastTestResultId) renderTestResult(data.test_result);
  }
}

function renderActivity(events) {
  const latest = events[0]?.id || 0;
  if (latest === lastEventId) return;
  lastEventId = latest;
  if (!events.length) {
    const row = element("tr");
    const cell = element("td", "", "No activity");
    cell.colSpan = 4;
    row.append(cell);
    $("activity-rows").replaceChildren(row);
    return;
  }
  $("activity-rows").replaceChildren(...events.map((event) => {
    const row = element("tr");
    const time = element("td", "", new Date(event.timestamp).toLocaleTimeString([], {hour12: false}));
    time.title = new Date(event.timestamp).toLocaleString();
    const status = element("td"); const label = statusLabel(event.status); label.title = event.message; status.append(label);
    row.append(time, element("td", "", event.gesture), element("td", "", event.action || "—"), status);
    return row;
  }));
}

async function refreshActivity() {
  try {
    const {data} = await api("/api/activity");
    renderActivity(data.events);
    syncTestState(data);
    if (data.camera) renderCamera(data.camera);
    $("connection-error").hidden = true;
    if (committed) {
      // Polling reflects emergency stops without writing an older enabled state back.
      if (data.revision >= Number(etag.replaceAll('"', '')) && !$("global-toggle").disabled) {
        if (!data.enabled) committed.enabled = false;
        setEnabled(data.enabled);
      }
      if (`"${data.revision}"` !== etag && !$("global-toggle").disabled && $("save-status").textContent === "Saved") {
        await queueWrite(async () => {
          if ($("save-status").textContent !== "Saved") return;
          const version = editVersion;
          const latest = await api("/api/config");
          if (version !== editVersion || $("save-status").textContent !== "Saved") return;
          committed = latest.data; etag = latest.etag; draft = structuredClone(committed);
          renderConfig();
        });
      }
    }
  } catch (error) {
    $("connection-error").textContent = error.status === 403 ? error.message : "Connection lost. Check that the app is running.";
    $("connection-error").hidden = false;
    $("status-text").textContent = "Offline";
  }
}

function renderConfig() {
  $("profile-select").value = String(draft.active_profile || 1);
  setEnabled(committed.enabled);
  renderRows();
}

$("add-mapping").addEventListener("click", () => {
  draft.mappings.push({signal: "", action: {type: "key", value: "left"}, enabled: true});
  renderRows(); changed(); $("mapping-rows").lastElementChild.querySelector("input").focus();
});

$("profile-select").addEventListener("change", async () => {
  const profile = Number($("profile-select").value);
  const previous = committed.active_profile || 1;
  if (profile === previous) return;
  if (profileBusy || testBusy || $("global-toggle").disabled) {
    $("profile-select").value = String(previous);
    return;
  }
  profileBusy = true;
  $("profile-select").disabled = $("global-toggle").disabled = $("test-button").disabled = true;
  $("add-mapping").disabled = true;
  $("mapping-rows").querySelectorAll("input, select, button").forEach((control) => {control.disabled = true;});
  try {
    await saveDraft();
    await queueWrite(async () => {
      const response = await api("/api/profile", {method: "POST", headers: {"If-Match": etag},
        body: JSON.stringify({profile})});
      committed = response.data;
      etag = response.etag;
      draft = structuredClone(committed);
      renderConfig();
      $("test-result").hidden = true;
      configError(null);
      saveState("Saved");
    });
    await refreshActivity();
  } catch (error) {
    $("profile-select").value = String(committed.active_profile || previous);
    configError(error);
  } finally {
    profileBusy = false;
    $("profile-select").disabled = $("global-toggle").disabled = false;
    $("test-button").disabled = testBusy || profileBusy;
    $("mapping-rows").querySelectorAll("input, select, button").forEach((control) => {control.disabled = false;});
    updateSignals();
  }
});

$("global-toggle").addEventListener("change", async () => {
  const enabled = $("global-toggle").checked;
  $("global-toggle").disabled = true;
  try {
    if (enabled) await saveDraft();
    await queueWrite(async () => {
      // OFF must work even when an unfinished row is invalid.
      if (!enabled) {
        const latest = await api("/api/config"); committed = latest.data; etag = latest.etag; conflicted = false;
      }
      await persist({...committed, enabled});
    });
  } catch (error) {configError(error); setEnabled(committed.enabled);}
  finally {$("global-toggle").disabled = false;}
});

$("test-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const gesture = $("test-gesture").value.trim();
  if (!gesture || pendingTest || testBusy || profileBusy) return;
  const delayMs = Math.round(Number($("test-delay").value) * 1000);
  const execute = document.querySelector('input[name="test-mode"]:checked').value === "execute";
  testBusy = true;
  $("test-button").disabled = true;
  try {
    await saveDraft();
    const {data} = await api("/api/test", {method: "POST", body: JSON.stringify({gesture, execute, delay_ms: delayMs})});
    if (data.status === "scheduled") setPendingTest(data);
    else renderTestResult(data);
    if (!data.controller_enabled) {committed.enabled = false; setEnabled(false);}
    await refreshActivity();
  } catch (error) {
    if ((error.field && error.field !== "delay_ms") || error.status === 409) configError(error);
    $("test-result").classList.add("error"); $("test-result").textContent = error.message; $("test-result").hidden = false;
  } finally {testBusy = false; $("test-button").disabled = false;}
});

$("test-button").addEventListener("click", async (event) => {
  if (!pendingTest || testBusy || profileBusy) return;
  event.preventDefault();
  testBusy = true; $("test-button").disabled = true;
  try {
    const {data} = await api("/api/test", {method: "DELETE"});
    setPendingTest(null);
    if (data.status !== "idle") renderTestResult(data);
    await refreshActivity();
  } catch (error) {
    $("connection-error").textContent = `Could not cancel: ${error.message}`;
    $("connection-error").hidden = false;
  } finally {testBusy = false; $("test-button").disabled = false;}
});

window.addEventListener("beforeunload", (event) => {
  if (["Unsaved", "Saving…", "Not saved"].includes($("save-status").textContent)) {event.preventDefault(); event.returnValue = "";}
});

async function start() {
  try {
    const response = await api("/api/config");
    committed = response.data; draft = structuredClone(committed); etag = response.etag;
    renderConfig(); saveState("Saved");
    for (const id of ["global-toggle", "add-mapping", "test-button", "profile-select"]) $(id).disabled = false;
    await refreshActivity();
    const poll = async () => {await refreshActivity(); setTimeout(poll, 1000);};
    setTimeout(poll, 1000);
  } catch (error) {
    $("connection-error").textContent = error.message; $("connection-error").hidden = false; saveState("Unavailable", true);
  }
}
start();
'''


import argparse
import hmac
import os
from pathlib import Path
import secrets
import tempfile
from flask import Flask, jsonify, render_template_string, request, Response, abort
from werkzeug.exceptions import HTTPException
BASE_DIR = Path(__file__).resolve().parent

def create_app(config_path=None, controller=None, token=None, port=5050):
    app = Flask(__name__, static_folder=None)
    app.config.update(MAX_CONTENT_LENGTH=64 * 1024)
    manager = MappingManager(config_path or BASE_DIR / 'mapping_config.json')
    handler = GestureHandler(manager, controller or ActionController())
    api_token = token or secrets.token_urlsafe(32)
    authority = f'127.0.0.1:{port}'
    origin = f'http://{authority}'
    camera = CameraController(BASE_DIR, handler.handle_gesture)
    app.extensions.update(mapping_manager=manager, gesture_handler=handler, api_token=api_token, camera_controller=camera)

    @app.before_request
    def protect_local_api():
        if request.host != authority:
            return (jsonify(error="Use the app's 127.0.0.1 address."), 403)
        if request.headers.get('Origin') not in (None, origin):
            return (jsonify(error='Cross-origin requests are not allowed.'), 403)
        if request.headers.get('Sec-Fetch-Site') not in (None, 'same-origin', 'none'):
            return (jsonify(error='Cross-site requests are not allowed.'), 403)
        if request.path.startswith('/api/'):
            supplied = request.headers.get('X-API-Token', '')
            if not hmac.compare_digest(supplied.encode(), api_token.encode()):
                return (jsonify(error='Invalid API token. Reload the page after restarting the server.', code='invalid_token'), 403)

    @app.after_request
    def security_headers(response):
        response.headers.update({'Cache-Control': 'no-store', 'Content-Security-Policy': "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'", 'X-Content-Type-Options': 'nosniff', 'X-Frame-Options': 'DENY', 'Referrer-Policy': 'no-referrer', 'Cross-Origin-Resource-Policy': 'same-origin'})
        return response

    @app.errorhandler(ValidationError)
    def invalid(error):
        return (jsonify(error=str(error), field=error.field), 400)

    @app.errorhandler(HTTPException)
    def http_error(error):
        return (jsonify(error=error.description), error.code)

    @app.errorhandler(OSError)
    def storage_error(error):
        app.logger.error('Local storage error: %s', error)
        return (jsonify(error='Could not save configuration. Check folder permissions and free space.'), 500)

    @app.get('/')
    def index():
        return render_template_string(PAGE_HTML, api_token=api_token)

    @app.get('/static/<path:filename>', endpoint='static')
    def embedded_asset(filename):
        assets = {'app.js': (PAGE_JS, 'text/javascript'), 'style.css': (PAGE_CSS, 'text/css')}
        if filename not in assets:
            abort(404)
        body, mime = assets[filename]
        return Response(body, mimetype=mime)

    def config_response(config):
        response = jsonify(config)
        response.set_etag(str(manager.revision))
        return response

    @app.get('/api/config')
    def get_config():
        with manager.lock:
            return config_response(manager.snapshot())

    @app.put('/api/config')
    def put_config():
        data = request.get_json()
        with manager.lock:
            if not request.headers.get('If-Match'):
                return (jsonify(error='Read /api/config first and send its ETag as If-Match.'), 428)
            if not request.if_match.contains(str(manager.revision)):
                return (jsonify(error='Configuration changed elsewhere. Reload to continue.'), 409)
            updated = manager.update(data)
            if not updated['enabled']:
                handler.cancel_test()
                handler.stop_actions()
            return config_response(updated)

    @app.post('/api/profile')
    def switch_profile():
        data = request.get_json()
        if not isinstance(data, dict) or set(data) != {'profile'}:
            raise ValidationError('Send the profile number, e.g. {"profile": 2}.')
        with manager.lock:
            if not request.headers.get('If-Match'):
                return jsonify(error='Read /api/config first and send its ETag as If-Match.'), 428
            if not request.if_match.contains(str(manager.revision)):
                return jsonify(error='Configuration changed elsewhere. Reload to continue.'), 409
            previous = manager.snapshot()['active_profile']
            updated = manager.switch_profile(data['profile'])
            if updated['active_profile'] != previous:
                handler.cancel_test()
                handler.stop_actions()
            return config_response(manager.snapshot())

    def gesture_request(test=False):
        data = request.get_json()
        allowed = {'gesture', 'execute', 'delay_ms'} if test else {'gesture'}
        if not isinstance(data, dict) or 'gesture' not in data or data.keys() - allowed:
            raise ValidationError('Send a JSON object containing a gesture string.')
        execute = data.get('execute', False) if test else True
        if test:
            result = handler.launch_test(data['gesture'], execute, data.get('delay_ms', 0))
            return (jsonify(result), 202 if result['status'] == 'scheduled' else 200)
        return jsonify(handler.handle_gesture(data['gesture'], execute=execute))

    @app.post('/api/gesture')
    def receive_gesture():
        return gesture_request()

    @app.post('/api/test')
    def test_gesture():
        return gesture_request(test=True)

    @app.delete('/api/test')
    def cancel_test():
        return jsonify(handler.cancel_test())

    @app.get('/api/activity')
    def activity():
        return jsonify({**handler.activity(), 'camera': camera.snapshot()})

    @app.get('/api/camera')
    def camera_status():
        return jsonify(camera.snapshot())

    @app.post('/api/camera')
    def start_camera():
        data = request.get_json()
        if data != {}:
            raise ValidationError('Send an empty JSON object to start the demo.')
        return (jsonify(camera.start()), 202)

    @app.post('/api/camera/view')
    def camera_view():
        data = request.get_json()
        if not isinstance(data, dict) or set(data) != {'mode'}:
            raise ValidationError('Send a camera view mode.')
        return jsonify(camera.set_view(data['mode'])), 202

    @app.delete('/api/camera')
    def stop_camera():
        state = camera.stop()
        handler.stop_actions()
        return jsonify(state)
    return app

def write_token(path, token):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix='.token-', delete=False) as handle:
        temp_path = Path(handle.name)
        try:
            os.fchmod(handle.fileno(), 384)
            handle.write(token + '\n')
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

def main():
    parser = argparse.ArgumentParser(description='Gesture Controller (localhost only)')
    parser.add_argument('--port', type=int, default=5050)
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Choose a port between 1024 and 65535.')
    import fcntl
    with (BASE_DIR / '.server.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, 'Gesture Controller is already running from this folder.\n')
        try:
            app = create_app(port=args.port)
        except (OSError, ValueError) as exc:
            parser.exit(1, f'Cannot start: {exc}\n')
        from werkzeug.serving import make_server
        server = make_server('127.0.0.1', args.port, app, threaded=True)
        token_path = BASE_DIR / '.api-token'
        try:
            write_token(token_path, app.extensions['api_token'])
            print(f'Gesture Controller: http://127.0.0.1:{args.port}', flush=True)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            app.extensions['camera_controller'].stop()
            app.extensions['gesture_handler'].cancel_test()
            app.extensions['gesture_handler'].stop_actions()
            app.extensions['mapping_manager'].emergency_disable()
            server.server_close()
            token_path.unlink(missing_ok=True)
if __name__ == '__main__':
    main()
