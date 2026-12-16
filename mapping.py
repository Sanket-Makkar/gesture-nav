# Load the tools used by this app.
import argparse
import hmac
import json
import os
import re
import secrets
import string
import subprocess
import sys
import tempfile
import time
from collections import deque
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import Condition, RLock, Thread, Timer

from flask import Flask, g, jsonify, render_template_string, request
from werkzeug.exceptions import HTTPException


# Keep the input error and the field that caused it.
class ValidationError(ValueError):

    def __init__(self, message, field=''):
        super().__init__(message)
        self.field = field

class ActionError(RuntimeError):
    pass

class FailSafeTriggered(ActionError):
    pass


# List the keys and actions we allow.
KEYS = (
    set(string.ascii_lowercase + string.digits + "`-=[]\\;',./")
    | {'left', 'right', 'up', 'down', 'enter', 'space', 'tab', 'esc',
       'backspace', 'delete', 'home', 'end', 'pageup', 'pagedown',
       'command', 'shift', 'ctrl', 'alt', 'capslock'}
    | {f'f{i}' for i in range(1, 21)}
)
MODIFIERS = {'command', 'shift', 'ctrl', 'alt'}
ALIASES = {'cmd': 'command', 'option': 'alt', 'control': 'ctrl', 'return': 'enter', 'escape': 'esc', 'spacebar': 'space'}
ACTION_TYPES = {'key', 'hotkey', 'click', 'double_click', 'scroll', 'hscroll'}

# Check and clean one key name.
def normalize_key(value, field):
    if not isinstance(value, str):
        raise ValidationError('Enter a keyboard key.', field)
    key = value.strip().lower()
    key = ALIASES.get(key, key)
    if key not in KEYS:
        raise ValidationError(f'Unsupported key: {value!r}.', field)
    return key

# Read a key and its hold time.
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

# Check the parts of one action.
def validate_action(action, field='action'):
    if not isinstance(action, dict) or set(action) != {'type', 'value'}:
        raise ValidationError('An action needs a type and value.', field)
    kind, value = action['type'], action['value']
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
        if len(set(value)) != len(value) or value[-1] in MODIFIERS or any(key not in MODIFIERS for key in value[:-1]):
            raise ValidationError('Use modifiers followed by one key, e.g. command+c.', value_field)
    elif kind in {'click', 'double_click'}:
        if not isinstance(value, str) or value not in {'left', 'right', 'middle'}:
            raise ValidationError('Choose left, right, or middle.', value_field)
    elif type(value) is not int or value == 0 or (not -100 <= value <= 100):
        raise ValidationError('Scroll must be a whole number from −100 to 100, excluding 0.', value_field)
    return {'type': kind, 'value': value}

# Make a short name for an action.
def describe_action(action):
    kind, value = action['type'], action['value']
    labels = {'key': 'Key press', 'hotkey': 'Shortcut', 'click': 'Click', 'double_click': 'Double click', 'scroll': 'Scroll', 'hscroll': 'Scroll'}
    if kind == 'key':
        key, duration = parse_key_press(value)
        value = key.title() if duration is None else f'{key.title()} ({duration} ms)'
    elif kind == 'hotkey':
        value = ' + '.join(key.title() for key in value)
    elif kind == 'scroll':
        value = f"{('Up' if value > 0 else 'Down')} {abs(value)}"
    elif kind == 'hscroll':
        value = f"{('Right' if value > 0 else 'Left')} {abs(value)}"
    else:
        value = value.title()
    return f'{labels[kind]} · {value}'

# Press keys, click, and scroll.
class ActionController:

    def __init__(self, backend=None, *, clock=time.monotonic):
        self._backend = backend
        self._clock = clock
        self._condition = Condition(RLock())
        self._held = {}
        self._worker = None
        self.on_error = None

    # Load the tool that controls the mouse and keys.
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

    # Run the action picked for this gesture.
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

    # Hold a key until its end time.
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

    # Lift a key even when the mouse is in a stop corner.
    def _key_up(self, backend, key):
        failsafe = backend.FAILSAFE
        try:
            backend.FAILSAFE = False
            backend.keyUp(key, _pause=False)
        finally:
            backend.FAILSAFE = failsafe

    # Lift one held key and remove it from the list.
    def _release_key_locked(self, key):
        try:
            self._key_up(self._backend, key)
        finally:
            self._held.pop(key, None)

    # Go through the held keys and lift each one.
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

    # Stop all key holds and report any error.
    def release_all(self):
        error = None
        with self._condition:
            try:
                self._release_all_locked()
            except Exception:
                error = ActionError('Could not release a held key. Controller disabled.')
        if error is not None and self.on_error is not None:
            self.on_error(error)

    # Lift keys on time and report errors outside the lock.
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
        if self.on_error is not None:
            self.on_error(error)

    # Run a shortcut while other keys stay held.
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
                    self._key_up(backend, key)

    # Move the page left or right.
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

# Use these rows when no settings file is saved.
DEFAULT_CONFIG = {
    'enabled': False,
    'mappings': [
        {'signal': 'Swipe Left', 'action': {'type': 'key', 'value': 'left'}, 'enabled': True},
        {'signal': 'Swipe Right', 'action': {'type': 'key', 'value': 'right'}, 'enabled': True},
        {'signal': 'Grab', 'action': {'type': 'click', 'value': 'left'}, 'enabled': True},
    ],
}

# Check the gesture name.
def validate_signal(value, field='gesture'):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 100:
        raise ValidationError('Enter a signal between 1 and 100 characters.', field)
    value = value.strip()
    if any((ord(char) < 32 or ord(char) == 127 for char in value)):
        raise ValidationError('Signals cannot contain control characters.', field)
    return value

# Find the row with this gesture name.
def find_mapping(mappings, gesture):
    for row in mappings:
        if row['signal'] == gesture:
            return row
    return None


# Check all rows and keep the clean settings.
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

# Keep three profiles and save them to a file.
class MappingManager:

    # Read saved profiles and start with control off.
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

    # Write new settings, then replace the old file.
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

    # Return a copy of the current settings.
    def snapshot(self):
        with self.lock:
            return deepcopy(self._config)

    # Save one profile and keep its new settings.
    def _save(self, config):
        self._write(config)
        self._profiles[config['active_profile'] - 1] = deepcopy(config['mappings'])
        self._config = config
        self.revision += 1
        return deepcopy(config)

    # Check and save edits to the current profile.
    def update(self, config):
        with self.lock:
            clean = validate_config(config)
            if 'active_profile' not in config:
                clean['active_profile'] = self._config['active_profile']
            if clean['active_profile'] != self._config['active_profile']:
                raise ValidationError('Switch profiles before editing their mappings.', 'active_profile')
            return self._save(clean)

    # Pick one of the three saved profiles.
    def switch_profile(self, profile):
        if type(profile) is not int or not 1 <= profile <= 3:
            raise ValidationError('Choose Profile 1, 2, or 3.', 'profile')
        with self.lock:
            if profile == self._config['active_profile']:
                return self.snapshot()
            clean = {'enabled': self._config['enabled'], 'active_profile': profile,
                     'mappings': deepcopy(self._profiles[profile - 1])}
            return self._save(clean)

    # Turn control off if a key or action fails.
    def emergency_disable(self):
        with self.lock:
            self._config['enabled'] = False
            self.revision += 1
            try:
                self._write(self._config)
            except OSError:
                pass


# Match gestures to actions and keep a list of results.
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

    # Turn control off and add the error to the list.
    def _background_error(self, error):
        with self.manager.lock:
            self.manager.emergency_disable()
            self.stop_actions()
            self._record({'gesture': 'Key hold', 'execute': True, 'matched': False,
                          'mapping': None, 'action': None, 'executed': False,
                          'controller_enabled': False,
                          'status': 'failsafe' if isinstance(error, FailSafeTriggered) else 'error',
                          'message': str(error)})

    # Find the mapping and run or preview its action.
    def handle_gesture(self, gesture: str, execute: bool=True):
        gesture = validate_signal(gesture)
        if type(execute) is not bool:
            raise ValidationError('Execute must be true or false.', 'execute')
        with self.manager.lock:
            config = self.manager.snapshot()
            mapping = find_mapping(config['mappings'], gesture)
            result = {'gesture': gesture, 'execute': execute, 'matched': mapping is not None,
                      'mapping': mapping, 'action': describe_action(mapping['action']) if mapping else None,
                      'executed': False, 'controller_enabled': config['enabled']}
            reason = None
            if not config['enabled']:
                reason = 'Controller disabled.'
            elif mapping and not mapping['enabled']:
                reason = 'Mapping disabled.'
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

    # Add one result to the activity list.
    def _record(self, result):
        self._sequence += 1
        result.update(id=self._sequence, timestamp=datetime.now(timezone.utc).isoformat())
        self._events.appendleft(deepcopy(result))
        return result

    # Run a test now or wait for the chosen delay.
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
            mapping = find_mapping(config['mappings'], gesture)
            self._test_sequence += 1
            pending = {
                'test_id': self._test_sequence, 'gesture': gesture, 'execute': execute,
                'status': 'scheduled', 'message': 'Scheduled.', 'executed': False,
                'matched': mapping is not None, 'mapping': mapping,
                'action': describe_action(mapping['action']) if mapping else None,
                'controller_enabled': config['enabled'], 'delay_ms': delay_ms,
                'scheduled_for': (
                    datetime.now(timezone.utc) + timedelta(milliseconds=delay_ms)
                ).isoformat(),
            }
            self._pending_test = self._record(pending)
            self._test_timer = Timer(delay_ms / 1000, self._run_test, args=(pending['test_id'],))
            self._test_timer.daemon = True
            self._test_timer.start()
            return deepcopy(pending)

    # Run the test when its wait time ends.
    def _run_test(self, test_id):
        with self.manager.lock:
            if not self._pending_test or self._pending_test['test_id'] != test_id:
                return
            pending = self._pending_test
            self._pending_test = self._test_timer = None
            result = self.handle_gesture(pending['gesture'], pending['execute'])
            result['test_id'] = test_id
            self._test_result = deepcopy(result)

    # Stop a test that is still waiting.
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

    # Return the latest actions and test state.
    def activity(self):
        with self.manager.lock:
            return {
                'events': deepcopy(list(self._events)),
                'enabled': self.manager.snapshot()['enabled'],
                'revision': self.manager.revision,
                'pending_test': deepcopy(self._pending_test),
                'test_result': deepcopy(self._test_result),
            }


# Start demo.py and read its gesture events.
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

    # Open the demo with its own model and camera code.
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

    # Ask the demo to use a small or normal window.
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

    # Read each demo line and use only its confirmed events.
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

    # Ask the demo to stop, then force it if needed.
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

# Find files next to this Python file.
BASE_DIR = Path(__file__).resolve().parent

# Set up the local web page and its API.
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

    # Allow only this local page with the right API key.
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

    # Tell the browser which page code it may run.
    @app.after_request
    def security_headers(response):
        nonce = f" 'nonce-{g.page_nonce}'" if hasattr(g, 'page_nonce') else ''
        policy = (
            f"default-src 'self'; script-src 'self'{nonce}; style-src 'self'{nonce}; "
            "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; "
            "base-uri 'none'; form-action 'self'"
        )
        response.headers.update({
            'Cache-Control': 'no-store',
            'Content-Security-Policy': policy,
            'X-Content-Type-Options': 'nosniff',
            'X-Frame-Options': 'DENY',
            'Referrer-Policy': 'no-referrer',
            'Cross-Origin-Resource-Policy': 'same-origin',
        })
        return response

    # Send simple error replies back to the page.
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

    # Read the HTML file and add its page keys.
    @app.get('/')
    def index():
        g.page_nonce = secrets.token_urlsafe(24)
        html = (BASE_DIR / 'index.html').read_text(encoding='utf-8')
        return render_template_string(html, api_token=api_token, page_nonce=g.page_nonce)

    # Send settings with a number that tracks each change.
    def config_response(config):
        response = jsonify(config)
        response.set_etag(str(manager.revision))
        return response

    @app.get('/api/config')
    def get_config():
        with manager.lock:
            return config_response(manager.snapshot())

    # Save edits only if the page has the latest settings.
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

    # Switch profiles and clear old key holds and tests.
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

    # Read a gesture or test request from the page.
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

    # Handle gestures, tests, and the activity list.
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

    # Let the page start, stop, and resize the camera.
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

# Save the local API key in a private file.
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

# Start one local server and clean up when it stops.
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
