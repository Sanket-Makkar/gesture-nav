import string
import sys
import time
from threading import Condition, RLock, Thread, Timer


# errors
class ValidationError(ValueError):
    def __init__(self, message, field=''):
        super().__init__(message)
        self.field = field
class ActionError(RuntimeError):
    pass
class FailSafeTriggered(ActionError):
    pass


KEYS = set(string.ascii_lowercase + string.digits + "`-=[]\\;',./")
KEYS.update({'left', 'right', 'up', 'down', 'enter', 'space', 'tab', 'esc',
             'backspace', 'delete', 'home', 'end', 'pageup', 'pagedown',
             'command', 'shift', 'ctrl', 'alt', 'capslock'})
KEYS.update(f'f{i}' for i in range(1, 21))
MODIFIERS = {'command', 'shift', 'ctrl', 'alt'}
ALIASES = {'cmd': 'command', 'option': 'alt', 'control': 'ctrl',
           'return': 'enter', 'escape': 'esc', 'spacebar': 'space'}
ACTION_TYPES = {'key', 'hotkey', 'click', 'double_click', 'scroll', 'hscroll'}


# check key name
def normalize_key(value, field):
    if not isinstance(value, str):
        raise ValidationError('Enter a keyboard key.', field)
    key = ALIASES.get(value.strip().lower(), value.strip().lower())
    if key not in KEYS:
        raise ValidationError(f'Unsupported key: {value!r}.', field)
    return key


# key with hold time
def parse_key_press(value, field='action.value'):
    if not isinstance(value, str):
        raise ValidationError('Enter a key, optionally followed by a duration, e.g. up + 3000.', field)
    parts=value.split('+')
    if len(parts) == 1:
        return normalize_key(parts[0], field), None
    if len(parts) != 2:
        raise ValidationError('Use a key followed by milliseconds, e.g. up + 3000.', field)

    key = normalize_key(parts[0], field)
    duration=parts[1].strip()
    digits = duration.lstrip('0')
    if not duration.isascii() or not duration.isdigit() or len(digits) > 5 or not 1 <= int(digits or '0') <= 30000:
        raise ValidationError('Hold duration must be a whole number from 1 to 30000 ms.', field)
    return key, int(digits)


# validate action inputs
def validate_action(action, field='action'):
    if not isinstance(action, dict) or set(action) != {'type', 'value'}:
        raise ValidationError('An action needs a type and value.', field)
    kind, value = action['type'], action['value']
    value_field = f'{field}.value'
    if not isinstance(kind, str) or kind not in ACTION_TYPES:
        raise ValidationError('Choose a supported action.', f'{field}.type')

    # check each action's input
    if kind == 'key':
        key, duration = parse_key_press(value, value_field)
        value = key if duration is None else f'{key} + {duration}'
    elif kind == 'hotkey':
        if not isinstance(value, list) or not 2 <= len(value) <= 5:
            raise ValidationError('Use a shortcut such as command+shift+s.', value_field)
        value = [normalize_key(key, value_field) for key in value]
        if len(set(value)) != len(value) or value[-1] in MODIFIERS or any(key not in MODIFIERS for key in value[:-1]):
            raise ValidationError('Use modifiers followed by one key, e.g. command+c.', value_field)
    elif kind in ('click', 'double_click'):
        if not isinstance(value, str) or value not in ('left', 'right', 'middle'):
            raise ValidationError('Choose left, right, or middle.', value_field)
    elif type(value) is not int or value == 0 or not -100 <= value <= 100:
        raise ValidationError('Scroll must be a whole number from −100 to 100, excluding 0.', value_field)

    return {'type': kind, 'value': value}


# make action text for the page
def describe_action(action):
    kind,value=action['type'], action['value']

    #choose how to show each action
    if kind == 'key':
        key, duration = parse_key_press(value)
        value = key.title() if duration is None else f'{key.title()} ({duration} ms)'
        name = 'Key press'
    elif kind == 'hotkey':
        value = ' + '.join(key.title() for key in value)
        name = 'Shortcut'
    elif kind in ('scroll', 'hscroll'):
        direction = ('Up' if value > 0 else 'Down') if kind == 'scroll' else ('Right' if value > 0 else 'Left')
        value = f'{direction} {abs(value)}'
        name = 'Scroll'
    else:
        name = 'Click' if kind == 'click' else 'Double click'
        value = value.title()

    return f'{name} · {value}'


# keyboard and mouse
class ActionController:

    def __init__(self, backend=None, *, clock=time.monotonic):
        self._backend = backend
        self._clock = clock
        self._condition = Condition(RLock())
        self._held = {}
        self._worker=None
        self.on_error=None

    # get keyboard mouse lib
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

    # run the mapped action
    def execute(self, action):
        action = validate_action(action)
        with self._condition:
            backend = self._get_backend()
            kind,value=action['type'],action['value']

            try:
                # what action to run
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



    # hold key for some ms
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


    #CLEANUP even if mouse in failsafe corner
    def _key_up(self, backend, key):
        failsafe = backend.FAILSAFE
        try:
            backend.FAILSAFE = False
            backend.keyUp(key, _pause=False)
        finally:
            backend.FAILSAFE = failsafe

    def _release_key_locked(self, key):
        try:
            self._key_up(self._backend, key)
        finally:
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

    # release keys when timer ends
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



    #shortcut when key is already down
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

    #mac horizontal scroll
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
