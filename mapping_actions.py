import string
import sys
import time
from threading import RLock, Timer


class ValidationError(ValueError):

    def __init__(self, message, field=''):
        super().__init__(message)
        self.field = field


class ActionError(RuntimeError):
    pass


class FailSafeTriggered(ActionError):
    pass


# accepted keys
KEYS = set(string.ascii_lowercase + string.digits + "`-=[]\\;',./")
KEYS.update({'left','right','up','down','enter','space','tab','esc','backspace',
             'delete','home','end','pageup','pagedown','command','ctrl','alt',
             'shift','capslock'})
KEYS.update('f' + str(i) for i in range(1,21))
MODS = {'command','ctrl','alt','shift'}
ALIASES = {'cmd':'command','option':'alt','control':'ctrl','return':'enter','escape':'esc'}


def key_name(value):
    if not isinstance(value,str):
        raise ValidationError('Enter a key')
    name=ALIASES.get(value.strip().lower(),value.strip().lower())
    if name not in KEYS:
        raise ValidationError('Unknown key: ' + name)
    return name


# key can also have a hold time e.g. up + 3000

def key_and_time(value):
    if not isinstance(value,str):
        raise ValidationError('Enter a key')
    parts=value.split('+')
    if len(parts)==1:
        return key_name(parts[0]), 0
    if len(parts)!=2 or not parts[1].strip().isdigit():
        raise ValidationError('Use key + milliseconds')
    duration=int(parts[1].strip())
    if not 1<=duration<=30000:
        raise ValidationError('Hold time must be 1 to 30000 ms')
    return key_name(parts[0]),duration


# check the action chosen in mapping

def check_action(action):
    if not isinstance(action,dict) or 'type' not in action or 'value' not in action:
        raise ValidationError('Choose an action')
    kind=action['type']
    value=action['value']

    if kind=='key':
        key,duration=key_and_time(value)
        value=key if not duration else f'{key} + {duration}'

    elif kind=='hotkey':
        if not isinstance(value,list) or not 2<=len(value)<=5:
            raise ValidationError('Shortcut should look like command+c')
        value=[key_name(k) for k in value]
        if any(k not in MODS for k in value[:-1]) or value[-1] in MODS:
            raise ValidationError('Put shortcut modifiers first')

    elif kind in ('click','double_click'):
        if value not in ('left','right','middle'):
            raise ValidationError('Choose left, right or middle click')

    elif kind in ('scroll','hscroll'):
        if type(value) is not int or value==0 or abs(value)>100:
            raise ValidationError('Scroll must be from -100 to 100, not 0')

    else:
        raise ValidationError('Unknown action type')
    return {'type':kind,'value':value}


# short description for test result

def describe_action(action):
    kind=action['type']
    value=action['value']
    if kind=='key':
        return 'Key: ' + str(value)
    if kind=='hotkey':
        return 'Shortcut: ' + ' + '.join(value)
    if kind=='scroll':
        return 'Scroll: ' + str(value)
    if kind=='hscroll':
        return 'Horizontal scroll: ' + str(value)
    return kind.replace('_',' ').title() + ': ' + str(value)


# keyboard and mouse commands
class ActionController:

    def __init__(self, backend=None):
        self.backend=backend
        self.lock=RLock()
        self.held={}  # key -> (timer, marker)
        self.on_error=None

    def get_backend(self):
        if self.backend is None:
            try:
                import pyautogui
            except Exception as exc:
                raise ActionError('PyAutoGUI is not available') from exc
            self.backend=pyautogui
        self.backend.FAILSAFE=True
        return self.backend

    # keep key down and release it later
    def hold(self, key, duration):
        backend=self.get_backend()
        old=self.held.get(key)
        if old:
            old[0].cancel()
        else:
            backend.keyDown(key, _pause=False)

        marker=object()
        timer=Timer(duration/1000, self.release_key, args=(key,marker))
        timer.daemon=True
        self.held[key]=(timer,marker)
        timer.start()

    # release works even with cursor in fail-safe corner
    def key_up(self,key):
        backend=self.get_backend()
        old=backend.FAILSAFE
        try:
            backend.FAILSAFE=False
            backend.keyUp(key,_pause=False)
        finally:
            backend.FAILSAFE=old

    def release_key(self,key,marker):
        failed=False
        with self.lock:
            if key not in self.held or self.held[key][1] is not marker:
                return
            self.held.pop(key)
            try:
                self.key_up(key)
            except Exception:
                failed=True
        if failed and self.on_error:
            self.on_error(ActionError('Failed to release key: ' + key))

    def release_all(self):
        with self.lock:
            for key,(timer,marker) in list(self.held.items()):
                timer.cancel()
                self.held.pop(key)
                try:
                    self.key_up(key)
                except Exception:
                    pass

    def horizontal_scroll(self, amount):
        backend=self.get_backend()
        if sys.platform!='darwin':
            backend.hscroll(amount)
            return
        import Quartz
        remaining=abs(amount)
        while remaining:
            backend.failSafeCheck()
            step=min(10,remaining)
            delta=-step if amount>0 else step
            event=Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine,2,0,delta)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap,event)
            remaining-=step
            time.sleep(0.05)

    # run one mapping
    def execute(self, action):
        action=check_action(action)
        with self.lock:
            backend=self.get_backend()
            kind=action['type']
            value=action['value']

            # pick keyboard or mouse action
            try:
                if kind=='key':
                    key,duration=key_and_time(value)
                    if duration:
                        self.hold(key,duration)
                    elif key in self.held:
                        backend.keyDown(key,_pause=False)
                    else:
                        backend.press(key)

                elif kind=='hotkey':
                    if any(key in self.held for key in value):
                        pressed=[]
                        try:
                            for key in value:
                                backend.keyDown(key,_pause=False)
                                pressed.append(key)
                        finally:
                            for key in reversed(pressed):
                                if key not in self.held:
                                    self.key_up(key)
                    else:
                        backend.hotkey(*value,interval=0.05)
                elif kind=='click':
                    backend.click(button=value)
                elif kind=='double_click':
                    backend.doubleClick(button=value,interval=0.12)
                elif kind=='scroll':
                    backend.scroll(value)
                elif kind=='hscroll':
                    self.horizontal_scroll(value)

            except Exception as exc:
                fail_type=getattr(backend,'FailSafeException',None)
                if fail_type and isinstance(exc,fail_type):
                    self.release_all()
                    raise FailSafeTriggered('Mouse fail-safe triggered') from exc
                raise ActionError('Could not run action. Check Accessibility permission') from exc
