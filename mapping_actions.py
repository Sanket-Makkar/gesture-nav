import string
import sys
import time
from threading import RLock, Timer


class ValidationError(ValueError):
    pass


KEYS = set(string.ascii_lowercase + string.digits + "`-=[]\\;',./")
KEYS.update({'left','right','up','down','enter','space','tab','esc','backspace',
             'delete','home','end','pageup','pagedown','command','ctrl','alt',
             'shift','capslock'})
KEYS.update('f' + str(i) for i in range(1,21))
MODS = {'command','ctrl','alt','shift'}
ALIASES={'cmd':'command','option':'alt','control':'ctrl','return':'enter','escape':'esc'}


def key_name(value):
    if not isinstance(value,str):
        raise ValidationError('Enter a key')
    name = value.strip().lower()
    name=ALIASES.get(name, name)
    if name not in KEYS:
        raise ValidationError('Unknown key: '+name)
    return name


# hold time goes after the key, like up + 3000
def key_and_time(value):
    if not isinstance(value,str):
        raise ValidationError('Enter a key')
    parts = value.split('+')
    if len(parts) == 1:
        return key_name(parts[0]),0
    if len(parts) != 2 or not parts[1].strip().isdigit():
        raise ValidationError('Use key + milliseconds')
    ms = int(parts[1].strip())
    if ms < 1 or ms > 30000:
        raise ValidationError('Hold time must be 1 to 30000 ms')
    return key_name(parts[0]),ms


def check_action(action):
    if not isinstance(action,dict):
        raise ValidationError('Choose an action')
    kind = action.get('type')
    value=action.get('value')

    if kind == 'key':
        key,ms = key_and_time(value)
        value = key if not ms else f'{key} + {ms}'
    elif kind == 'hotkey':
        if not isinstance(value,list) or not 2<=len(value)<=5:
            raise ValidationError('Shortcut should look like command+c')
        value = [key_name(k) for k in value]
        if any(k not in MODS for k in value[:-1]) or value[-1] in MODS:
            raise ValidationError('Put shortcut modifiers first')
    elif kind in ('click', 'double_click'):
        if value not in ('left','right','middle'):
            raise ValidationError('Choose left, right or middle click')
    elif kind in ('scroll','hscroll'):
        if type(value) is not int or value==0 or abs(value)>100:
            raise ValidationError('Scroll must be from -100 to 100, not 0')
    else:
        raise ValidationError('Unknown action type')
    return {'type':kind,'value':value}


def describe_action(action):
    kind = action['type']
    value=action['value']
    if kind=='hotkey':
        return 'Shortcut: ' + ' + '.join(value)
    if kind == 'key':
        return 'Key: '+value
    if kind=='scroll':
        return 'Scroll: '+str(value)
    if kind=='hscroll':
        return 'Horizontal scroll: '+str(value)
    return kind.replace('_',' ').title()+': '+str(value)


# keyboard and mouse stuff
class ActionController:
    def __init__(self,backend=None):
        self.backend = backend
        self.held={}
        self.lock = RLock()

    def get_backend(self):
        if self.backend is None:
            import pyautogui
            self.backend = pyautogui
        self.backend.FAILSAFE = True
        return self.backend

    # keep the key down, restart its timer if it gets triggered again
    def hold(self,key,ms):
        with self.lock:
            old = self.held.get(key)
            if old:
                old.cancel()
            else:
                self.get_backend().keyDown(key,_pause=False)
            timer = Timer(ms/1000,lambda: self.release(key,timer))
            timer.daemon=True
            self.held[key] = timer
            timer.start()

    def key_up(self,key):
        p = self.get_backend()
        old=p.FAILSAFE
        try:
            p.FAILSAFE = False  # release the key even if the cursor is in the corner
            p.keyUp(key,_pause=False)
        finally:
            p.FAILSAFE=old

    def release(self,key,timer=None):
        with self.lock:
            if key not in self.held:
                return
            if timer and self.held[key] is not timer:
                return
            self.held.pop(key).cancel()
            self.key_up(key)

    def release_all(self):
        with self.lock:
            for key in list(self.held):
                self.release(key)

    def horizontal_scroll(self,amount):
        p = self.get_backend()
        if sys.platform != 'darwin':
            p.hscroll(amount)
            return
        import Quartz
        remaining = abs(amount)
        while remaining:
            p.failSafeCheck()
            step = min(10,remaining)
            delta=-step if amount > 0 else step
            event = Quartz.CGEventCreateScrollWheelEvent(None,Quartz.kCGScrollEventUnitLine,2,0,delta)
            Quartz.CGEventPost(Quartz.kCGHIDEventTap,event)
            remaining-=step
            time.sleep(0.05)

    def execute(self,action):
        p = self.get_backend()
        kind = action['type']
        value=action['value']
        if kind == 'key':
            key,ms = key_and_time(value)
            if ms:
                self.hold(key,ms)
            elif key in self.held:
                p.keyDown(key,_pause=False)
            else:
                p.press(key)
        elif kind == 'hotkey':
            if any(key in self.held for key in value):
                pressed = []
                try:
                    for key in value:
                        p.keyDown(key,_pause=False)
                        pressed.append(key)
                finally:
                    for key in reversed(pressed):
                        if key not in self.held:
                            self.key_up(key)
            else:
                p.hotkey(*value, interval=0.05)
        elif kind=='click':
            p.click(button=value)
        elif kind=='double_click':
            p.doubleClick(button=value,interval=0.12)
        elif kind=='scroll':
            p.scroll(value)
        elif kind=='hscroll':
            self.horizontal_scroll(value)
