import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Thread

from mapping_actions import ValidationError


class CameraController:
    def __init__(self,root,on_event):
        self.root = Path(root)
        self.on_event=on_event
        self.process = None
        self.reset()

    def reset(self):
        self.state = {'status':'stopped','message':'Stopped','last_event':None,'last_action':None,
                    'view':'normal','view_pending':False,'view_error':''}

    def snapshot(self):
        return dict(self.state)

    # start demo.py as a separate process
    def start(self):
        if self.process and self.process.poll() is None:
            return self.snapshot()
        self.reset()
        self.state.update(status='starting',message='Starting camera...')
        launch = (
            'import sys\nfrom pathlib import Path\nimport demo\n'
            'fallback=Path(sys.argv[1])\n'
            'if not demo.WEIGHTS.is_file() and fallback.is_file():\n'
            '    demo.WEIGHTS=fallback\n'
            'demo.main(view_commands=sys.stdin)\n'
        )
        fallback = self.root/'weights/gesture_cnn_120f_7class.pt'
        env = os.environ.copy()
        env.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'gesture-controller-cache'))
        env['PYTHONDONTWRITEBYTECODE'] = '1'
        try:
            process = subprocess.Popen([sys.executable,'-u','-c',launch,str(fallback)],
                cwd=self.root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,bufsize=1,env=env)
        except OSError:
            self.state.update(status='error',message='Could not start demo.py.')
            return self.snapshot()
        self.process = process
        Thread(target=self.read_output,args=(process,),daemon=True).start()
        return self.snapshot()


    # demo prints EVENT #3: Swipe Left etc.
    def read_output(self,process):
        for line in process.stdout:
            text = line.strip()
            print(text,flush=True)
            if process is not self.process:
                continue
            if text.startswith('{'):
                try:
                    data = json.loads(text)
                except ValueError:
                    data={}
                if isinstance(data,dict) and data.get('event') == 'view':
                    self.state.update(view=data.get('mode',self.state['view']),
                        view_pending=False,view_error=data.get('error') or '')
                    continue

            if text in ('CAMERA READY','GESTURE NAV','D=DEFAULT | SPACE=PAUSE | W=FRAMES | Q=QUIT'):
                self.state.update(status='running',message='Running')
            event = re.match(r'^EVENT(?: #\d+)?: (.+?)(?: \||$)',text)
            if event:
                gesture = event.group(1)
                result = self.on_event(gesture)
                self.state.update(last_event=gesture,last_action={
                    'status':result['status'],'message':result['message']})

        code = process.wait()
        if process is self.process:
            self.state.update(status='stopped' if code==0 else 'error',
                message='Stopped' if code==0 else 'Demo stopped. Check terminal output.',
                view='normal',view_pending=False,view_error='')
            self.process = None
        process.stdout.close()

    # change mode
    def set_view(self,mode):
        if mode not in ('normal', 'mini'):
            raise ValidationError('Choose normal or mini view')
        if not self.process or self.process.poll() is not None:
            raise ValidationError('Start the camera first')
        try:
            self.process.stdin.write(json.dumps({'command':'view','mode':mode})+'\n')
            self.process.stdin.flush()
        except (OSError,ValueError):
            raise ValidationError('Could not change camera view')
        self.state.update(view_pending=True,view_error='')
        return self.snapshot()


    def stop(self):
        process=self.process
        self.process = None
        self.reset()
        if process and process.poll() is None:
            try:
                process.stdin.write('{"command":"stop"}\n')
                process.stdin.flush()
                process.wait(timeout=1)
            except (OSError,ValueError,subprocess.TimeoutExpired):
                try:
                    process.terminate()
                    process.wait(timeout=3)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
        if process and process.stdin:
            process.stdin.close()
        return self.snapshot()
