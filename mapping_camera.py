import json
import subprocess
import sys
from pathlib import Path
from threading import Thread

from mapping_actions import ValidationError

# camera process and status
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

    # start demopy as a separate process
    def start(self):
        if self.process and self.process.poll() is None:
            return self.snapshot()
        self.reset()
        self.state.update(status='starting',message='Starting camera...')
        launch = 'import sys, demo; demo.main(view_commands=sys.stdin)'
        try:
            process = subprocess.Popen([sys.executable,'-u','-c',launch],
                cwd=self.root,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,text=True,bufsize=1)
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
            if text.startswith('EVENT') and ': ' in text:
                gesture=text.split(': ',1)[1].split(' |',1)[0]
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

    # stop camera and close process
    def stop(self):
        process=self.process
        self.process = None
        self.reset()
        if process and process.poll() is None:
            try:
                process.stdin.write('{"command":"stop"}\n')
                process.stdin.flush()
                process.wait(timeout=2)
            except (OSError,ValueError,subprocess.TimeoutExpired):
                process.terminate()
        if process and process.stdin:
            process.stdin.close()
        return self.snapshot()
