import argparse
import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock, Timer

from flask import Flask, jsonify, request

from mapping_actions import (ActionController,ActionError,FailSafeTriggered,
                             ValidationError,check_action,describe_action)
from mapping_camera import CameraController


ROOT=Path(__file__).resolve().parent
CONFIG=ROOT/'mapping_config.json'
DEFAULT_ROWS=[
    {'signal':'Swipe Left','action':{'type':'key','value':'left'},'enabled':True},
    {'signal':'Swipe Right','action':{'type':'key','value':'right'},'enabled':True},
    {'signal':'Grab','action':{'type':'click','value':'left'},'enabled':True}
]


# check rows before saving

def check_rows(rows):
    if not isinstance(rows,list) or len(rows)>100:
        raise ValidationError('Too many mapping rows')
    names=set()
    result=[]
    for row in rows:
        if not isinstance(row,dict):
            raise ValidationError('Invalid mapping row')
        name=row.get('signal')
        if not isinstance(name,str) or not name.strip() or len(name)>100:
            raise ValidationError('Enter a gesture name')
        name=name.strip()
        if name in names:
            raise ValidationError('Gesture names must be unique')
        if type(row.get('enabled')) is not bool:
            raise ValidationError('Invalid enabled value')
        names.add(name)
        result.append({'signal':name,'enabled':row['enabled'],
                       'action':check_action(row.get('action'))})
    return result


# config and the 3 profiles
class Settings:

    def __init__(self,path):
        self.path=Path(path)
        self.lock=RLock()
        self.enabled=False  # always start off
        self.active=1
        self.profiles=[deepcopy(DEFAULT_ROWS) for _ in range(3)]

        if self.path.exists():
            data=json.loads(self.path.read_text(encoding='utf-8'))
            self.active=data.get('active_profile',1)
            if 'profiles' in data:
                self.profiles=[check_rows(p['mappings']) for p in data['profiles']]
            else:
                # older config only had one profile
                rows=check_rows(data['mappings'])
                self.profiles=[deepcopy(rows) for _ in range(3)]

        if self.active not in (1,2,3) or len(self.profiles)!=3:
            raise ValueError('Invalid saved profiles')
        self.write()

    def current(self):
        with self.lock:
            return {'enabled':self.enabled,'active_profile':self.active,
                    'mappings':deepcopy(self.profiles[self.active-1])}

    def write(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        data={'enabled':self.enabled,'active_profile':self.active,
              'profiles':[{'mappings':p} for p in self.profiles]}
        temp=self.path.with_suffix('.tmp')
        temp.write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')
        temp.replace(self.path)

    # save mappings in the current profile
    def save(self,data):
        if not isinstance(data,dict) or type(data.get('enabled')) is not bool:
            raise ValidationError('Invalid settings')
        if data.get('active_profile')!=self.active:
            raise ValidationError('Switch profile first')
        rows=check_rows(data.get('mappings'))
        with self.lock:
            self.profiles[self.active-1]=rows
            self.enabled=data['enabled']
            self.write()
            return self.current()

    def switch(self,number):
        if type(number) is not int or number not in (1,2,3):
            raise ValidationError('Profile must be 1, 2 or 3')
        with self.lock:
            self.active=number
            self.write()
            return self.current()

    def disable(self):
        with self.lock:
            self.enabled=False


# match gestures and run actions
class GestureHandler:

    def __init__(self,settings,controller):
        self.settings=settings
        self.controller=controller
        self.controller.on_error=self.action_error
        self.lock=RLock()
        self.pending=None
        self.timer=None
        self.test_result=None
        self.test_id=0

    def action_error(self,error):
        self.settings.disable()
        self.controller.release_all()

    def run(self,gesture):
        if not isinstance(gesture,str) or not gesture.strip():
            raise ValidationError('Enter a gesture')
        gesture=gesture.strip()
        config=self.settings.current()
        matched=None
        for row in config['mappings']:
            if row['signal']==gesture:
                matched=row
                break

        # check if gesture is allowed
        result={'gesture':gesture,'executed':False,'controller_enabled':config['enabled']}
        if not matched:
            result.update(status='no_mapping',message='No mapping found')
        elif not config['enabled']:
            result.update(status='disabled',message='Control disabled')
        elif not matched['enabled']:
            result.update(status='mapping_disabled',message='Mapping disabled')
        else:
            try:
                self.controller.execute(matched['action'])
                result.update(status='executed',executed=True,message='Executed')
            except (ActionError,FailSafeTriggered) as exc:
                result.update(status='error',message=str(exc))
                if isinstance(exc,FailSafeTriggered):
                    self.settings.disable()
                    result['controller_enabled']=False
        result['action']=describe_action(matched['action']) if matched else None
        return result

    # launch a test now or later
    def launch(self,gesture,delay_ms):
        if not isinstance(gesture,str) or not gesture.strip():
            raise ValidationError('Enter a gesture')
        gesture=gesture.strip()
        if type(delay_ms) is not int or not 0<=delay_ms<=30000:
            raise ValidationError('Delay must be 0 to 30 seconds')
        with self.lock:
            if self.pending:
                raise ValidationError('Cancel the waiting test first')
            self.test_id+=1
            test_id=self.test_id
            if delay_ms==0:
                result=self.run(gesture)
                result['test_id']=test_id
                self.test_result=result
                return result

            scheduled_for=datetime.now(timezone.utc)+timedelta(milliseconds=delay_ms)
            self.pending={'test_id':test_id,'gesture':gesture,'status':'scheduled',
                          'delay_ms':delay_ms,'scheduled_for':scheduled_for.isoformat()}
            self.timer=Timer(delay_ms/1000,self.finish,args=(test_id,))
            self.timer.daemon=True
            self.timer.start()
            return dict(self.pending)

    def finish(self,test_id):
        with self.lock:
            if not self.pending or self.pending['test_id']!=test_id:
                return
            gesture=self.pending['gesture']
            self.pending=None
            self.timer=None
            result=self.run(gesture)
            result['test_id']=test_id
            self.test_result=result

    def cancel(self):
        with self.lock:
            if not self.pending:
                return {'status':'idle'}
            self.timer.cancel()
            result={'status':'cancelled','test_id':self.pending['test_id'],
                    'message':'Cancelled'}
            self.pending=None
            self.timer=None
            self.test_result=result
            return result

    def status(self):
        with self.lock:
            return {'pending_test':deepcopy(self.pending),
                    'test_result':deepcopy(self.test_result),
                    'enabled':self.settings.enabled}


# local web api

def create_app(config_path=CONFIG, controller=None):
    app=Flask(__name__,static_folder=None)
    settings=Settings(config_path)
    handler=GestureHandler(settings,controller or ActionController())
    camera=CameraController(ROOT,handler.run)
    app.extensions['airgesture']=(settings,handler,camera)

    @app.errorhandler(ValidationError)
    def bad_input(error):
        return jsonify(error=str(error)),400

    @app.get('/')
    def home():
        return (ROOT/'index.html').read_text(encoding='utf-8')

    @app.get('/api/config')
    def get_config():
        return jsonify(settings.current())

    @app.put('/api/config')
    def save_config():
        result=settings.save(request.get_json(silent=True))
        if not result['enabled']:
            handler.cancel()
            handler.controller.release_all()
        return jsonify(result)

    @app.post('/api/profile')
    def change_profile():
        data=request.get_json(silent=True) or {}
        result=settings.switch(data.get('profile'))
        handler.cancel()
        handler.controller.release_all()
        return jsonify(result)

    @app.post('/api/gesture')
    def gesture():
        data=request.get_json(silent=True) or {}
        return jsonify(handler.run(data.get('gesture')))

    @app.post('/api/test')
    def test():
        data=request.get_json(silent=True) or {}
        result=handler.launch(data.get('gesture'),data.get('delay_ms',0))
        return jsonify(result)

    @app.delete('/api/test')
    def cancel_test():
        return jsonify(handler.cancel())

    @app.get('/api/status')
    def get_status():
        return jsonify({**handler.status(),'camera':camera.snapshot()})

    # camera controls
    @app.post('/api/camera')
    def start_camera():
        return jsonify(camera.start())

    @app.delete('/api/camera')
    def stop_camera():
        result=camera.stop()
        handler.controller.release_all()
        return jsonify(result)

    @app.post('/api/camera/view')
    def camera_view():
        data=request.get_json(silent=True) or {}
        return jsonify(camera.set_view(data.get('mode')))

    return app


# run this file to start the app

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--port',type=int,default=5050)
    args=parser.parse_args()
    app=create_app()
    settings,handler,camera=app.extensions['airgesture']

    try:
        app.run(host='127.0.0.1',port=args.port,threaded=True,use_reloader=False)
    finally:
        camera.stop()
        handler.cancel()
        handler.controller.release_all()
        settings.disable()


if __name__=='__main__':
    main()
