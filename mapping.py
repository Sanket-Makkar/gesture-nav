import argparse
import json
from copy import deepcopy
from datetime import datetime, timedelta, timezone
from pathlib import Path
from threading import RLock, Timer

from flask import Flask, jsonify, render_template_string, request
from werkzeug.exceptions import HTTPException

from mapping_actions import ActionController, ActionError, FailSafeTriggered, ValidationError
from mapping_actions import describe_action, validate_action
from mapping_camera import CameraController


# mappings n profiles
DEFAULT_CONFIG = {
    'enabled': False,
    'mappings': [
        {'signal': 'Swipe Left', 'action': {'type': 'key', 'value': 'left'}, 'enabled': True},
        {'signal': 'Swipe Right', 'action': {'type': 'key', 'value': 'right'}, 'enabled': True},
        {'signal': 'Grab', 'action': {'type': 'click', 'value': 'left'}, 'enabled': True},
    ],
}


#check gesture name
def validate_signal(value, field='gesture'):
    if not isinstance(value, str) or not value.strip() or len(value.strip()) > 100:
        raise ValidationError('Enter a signal between 1 and 100 characters.', field)
    value = value.strip()
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValidationError('Signals cannot contain control characters.', field)
    return value


# find matching row
def find_mapping(mappings, gesture):
    for row in mappings:
        if row['signal'] == gesture:
            return row
    return None


# check incoming mapping settings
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

    # check every mapping row
    seen, clean = set(), []
    for index, mapping in enumerate(mappings):
        field=f'mappings.{index}'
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

    # load profiles from json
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

        # old config or 3 profiles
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

    #save the json file
    def _write(self, config):
        profiles = deepcopy(self._profiles)
        profiles[config['active_profile'] - 1] = deepcopy(config['mappings'])
        data = {'enabled': config['enabled'], 'active_profile': config['active_profile'],
                'profiles': [{'mappings': rows} for rows in profiles]}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = self.path.with_suffix('.tmp')
        temp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        temp_path.replace(self.path)

    def snapshot(self):
        with self.lock:
            return deepcopy(self._config)

    # save changes
    def _save(self, config):
        self._write(config)
        self._profiles[config['active_profile'] - 1] = deepcopy(config['mappings'])
        self._config = config
        self.revision += 1
        return deepcopy(config)

    # update current profile
    def update(self, config):
        with self.lock:
            clean = validate_config(config)
            if 'active_profile' not in config:
                clean['active_profile'] = self._config['active_profile']
            if clean['active_profile'] != self._config['active_profile']:
                raise ValidationError('Switch profiles before editing their mappings.', 'active_profile')
            return self._save(clean)

    # change to another profile
    def switch_profile(self, profile):
        if type(profile) is not int or not 1 <= profile <= 3:
            raise ValidationError('Choose Profile 1, 2, or 3.', 'profile')
        with self.lock:
            if profile == self._config['active_profile']:
                return self.snapshot()
            clean = {'enabled': self._config['enabled'], 'active_profile': profile,
                     'mappings': deepcopy(self._profiles[profile - 1])}
            return self._save(clean)

    # turn it off after error
    def emergency_disable(self):
        with self.lock:
            self._config['enabled'] = False
            self.revision += 1
            try:
                self._write(self._config)
            except OSError:
                pass


# gesture events and testing
class GestureHandler:

    # test state
    def __init__(self, manager, controller):
        self.manager = manager
        self.controller = controller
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

    # run the gesture action
    def handle_gesture(self, gesture):
        gesture = validate_signal(gesture)
        with self.manager.lock:
            config=self.manager.snapshot()
            mapping = find_mapping(config['mappings'], gesture)
            result = {
                'gesture': gesture, 'execute': True, 'matched': mapping is not None,
                'mapping': mapping, 'action': describe_action(mapping['action']) if mapping else None,
                'executed': False, 'controller_enabled': config['enabled']
            }

            # check if we can run the action
            if not mapping:
                result.update(status='no_mapping', message='No mapping found.')
            elif not config['enabled']:
                result.update(status='disabled', message='Controller disabled.')
            elif not mapping['enabled']:
                result.update(status='mapping_disabled', message='Mapping disabled.')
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
            return result

    # test now or after delay
    def launch_test(self, gesture, delay_ms=0):
        gesture = validate_signal(gesture)
        if type(delay_ms) is not int or not 0 <= delay_ms <= 30000:
            raise ValidationError('Delay must be between 0 and 30 seconds.', 'delay_ms')
        with self.manager.lock:
            if self._pending_test:
                raise ValidationError('Cancel the scheduled test before launching another.')
            self._test_sequence += 1
            test_id = self._test_sequence
            if delay_ms == 0:
                result = self.handle_gesture(gesture)
                result['test_id'] = test_id
                self._test_result = deepcopy(result)
                return result

            config = self.manager.snapshot()
            mapping = find_mapping(config['mappings'], gesture)
            pending = {
                'test_id': test_id, 'gesture': gesture, 'execute': True,
                'status': 'scheduled', 'message': 'Scheduled.', 'executed': False,
                'matched': mapping is not None, 'mapping': mapping,
                'action': describe_action(mapping['action']) if mapping else None,
                'controller_enabled': config['enabled'], 'delay_ms': delay_ms,
                'scheduled_for': (datetime.now(timezone.utc) + timedelta(milliseconds=delay_ms)).isoformat(),
            }
            self._pending_test = deepcopy(pending)
            self._test_timer = Timer(delay_ms / 1000, self._run_test, args=(test_id,))
            self._test_timer.daemon = True
            self._test_timer.start()
            return deepcopy(pending)

    # called when delay is up
    def _run_test(self, test_id):
        with self.manager.lock:
            if not self._pending_test or self._pending_test['test_id'] != test_id:
                return
            pending = self._pending_test
            self._pending_test = self._test_timer = None
            result = self.handle_gesture(pending['gesture'])
            result['test_id'] = test_id
            self._test_result = deepcopy(result)

    #cancel scheduled test
    def cancel_test(self):
        with self.manager.lock:
            if not self._pending_test:
                return {'status': 'idle', 'message': 'No scheduled test.'}
            self._test_timer.cancel()
            pending = self._pending_test
            self._pending_test = self._test_timer = None
            result = dict(pending)
            result.update(status='cancelled', message='Launch cancelled.',
                          controller_enabled=self.manager.snapshot()['enabled'])
            self._test_result = deepcopy(result)
            return deepcopy(result)

    # send latest test state
    def status(self):
        with self.manager.lock:
            return {
                'enabled': self.manager.snapshot()['enabled'],
                'revision': self.manager.revision,
                'pending_test': deepcopy(self._pending_test),
                'test_result': deepcopy(self._test_result),
            }


# local web page
BASE_DIR = Path(__file__).resolve().parent


# start local flask app
def create_app(config_path=None, controller=None, port=5050):
    app = Flask(__name__, static_folder=None)
    manager = MappingManager(config_path or BASE_DIR / 'mapping_config.json')
    handler = GestureHandler(manager, controller or ActionController())
    camera = CameraController(BASE_DIR, handler.handle_gesture)
    app.extensions.update(mapping_manager=manager, gesture_handler=handler, camera_controller=camera)

    @app.errorhandler(ValidationError)
    def invalid(error):
        return jsonify(error=str(error), field=error.field), 400

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    @app.errorhandler(OSError)
    def storage_error(error):
        app.logger.error('Local storage error: %s', error)
        return jsonify(error='Could not save configuration. Check folder permissions and free space.'), 500

    @app.get('/')
    def index():
        html = (BASE_DIR / 'index.html').read_text(encoding='utf-8')
        return render_template_string(html)

    def config_response(config):
        response = jsonify(config)
        response.set_etag(str(manager.revision))
        return response

    # dont overwrite newer settings
    def check_version():
        if not request.headers.get('If-Match'):
            return jsonify(error='Read /api/config first and send its ETag as If-Match.'), 428
        if not request.if_match.contains(str(manager.revision)):
            return jsonify(error='Configuration changed elsewhere. Reload to continue.'), 409
        return None

    # mapping api
    @app.get('/api/config')
    def get_config():
        with manager.lock:
            return config_response(manager.snapshot())

    @app.put('/api/config')
    def put_config():
        data = request.get_json()
        with manager.lock:
            problem = check_version()
            if problem:
                return problem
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
            problem = check_version()
            if problem:
                return problem
            previous = manager.snapshot()['active_profile']
            updated = manager.switch_profile(data['profile'])
            if updated['active_profile'] != previous:
                handler.cancel_test()
                handler.stop_actions()
            return config_response(manager.snapshot())

    # read gesture from request
    def gesture_request(test=False):
        data = request.get_json()
        allowed = {'gesture', 'delay_ms'} if test else {'gesture'}
        if not isinstance(data, dict) or 'gesture' not in data or data.keys() - allowed:
            raise ValidationError('Send a JSON object containing a gesture string.')
        if test:
            result = handler.launch_test(data['gesture'], data.get('delay_ms', 0))
            return jsonify(result), 202 if result['status'] == 'scheduled' else 200
        return jsonify(handler.handle_gesture(data['gesture']))

    # gesture n tests
    @app.post('/api/gesture')
    def receive_gesture():
        return gesture_request()

    @app.post('/api/test')
    def test_gesture():
        return gesture_request(test=True)

    @app.delete('/api/test')
    def cancel_test():
        return jsonify(handler.cancel_test())

    @app.get('/api/status')
    def status():
        return jsonify({**handler.status(), 'camera': camera.snapshot()})

    # camera api
    @app.get('/api/camera')
    def camera_status():
        return jsonify(camera.snapshot())

    @app.post('/api/camera')
    def start_camera():
        if request.get_json() != {}:
            raise ValidationError('Send an empty JSON object to start the demo.')
        return jsonify(camera.start()), 202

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


# run the web server
def main():
    parser = argparse.ArgumentParser(description='Gesture Controller (localhost only)')
    parser.add_argument('--port', type=int, default=5050)
    args=parser.parse_args()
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
        try:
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


if __name__ == '__main__':
    main()
