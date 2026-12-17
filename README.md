# Gesture Navigation

Lightweight dynamic hand gesture recognition for real-time touchless app navigation. 

## Architecture

Webcam -> MediaPipe -> Sliding Window -> Temporal CNN -> Prediction

## Project Structure

Key Files (for functionality) include:
- model.py: Neural network architecture and model loading
- landmarker.py: MediaPipe landmark extraction
- demo.py: Standalone webcam demonstration (contains harness used externally)
- display.py: Webcam visualization and mini camera view
- train.ipynb: Offline model training and validation
- prepare_data_2.ipynb: Dataset preparation and preprocessing into landmarks
- main_run_tests.py: Model evaluation and confidence threshold experiments
- mapping.py: Full user experience, entry point to launch key mapping with camera
- mapping_camera.py: Launching and communicating with the camera backend
- mapping_actions.py: Mapping gestures to keyboard and mouse commands
- index.html: User interface for configuring gesture mappings
- runtime.py: Earlier version of the model harness
- requirements.txt: Dependencies needed to run the project
- weights/: Model weights
- .gitignore: Files and folders excluded from Git
- README.md: Project description and instructions to run
  
## Setup
    python3.11 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt

## Run Basic Demo
    # demo alone just to see predictions
    python3 demo.py

## Run Fully
    # to experience the application
    python3 mapping.py
    # this will cause locally run web-app to pop up on http://127.0.0.1:5050
    # when you see this web app you will be presented with a configurable shortcut set
    
    # usable signals include:
    # "Swipe Left"
    # "Swipe Right"
    # "Open Twice"
    # "Swipe Up"
    # "Swipe Down"

  For "Grab", since it causing too much conflicts 
  and mismatching in real run, and for demostration purpose, 
  we disable it in demo.py and mapping.py. More detail performance information about 
  this class could be found in the report.

  you can then link these to key presses, shortcuts, and more. 
  My preferred setting is all keypresses, with:
  
  Swipe Left --> left
  
  Swipe Right --> right
  
  Swipe Up --> up
  
  Swipe Down --> down
  
  Open Twice --> space.

  **PLEASE HIT Save mappings BUTTON TO USE THOSE MAPPINGS**

  The keymap currently only being tested on MacOS, please 
  allow the camera permission and add permision for the 
  app you are launching the code (vscode or terminal, cmd, etc.)
  System Settings → Privacy & Security → Accessibility

  you could follow the setup in screenshot bellow to setup the keybind.
  For more advanced keybind, you may refer to the MacOS system shotcut.

## What you will see on using mapping.py and example keybind
<img width="842" height="623" alt="Screenshot 2026-12-16 at 7 26 37 PM" src="https://github.com/user-attachments/assets/2e4f3acf-8cf9-47d2-a82f-7a7c76293079" />

![alt text](image.png)

Select enable control, start camera, and to use when browsing on your mac click back to the page and then "mini view". I recommend putting your hand as below for default position.
<img width="842" height="445" alt="Screenshot 2026-12-16 at 7 28 24 PM" src="https://github.com/user-attachments/assets/1e698889-0f1f-48bd-848e-470e8d16852b" />

For Swipe Up, Down, Left Right, Open Twice I recommend making the motions below:
<img width="842" height="445" alt="Screenshot 2026-12-16 at 7 29 52 PM" src="https://github.com/user-attachments/assets/fb507899-480b-4794-b72b-6211552d49f3" />

<img width="842" height="445" alt="Screenshot 2026-12-16 at 7 30 15 PM" src="https://github.com/user-attachments/assets/83e5db41-299c-48d0-a08e-7031ae1ca81d" />

<img width="842" height="445" alt="Screenshot 2026-12-16 at 7 30 45 PM" src="https://github.com/user-attachments/assets/3a0941f4-a9e6-4361-8457-871127b04371" />

<img width="842" height="445" alt="Screenshot 2026-12-16 at 7 31 09 PM" src="https://github.com/user-attachments/assets/eb4780bc-8eff-4a8d-ba30-1f37d02c532e" />

<img width="842" height="445" alt="Screenshot 2026-12-16 at 7 32 07 PM" src="https://github.com/user-attachments/assets/b1aeb0a3-cc0c-4416-bcc7-bf4421fcaf29" />

## Device Selection

    python demo.py --device cpu
    python demo.py --device mps

Press q to quit.

We load the weights (relatively light download) in weights/... - there is a single .pt file.

## Data and Training
Use train.ipynb locally or in Google Colab.
Use prepare_data_2.ipynb to get dataset prepared, notice that raw dataset take 22GB storage and hours to run.
If decide to run, notebook will create a extra folder gesture-nav-data in current repository which store dataset and extracted features for trainning.
