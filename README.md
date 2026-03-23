# BSL Crowd Detection Pipeline

Real-time British Sign Language detection from video or webcam. Finds people
in frame, isolates each one, and runs sign language classification per person.

Runs on Mac M1 — no GPU needed.

## Install

    pip install -r requirements.txt

For MediaPipe detector, also grab the hand model:

    mkdir -p models
    curl -o models/hand_landmarker.task \
      https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task

## Run

    python run.py

Press q to quit. For a video file, set source in config.yaml first.

## Benchmark

    python run.py --benchmark

Results printed to terminal and saved to results/benchmark.json.

## Swap the sign language model

Edit config.yaml:

    detector: generic      # placeholder, works out of the box
    detector: mediapipe    # hand landmarks, needs .task file above

To add your own: create sign_detector/mymodel.py inheriting SignDetectorBase,
implement predict(), register it in sign_detector/__init__.py. Done.

## Device

device: mps in config.yaml uses Apple Silicon for YOLO. Switch to cpu if needed.
