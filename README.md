# Video Moment Finder

Find moments in a video by describing them, using CLIP on sampled frames.

## Run
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python cli.py video.mp4 "a person opening a door"

## Test
    python -m pytest

## Limitations
- Judges single frames, so actions such as opening vs closing are unreliable.
- Visuals only; speech is not searched.
- The video is re-embedded on every run.
