"""Sample frames from a video, embed them and find matching moments."""
import cv2
import numpy as np
from PIL import Image


def sample_frames(path, every=1.0):
    """Yield (seconds, PIL image) roughly once every `every` seconds."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * every))
    index = 0
    while cap.grab():
        if index % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                yield index / fps, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        index += 1
    cap.release()


def embed_video(path, embedder, every=1.0, batch_size=16):
    times, vectors, batch = [], [], []
    for seconds, image in sample_frames(path, every):
        times.append(seconds)
        batch.append(image)
        if len(batch) == batch_size:
            vectors.append(embedder.images(batch))
            batch = []
    if batch:
        vectors.append(embedder.images(batch))
    if not times:
        raise ValueError("No frames could be read.")
    return np.array(times), np.concatenate(vectors)


def find_moments(query_vector, times, vectors, k=3, gap=5.0):
    """Best k (seconds, score) pairs, at least `gap` seconds apart."""
    scores = vectors @ query_vector
    picked = []
    for i in np.argsort(-scores):
        if all(abs(times[i] - t) >= gap for t, _ in picked):
            picked.append((float(times[i]), float(scores[i])))
        if len(picked) == k:
            break
    return picked


def timestamp(seconds):
    m, s = divmod(int(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h:02}:{m:02}:{s:02}"
