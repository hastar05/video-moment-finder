import cv2
import numpy as np

from momentfinder.video import embed_video, find_moments, timestamp


class FakeEmbedder:
    def images(self, images):
        v = np.array([np.asarray(i).mean((0, 1)) for i in images], dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_finds_red_section(tmp_path):
    path = str(tmp_path / "clip.avi")
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 64))
    for colour in [(255, 0, 0), (0, 0, 255), (0, 255, 0)]:  # BGR: blue, red, green
        for _ in range(50):
            out.write(np.full((64, 64, 3), colour, np.uint8))
    out.release()

    times, vectors = embed_video(path, FakeEmbedder())
    assert len(times) == 15
    best = find_moments(np.array([1, 0, 0]), times, vectors, k=1)[0][0]
    assert 5 <= best < 10
    assert timestamp(3725) == "01:02:05"
