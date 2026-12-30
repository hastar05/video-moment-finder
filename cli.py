import argparse

from momentfinder.model import ClipEmbedder
from momentfinder.video import embed_video, find_moments, timestamp

parser = argparse.ArgumentParser(description="Find moments in a video with text.")
parser.add_argument("video")
parser.add_argument("query")
parser.add_argument("-k", type=int, default=3)
parser.add_argument("--every", type=float, default=1.0, help="seconds between frames")
args = parser.parse_args()

embedder = ClipEmbedder()
times, vectors = embed_video(args.video, embedder, args.every)
for seconds, score in find_moments(embedder.text(args.query), times, vectors, args.k):
    print(f"{timestamp(seconds)}  score {score:.3f}")
