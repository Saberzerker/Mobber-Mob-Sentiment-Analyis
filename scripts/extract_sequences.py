"""Turn the crowd videos in data/videos.csv into emotion sequences data/sequences/<id>.npz.

Run: python -m scripts.extract_sequences
Each npz holds timestamps [T], group [T, 6] (NaN rows where no face was found) and n_faces [T].
Clips already extracted are skipped. Use --force to redo them, and you MUST after models/student.onnx changes.
"""
import argparse
import csv
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from src.inference import MobberPipeline, _session

USER_AGENT = "crowd-video-research/1.0"  # generic on purpose: no name, email or project
RETRY_STATUS = {429, 500, 502, 503, 504}


class Extractor(MobberPipeline):
    """Only the student is needed to turn video into group vectors (VAE and LSTM do not exist yet)."""

    def __init__(self, student_path, detector_path):
        self.student = _session(student_path)
        self.detector_path = str(detector_path)


def download(url, dest, retries=4):
    """Fetch url to dest via dest.part; retry with backoff on HTTP 429/5xx."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
                while chunk := response.read(1 << 20):
                    out.write(chunk)
            os.replace(part, dest)
            return
        except urllib.error.HTTPError as error:
            if error.code not in RETRY_STATUS or attempt == retries:
                raise
            wait = error.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 30 * 2**attempt)
        finally:
            part.unlink(missing_ok=True)


def extract_clip(pipe, video, fps, max_seconds):
    """-> timestamps [T], group [T, 6] (NaN without faces), n_faces [T]."""
    times, groups, counts = [], [], []
    for t, _, boxes, group, _ in pipe.analyse_video(video, fps):
        if t > max_seconds:
            break
        times.append(t)
        groups.append(np.full(6, np.nan) if group is None else group)
        counts.append(len(boxes))
    if not times:
        raise ValueError("No decodable frame in video")
    return np.array(times), np.stack(groups), np.array(counts)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--videos-csv", type=Path, default=Path("data/videos.csv"))
    parser.add_argument("--video-dir", type=Path, default=Path("data/videos"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/sequences"))
    parser.add_argument("--student", type=Path, default=Path("models/student.onnx"))
    parser.add_argument("--detector", type=Path, default=Path("models/yunet.onnx"))
    parser.add_argument("--fps", type=float, default=5, help="same rate as the API")
    parser.add_argument("--max-seconds", type=float, default=120, help="use only the start of long clips")
    parser.add_argument("--download-only", action="store_true")
    parser.add_argument("--pause", type=float, default=15.0, help="seconds between downloads")
    parser.add_argument("--force", action="store_true", help="re-extract existing clips")
    args = parser.parse_args(argv)

    with open(args.videos_csv, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pipe = None if args.download_only else Extractor(args.student, args.detector)
    failures = []
    done = 0
    for row in rows:
        clip = row["id"]
        target = args.out_dir / f"{clip}.npz"
        if target.exists() and not args.force:
            print(f"{clip}: already extracted, skipped")
            continue
        started = time.time()
        try:
            video = args.video_dir / f"{clip}{Path(urlparse(row['file_url']).path).suffix or '.mp4'}"
            if not video.exists():
                download(row["file_url"], video)
                time.sleep(args.pause)
            if args.download_only:
                continue
            times, group, counts = extract_clip(pipe, video, args.fps, args.max_seconds)
            part = target.with_name(f"{clip}.part.npz")
            np.savez(part, timestamps=times, group=group, n_faces=counts)
            os.replace(part, target)
        except Exception as error:  # noqa: BLE001 one bad clip must not end the run
            if isinstance(error, urllib.error.HTTPError) and error.code == 429:
                sys.exit("The video host is still refusing requests. Stop here and rerun later; finished clips are kept.")
            failures.append((clip, f"{type(error).__name__}: {error}"))
            print(f"{clip}: FAILED {failures[-1][1]}", file=sys.stderr)
            continue
        done += 1
        print(
            f"{clip}: {len(times)} frames, faces in {np.mean(counts > 0):.0%}, "
            f"{counts.mean():.2f} faces/frame, {time.time() - started:.1f}s"
        )

    print(f"extracted {done}, failed {len(failures)}")
    for clip, message in failures:
        print(f"  FAILED {clip}: {message}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
