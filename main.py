#!/usr/bin/env python3
"""
Pedestrian left/right counting + optional privacy strip — Sage / Waggle plugin.

- Stream-first: ``--stream`` (file, rtsp://, http://) or ``STREAM`` env
- Camera fallback: ``--camera-fallback`` + ``--camera`` (pywaggle ``Camera`` + ``stream()``)
- YOLOv8 + ByteTrack; optional head-band blur (privacy strip)
- Publishes movement counts via ``Plugin``; bounded run via ``--max-frames`` / ``--max-seconds`` for scheduled jobs
"""

from __future__ import annotations

import argparse
import csv
import datetime
import os
import re
import subprocess
import time
from collections import defaultdict, deque

import cv2
import numpy as np
import psutil
from ultralytics import YOLO
from waggle.data.vision import Camera
from waggle.plugin import Plugin

from privacy_strip import apply_privacy_strip


def str2bool(x: str | bool) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).lower() in {"1", "true", "t", "yes", "y"}


class WaggleFrameSource:
    """BGR frames from pywaggle ``Camera(...).stream()`` (RGB → BGR)."""

    def __init__(self, camera_name: str) -> None:
        self._name = camera_name
        self._cam: Camera | None = None
        self._it = None

    def open(self) -> None:
        self._cam = Camera(self._name)
        self._cam.__enter__()
        self._it = self._cam.stream()

    def read(self):
        snap = next(self._it)
        frame = cv2.cvtColor(snap.data, cv2.COLOR_RGB2BGR)
        return True, frame

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.__exit__(None, None, None)
            except Exception:
                pass
            self._cam = None
            self._it = None


def log_stats(
    csv_writer,
    direction=None,
    x_start=None,
    x_end=None,
):
    cdt = datetime.datetime.now()
    date = cdt.strftime("%Y-%m-%d")
    time_str = cdt.strftime("%H:%M:%S")

    cpu_util = None
    ram_used = None
    ram_total = None
    gpu_util = None
    temps_parsed = {"cpu": None, "gpu": None}

    tegra_ok = False
    try:
        proc = subprocess.Popen(
            ["tegrastats", "--interval", "1000"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        out = proc.stdout.readline().decode("utf-8").strip()
        proc.kill()

        if out:
            ram_match = re.search(r"RAM (\d+)/(\d+)MB", out)
            if ram_match:
                ram_used = int(ram_match.group(1))
                ram_total = int(ram_match.group(2))

            gpu_match = re.search(r"GR3D_FREQ (\d+)%", out)
            if gpu_match:
                gpu_util = int(gpu_match.group(1))

            cpu_match = re.search(r"CPU \[([^\]]+)\]", out)
            if cpu_match:
                core_usages = re.findall(r"(\d+)%", cpu_match.group(1))
                if core_usages:
                    core_usages = list(map(int, core_usages))
                    cpu_util = sum(core_usages) / len(core_usages)

            temps = {
                "cpu": re.search(r"cpu@([\d\.]+)C", out),
                "gpu": re.search(r"gpu@([\d\.]+)C", out),
            }
            temps_parsed = {
                k: float(v.group(1)) if v else None
                for k, v in temps.items()
            }

            tegra_ok = True

    except FileNotFoundError:
        tegra_ok = False

    if not tegra_ok:
        cpu_util = psutil.cpu_percent()
        mem = psutil.virtual_memory()
        ram_used = int(mem.used / 1024**2)
        ram_total = int(mem.total / 1024**2)

        try:
            smi = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=True,
            )
            line = smi.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                gpu_util = float(parts[0])
                temps_parsed["gpu"] = float(parts[1])
        except Exception:
            pass

    csv_writer.writerow([
        date, time_str, direction, x_start, x_end,
        round(cpu_util, 1) if cpu_util is not None else None,
        ram_used, ram_total,
        gpu_util,
        temps_parsed["cpu"], temps_parsed["gpu"],
    ])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pedestrian tracker + privacy strip (Sage / Waggle plugin).",
    )
    parser.add_argument(
        "--stream",
        default=os.getenv("STREAM", ""),
        help="File path or rtsp/http URL (preferred source).",
    )
    parser.add_argument(
        "--camera-fallback",
        type=str2bool,
        default=str2bool(os.getenv("CAMERA_FALLBACK", "0")),
        help="If true and no stream, use pywaggle Camera.",
    )
    parser.add_argument(
        "--camera",
        default=os.getenv("CAMERA", "left"),
        help="Waggle camera name when camera fallback is enabled.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("MODEL_SIZE", "m"),
        choices=list("nsmlx"),
        help="YOLOv8 size (n/s/m/l/x).",
    )
    parser.add_argument(
        "--dir-thresh",
        type=int,
        default=int(os.getenv("DIR_THRESH", "100")),
        help="Direction threshold in pixels.",
    )
    parser.add_argument(
        "--live-output",
        type=str2bool,
        default=str2bool(os.getenv("LIVE_OUTPUT", "0")),
        help="Show OpenCV window (usually off on edge).",
    )
    parser.add_argument(
        "--save-output",
        type=str2bool,
        default=str2bool(os.getenv("SAVE_OUTPUT", "0")),
        help="Write annotated video to --out-path.",
    )
    parser.add_argument(
        "--out-path",
        default=os.getenv("OUT_PATH", "output.mp4"),
        help="Output video path when save-output is on.",
    )
    parser.add_argument(
        "--enable-privacy-strip",
        type=str2bool,
        default=str2bool(os.getenv("ENABLE_PRIVACY_STRIP", os.getenv("ENABLE_PRIVACY", "1"))),
        help="Apply head-band blur on person boxes.",
    )
    parser.add_argument(
        "--head-frac",
        type=float,
        default=float(os.getenv("HEAD_FRAC", "0.33")),
        help="Fraction of bbox height to blur from top.",
    )
    parser.add_argument(
        "--blur-strength",
        type=int,
        default=int(os.getenv("BLUR_STRENGTH", "25")),
        help="Blur strength (higher = stronger).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=int(os.getenv("MAX_FRAMES", "0")),
        help="Stop after this many processed frames (0 = until EOF / error / max-seconds).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=float(os.getenv("MAX_SECONDS", "0")),
        help="Stop after this many seconds (0 = no limit). Useful for RTSP/camera on Sage.",
    )
    args = parser.parse_args()

    live_output = bool(args.live_output)
    headless = not live_output
    save_video = bool(args.save_output)
    enable_privacy = bool(args.enable_privacy_strip)
    head_frac = args.head_frac
    blur_strength = args.blur_strength
    direction_threshold = args.dir_thresh
    max_frames = max(0, int(args.max_frames))
    max_seconds = max(0.0, float(args.max_seconds))
    t_start = time.monotonic()

    video_path = (args.stream or "").strip()
    use_camera = False
    waggle_src: WaggleFrameSource | None = None

    if video_path:
        is_file = os.path.isfile(video_path)
        if not is_file and not (
            video_path.startswith("http://")
            or video_path.startswith("https://")
            or video_path.startswith("rtsp://")
        ):
            raise SystemExit(
                f"error: {video_path!r} is neither a local file nor http(s)/rtsp URL."
            )
    else:
        if args.camera_fallback:
            use_camera = True
            is_file = False
        else:
            raise SystemExit(
                "error: no --stream and camera fallback disabled. "
                "Set STREAM or --stream, or CAMERA_FALLBACK=1."
            )

    print(
        "YOLOv8 + ByteTrack; privacy strip "
        f"{'on' if enable_privacy else 'off'} (head_frac={head_frac}, blur={blur_strength})"
    )

    # Ultralytics resolves yolov8*.pt from package cache / download
    print("loading YOLO… (first run may download weights)")
    model = YOLO(f"yolov8{args.model}.pt")

    cwd = os.path.dirname(os.path.abspath(__file__))
    cdt = datetime.datetime.now()
    output_dir = os.path.join(cwd, "output", cdt.strftime("%Y%m%d%H"))
    os.makedirs(output_dir, exist_ok=True)
    os.chdir(output_dir)

    data_file = open("data.csv", "w", newline="")
    csv_writer = csv.writer(data_file)
    csv_writer.writerow([
        "Date", "Time", "Direction", "X_start", "X_end",
        "CPU%", "RAM_used_MB", "RAM_total_MB",
        "GPU%", "CPU_temp_C", "GPU_temp_C",
    ])

    num_left = 0
    num_right = 0
    track_history = defaultdict(lambda: deque(maxlen=20))
    bbox_history = defaultdict(lambda: deque(maxlen=5))

    psutil.cpu_percent(interval=None)

    cap = None
    if not use_camera:
        print("connecting to video feed…")
        cap = cv2.VideoCapture(video_path)
        ret, frame0 = cap.read()
        if not ret:
            print("warning: could not read first frame; assuming 1280x720 @ 30fps")
            W, H = 1280, 720
            fps = 30
        else:
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 1280
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 720
            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps is None or fps <= 0:
                fps = 30
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file else 0
            duration = (total_frames / fps) if (is_file and fps > 0) else 0
        print(f"video resolution: {W}x{H} @ {fps} fps")
        if is_file:
            print(f"total frames: {total_frames}, duration: {duration:.2f}s")
    else:
        print("using Waggle camera:", args.camera)
        waggle_src = WaggleFrameSource((args.camera or "left").strip())
        waggle_src.open()
        ret, frame0 = waggle_src.read()
        if not ret or frame0 is None:
            waggle_src.close()
            raise SystemExit("error: could not read first frame from Waggle camera")
        H, W = frame0.shape[:2]
        fps = 30
        is_file = False

    if os.name == "posix" and "DISPLAY" not in os.environ:
        headless = True
        print("no DISPLAY; headless mode")

    out_writer = None
    if save_video:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_writer = cv2.VideoWriter(args.out_path, fourcc, fps, (W, H))

    if not headless:
        cv2.namedWindow("live people tracking", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("live people tracking", W, H)

    frame_idx = 0
    print("starting processing loop…")

    try:
        with Plugin() as plugin:
            plugin.publish(
                "movement.source.kind",
                "camera" if use_camera else ("file" if is_file else "stream"),
            )
            plugin.publish("movement.dir.threshold", direction_threshold)

            while True:
                if max_seconds and (time.monotonic() - t_start) >= max_seconds:
                    print("max_seconds reached; stopping.")
                    break
                if max_frames and frame_idx >= max_frames:
                    print("max_frames reached; stopping.")
                    break

                if use_camera and waggle_src is not None:
                    ret, frame = waggle_src.read()
                else:
                    ret, frame = cap.read()

                if not ret or frame is None:
                    print("end of stream or read failure.")
                    break

                frame_idx += 1

                results = model.track(
                    frame,
                    classes=[0],
                    conf=0.4,
                    tracker="bytetrack.yaml",
                    persist=True,
                    verbose=False,
                )

                person_boxes = []
                ids_tensor = results[0].boxes.id if len(results) > 0 else None
                if ids_tensor is not None and len(ids_tensor):
                    for box, track_id in zip(
                        results[0].boxes.xyxy.cpu().numpy(),
                        ids_tensor.int().cpu().numpy(),
                    ):
                        x1, y1, x2, y2 = map(int, box[:4])
                        center = ((x1 + x2) // 2, (y1 + y2) // 2)

                        track_history[track_id].append(center)
                        bbox_history[track_id].append((x1, y1, x2, y2))
                        sx1, sy1, sx2, sy2 = np.mean(
                            bbox_history[track_id], axis=0
                        ).astype(int)
                        x1, y1, x2, y2 = sx1, sy1, sx2, sy2

                        person_boxes.append((x1, y1, x2, y2))

                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        if len(track_history[track_id]) >= 2:
                            x_diff = (
                                track_history[track_id][-1][0]
                                - track_history[track_id][0][0]
                            )
                            dir_txt = (
                                "Right" if x_diff > 0 else "Left" if x_diff < 0 else ""
                            )
                        else:
                            dir_txt = ""
                        cv2.putText(
                            frame,
                            f"ID {int(track_id)} {dir_txt}",
                            (x1, y1 - 7),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (255, 255, 255),
                            2,
                        )

                    current_ids = set(ids_tensor.int().cpu().numpy().tolist())
                    disappeared = set(track_history.keys()) - current_ids
                    for tid in disappeared:
                        if len(track_history[tid]) >= 2:
                            x_start = track_history[tid][0][0]
                            x_end = track_history[tid][-1][0]
                            x_diff = x_end - x_start
                            if x_diff > direction_threshold:
                                num_right += 1
                                log_stats(csv_writer, "Right", x_start, x_end)
                            elif x_diff < -direction_threshold:
                                num_left += 1
                                log_stats(csv_writer, "Left", x_start, x_end)
                        del track_history[tid]
                        if tid in bbox_history:
                            del bbox_history[tid]

                cv2.putText(
                    frame,
                    f"Left: {num_left}, Right: {num_right}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (255, 255, 255),
                    2,
                )

                if enable_privacy and person_boxes:
                    apply_privacy_strip(
                        frame,
                        person_boxes,
                        head_frac=head_frac,
                        strength=blur_strength,
                    )

                plugin.publish("movement.left.count", float(num_left))
                plugin.publish("movement.right.count", float(num_right))
                plugin.publish("movement.total.count", float(num_left + num_right))

                if not headless:
                    cv2.imshow("live people tracking", frame)

                if out_writer is not None:
                    out_writer.write(frame)

                if not headless and (cv2.waitKey(1) & 0xFF) == ord("q"):
                    print("quit requested")
                    break

                if frame_idx % 50 == 0:
                    print(f"processed frame {frame_idx}")

                data_file.flush()

    finally:
        print("releasing resources…")
        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        if waggle_src is not None:
            waggle_src.close()
        if out_writer is not None:
            try:
                out_writer.release()
            except Exception:
                pass
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
        data_file.close()
        print(f"total left: {num_left}, right: {num_right}")
        print("processing complete")


if __name__ == "__main__":
    main()
