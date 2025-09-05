import params_links
import pickle
import pandas as pd
from datetime import datetime
from collections import defaultdict
import copy
import datetime
import time
import numpy as np
import cv2
# from matplotlib import pyplot as plt
import matplotlib
matplotlib.use('TkAgg')
from pathlib import Path
from ultralytics import YOLO
import os
import gdown
from dataclasses import dataclass
import math
import json
import zipfile
from glob import glob
import zipfile, re, shutil


DEFAULT_FPS = 30  

# ---------------- UCSD Ped2 dataset: download & extract (SAFE for tests) ----------------
UCSD_PED2_TRAIN_FILE_ID = "1c12jRwO2J5pAubPe53akFKA4ZWNEN1FK"
UCSD_PED2_TEST_FILE_ID  = "12NXqQV3xIdDcgHgA-wCN7bDcn6pgfGK0"


def _gdown_id_to_url(file_id: str) -> str:
    return f"https://drive.google.com/uc?id={file_id}"

# ---- UCSD Ped2 extractor (used only by ensure_ucsd_ped2_dataset) ----
def _ensure_zip_and_extract_ucsd(zip_path: str, url: str, extract_root: str, must_dir: str | None = None):
    """
    Download zip if missing, then extract into `extract_root`.
    If `must_dir` (relative to extract_root) already exists and contains *.tif frames,
    skip extraction. This avoids the 'Train extracted so skip Test' issue.
    """
    os.makedirs(extract_root, exist_ok=True)

    if must_dir:
        expected_dir = os.path.join(extract_root, must_dir)
        if os.path.isdir(expected_dir):
            if glob(os.path.join(expected_dir, "**", "*.tif"), recursive=True):
                return

    if not os.path.isfile(zip_path):
        gdown.download(url, zip_path, quiet=False)

    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(extract_root)


def _has_frames(dir_path: str) -> bool:
    return bool(glob(os.path.join(dir_path, "**", "*.tif"), recursive=True))

def _find_split_root(search_root: str, split_name: str) -> str | None:
    """
    Recursively find a directory named 'Train' or 'Test' (case-insensitive)
    that actually contains *.tif frames (possibly in nested folders like Train001/…).
    """
    target = split_name.lower()
    for root, dirs, files in os.walk(search_root):
        if os.path.basename(root).lower() == target:
            if _has_frames(root):
                return root
    # Fallback: any directory containing frames and whose *children* look like Train###/Test###.
    # This catches zips with missing uppercase split folder.
    for root, dirs, files in os.walk(search_root):
        for d in dirs:
            if re.match(rf"{split_name}\d+", d, flags=re.IGNORECASE):
                seq_dir = os.path.join(root, d)
                if _has_frames(seq_dir):
                    return root
    return None
def ensure_ucsd_ped2_dataset(base_dir: str):
    """
    Download + extract Ped2 zips, then locate Train/Test roots even if the zip
    has extra wrapper folders. Returns (train_root, test_root).
    """
    train_zip = os.path.join(base_dir, "ucsd_ped2_train.zip")
    test_zip  = os.path.join(base_dir, "ucsd_ped2_test.zip")

    _ensure_zip_and_extract_ucsd(
        train_zip,
        _gdown_id_to_url(UCSD_PED2_TRAIN_FILE_ID),
        extract_root=base_dir,
        must_dir=os.path.join("UCSDped2", "Train"),
    )
    _ensure_zip_and_extract_ucsd(
        test_zip,
        _gdown_id_to_url(UCSD_PED2_TEST_FILE_ID),
        extract_root=base_dir,
        must_dir=os.path.join("UCSDped2", "Test"),
    )

    # Try expected layout first
    expected_train = os.path.join(base_dir, "UCSDped2", "Train")
    expected_test  = os.path.join(base_dir, "UCSDped2", "Test")

    def _has_frames(p: str) -> bool:
        return bool(glob(os.path.join(p, "**", "*.tif"), recursive=True))

    train_root = expected_train if os.path.isdir(expected_train) and _has_frames(expected_train) else None
    test_root  = expected_test  if os.path.isdir(expected_test)  and _has_frames(expected_test)  else None

    # Fallback: search anywhere
    def _find_split_root(search_root: str, split_name: str) -> str | None:
        target = split_name.lower()
        for root, dirs, _ in os.walk(search_root):
            if os.path.basename(root).lower() == target and _has_frames(root):
                return root
        for root, dirs, _ in os.walk(search_root):
            for d in dirs:
                if re.match(rf"{split_name}\d+", d, flags=re.IGNORECASE):
                    seq_dir = os.path.join(root, d)
                    if _has_frames(seq_dir):
                        return root
        return None

    if not train_root:
        train_root = _find_split_root(base_dir, "Train")
    if not test_root:
        test_root = _find_split_root(base_dir, "Test")

    if not train_root or not test_root:
        candidates = sorted(set(
            str(Path(p).parent) for p in glob(os.path.join(base_dir, "**", "*.tif"), recursive=True)
        ))
        sample = "\n  - " + "\n  - ".join(candidates[:15]) if candidates else " (no .tif found anywhere)"
        raise SystemExit(
            "Couldn't locate UCSD Ped2 Train/Test after extraction.\n"
            "Expected to find sequences like Train001/*.tif and Test001/*.tif under some Train/Test folder.\n"
            f"Sample of folders that contain .tif frames:{sample}"
        )

    return train_root, test_root


def _natural_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", os.path.basename(s))]

def _tif_dir_to_temp_video(tif_dir: str, out_dir: str, fps: int = DEFAULT_FPS) -> str:
    """
    Create an MP4 from a directory of .tif frames.
    Ensures frames are uint8 + 3-channel BGR and the same size.
    """
    os.makedirs(out_dir, exist_ok=True)
    frame_files = sorted(glob(os.path.join(tif_dir, "*.tif")), key=_natural_key)
    if not frame_files:
        raise SystemExit(f"No .tif frames in {tif_dir}")

    def _to_bgr_uint8(img: np.ndarray | None) -> np.ndarray | None:
        if img is None:
            return None

        # Convert bit depth to uint8 if needed (handles uint16/float)
        if img.dtype != np.uint8:
            if np.issubdtype(img.dtype, np.integer):
                maxv = np.iinfo(img.dtype).max
                img = (img.astype(np.float32) * (255.0 / maxv)).astype(np.uint8) if maxv > 0 else img.astype(np.uint8)
            else:
                img = np.clip(img * 255.0, 0, 255).astype(np.uint8)

        # Ensure exactly 3 channels
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.ndim == 3:
            c = img.shape[2]
            if c == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            elif c == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif c != 3:
                # Fallback: repeat first channel to 3
                img = np.repeat(img[:, :, :1], 3, axis=2)
        else:
            # Unexpected shape; fallback to a 3-channel view
            img = img.reshape(img.shape[0], img.shape[1], 1)
            img = np.repeat(img, 3, axis=2)

        return img

    # First frame defines (w, h)
    first_raw = cv2.imread(frame_files[0], cv2.IMREAD_UNCHANGED)
    first = _to_bgr_uint8(first_raw)
    if first is None:
        raise SystemExit(f"Failed to read first tif {frame_files[0]}")
    h, w = first.shape[:2]

    clip_name = os.path.basename(tif_dir.rstrip(os.sep))
    out_path = os.path.join(out_dir, f"{clip_name}.mp4")
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    vw = cv2.VideoWriter(out_path, fourcc, fps, (w, h))
    if not vw.isOpened():
        raise SystemExit(f"Failed to create video writer at {out_path}")

    vw.write(first)
    for f in frame_files[1:]:
        raw = cv2.imread(f, cv2.IMREAD_UNCHANGED)
        img = _to_bgr_uint8(raw)
        if img is None:
            continue
        if img.shape[0] != h or img.shape[1] != w:
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        vw.write(img)

    vw.release()

    # Sanity check: ensure the file is readable and not empty
    if not (os.path.isfile(out_path) and os.path.getsize(out_path) > 1000):
        raise SystemExit(f"Failed to write video {out_path} (size={os.path.getsize(out_path) if os.path.exists(out_path) else 0})")

    # Optional: verify decode
    cap = cv2.VideoCapture(out_path)
    ok, frm = cap.read()
    cap.release()
    if not ok or frm is None or (frm.ndim != 3 or frm.shape[2] != 3):
        raise SystemExit(f"Video written but cannot be decoded properly: {out_path}")

    return out_path



def _gt_masks_to_frame_labels(gt_dir: str) -> list[int]:
    mask_files = sorted(
        glob(os.path.join(gt_dir, "*.tif")) + glob(os.path.join(gt_dir, "*.bmp")),
        key=_natural_key,
    )
    labels = []
    for mf in mask_files:
        m = cv2.imread(mf, cv2.IMREAD_GRAYSCALE)
        labels.append(int((m is not None) and (m > 0).any()))
    return labels
# =============================================================================== 


# ------------------------- Avenue dataset utilities (SAFE for tests) -------------------------

AVENUE_TRAIN_FILE_ID = "1DfhKAszxs6zar0hOzRJEw46_R0fPsF2l"
AVENUE_TEST_FILE_ID  = "1-pKz6hSsLLc_0tJo4qa9zSf9Sg51uisI"


def _gdown_id_to_url(file_id: str) -> str:
    return f"https://drive.google.com/uc?id={file_id}"
# ---- Avenue extractor (used only by ensure_avenue_dataset) ----
def _ensure_zip_and_extract_avenue(zip_path: str, url: str, extract_dir: str):
    """
    For Avenue we expect .avi files under `extract_dir` after extraction.
    Skip if they already exist.
    """
    if os.path.isdir(extract_dir) and glob(os.path.join(extract_dir, "*.avi")):
        return

    os.makedirs(os.path.dirname(zip_path), exist_ok=True)

    if not os.path.isfile(zip_path):
        gdown.download(url, zip_path, quiet=False)

    # Most Avenue zips contain their own top-level folder; extract next to extract_dir
    os.makedirs(os.path.dirname(extract_dir), exist_ok=True)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(os.path.dirname(extract_dir))

def ensure_avenue_dataset(base_dir: str):
    """
    Ensures avenue_train.zip and avenue_test.zip are downloaded & extracted.
    Expected structure after extraction:
      base_dir/
        avenue_train/  *.avi
        avenue_test/   *.avi
    """
    train_zip = os.path.join(base_dir, "avenue_train.zip")
    test_zip  = os.path.join(base_dir, "avenue_test.zip")
    train_dir = os.path.join(base_dir, "avenue_train")
    test_dir  = os.path.join(base_dir, "avenue_test")

    _ensure_zip_and_extract_avenue(train_zip, _gdown_id_to_url(AVENUE_TRAIN_FILE_ID), train_dir)
    _ensure_zip_and_extract_avenue(test_zip,  _gdown_id_to_url(AVENUE_TEST_FILE_ID),  test_dir)

    return train_dir, test_dir


# ---------------- Project-only artifacts & speed helpers (SAFE for tests) ----------------

@dataclass
class ProjectArtifacts:
    project: str
    csv_filename: str
    routine_map_pkl: str
    bbox_dir: str
    od_video: str
    anomaly_video: str
    speed_model_pkl: str
    speed_events_csv: str

def _project_artifacts(project: str) -> ProjectArtifacts:
    p = project.lower()
    return ProjectArtifacts(
        project=p,
        csv_filename=f'{p}_tracked_objects.csv',
        routine_map_pkl=f'{p}_routine_map.pkl',
        bbox_dir=f'./bbox_images_{p}',
        od_video=f'{p}_object_detection.mp4',
        anomaly_video=f'{p}_anomaly_detection.mp4',
        speed_model_pkl=f'{p}_speed_model.pkl',
        speed_events_csv=f'{p}_speed_events.csv',
    )

def _ensure_dir(path: str):
    if not os.path.exists(path):
        os.mkdir(path)

def _bbox_to_centroid(bbox):
    # bbox = [x1, y1, x2, y2]
    x1, y1, x2, y2 = bbox
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

def _euclid(p, q):
    return math.hypot(p[0]-q[0], p[1]-q[1])

class SpeedState:
    """Stores previous centroid & smoothed speed per track_id (project-only)."""
    def __init__(self, alpha=0.4):
        self.prev = {}  # track_id -> {'centroid':(cx,cy), 'speed_pxps':float, 'smooth':float}
        self.alpha = alpha
        self.next_id = 0  # fallback id counter if tracker yields None

    def update(self, track_id, centroid, fps=DEFAULT_FPS):
        if track_id in self.prev:
            dpx = _euclid(centroid, self.prev[track_id]['centroid'])
            speed_pxps = dpx * fps
            smooth = self.alpha * speed_pxps + (1 - self.alpha) * self.prev[track_id]['smooth']
            self.prev[track_id] = {'centroid': centroid, 'speed_pxps': speed_pxps, 'smooth': smooth}
        else:
            self.prev[track_id] = {'centroid': centroid, 'speed_pxps': 0.0, 'smooth': 0.0}
        return self.prev[track_id]

class SpeedModel:
    """
    Learns 'normal' speed per class (and '_all_') from routine video.
    Uses robust stats: median + k * (1.4826 * MAD) as threshold.
    """
    def __init__(self, k=3.0):
        self.k = k
        self.samples = {}  # class -> list of speeds
        self.stats = {}    # class -> dict(median, mad, sigma, thr)

    def observe(self, obj_class: str, speed_value: float):
        if not np.isfinite(speed_value):
            return
        self.samples.setdefault('_all_', []).append(speed_value)
        self.samples.setdefault(obj_class, []).append(speed_value)

    def finalize(self):
        out = {}
        for cls, arr in self.samples.items():
            a = np.asarray(arr, dtype=np.float32)
            if a.size == 0:
                continue
            med = float(np.median(a))
            mad = float(np.median(np.abs(a - med)))
            sigma = float(1.4826 * mad) if mad > 0 else float(np.std(a) + 1e-6)
            thr = float(med + self.k * sigma)
            out[cls] = {'median': med, 'mad': mad, 'sigma': sigma, 'thr': thr}
        self.stats = out
        return out

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump({'k': self.k, 'stats': self.stats}, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            data = pickle.load(f)
        m = SpeedModel(k=data.get('k', 3.0))
        m.stats = data['stats']
        return m

    def predict(self, obj_class: str, speed_value: float):
        # choose class stats if present; else fall back to '_all_'
        st = self.stats.get(obj_class, self.stats.get('_all_', None))
        if st is None:
            return False, 0.0, None  # no model
        sigma = max(st['sigma'], 1e-6)
        z = (speed_value - st['median']) / sigma
        is_anom = speed_value > st['thr']
        return bool(is_anom), float(z), st

def init_system_project(video_path, project_name: str):
    # Separate YOLO instance & tracker for project flows (does NOT affect tests)
    model = YOLO('yolov8n.pt')  # switch to 'yolov8s.pt' if you want steadier boxes
    results = model.track(video_path, stream=True, tracker="bytetrack.yaml")

    arts = _project_artifacts(project_name)
    _ensure_dir(arts.bbox_dir)

    # Fresh CSV with speed & anomaly fields (different from tests' tracked_objects.csv)
    csv_header = [
        'bbox', 'track_id', 'object_name', 'time_date', 'bbox_image_path',
        'confidence', 'score', 'tag',
        'centroid_x', 'centroid_y', 'speed_pxps', 'speed_smooth_pxps',
        'speed_anomaly', 'speed_z'
    ]
    if os.path.isfile(arts.csv_filename):
        os.remove(arts.csv_filename)
    pd.DataFrame(columns=csv_header).to_csv(arts.csv_filename, index=False)

    # Fresh events file
    if os.path.isfile(arts.speed_events_csv):
        os.remove(arts.speed_events_csv)
    pd.DataFrame(columns=['frame_start','frame_end','track_id','object_name','max_speed','mean_speed']).to_csv(
        arts.speed_events_csv, index=False
    )

    frame_counter = 0
    return arts, results, frame_counter

def track_objects_with_speed(result, bboxes, labels, confidences, tracked_objects, bbox_path, speed_state: SpeedState, fps=DEFAULT_FPS):
    # Robust ID source
    if result.boxes.id is not None:
        current_ids = result.boxes.id.cpu().numpy().tolist()
    else:
        current_ids = list(range(speed_state.next_id, speed_state.next_id + len(bboxes)))
        speed_state.next_id += len(bboxes)

    for index, bbox in enumerate(bboxes):
        x1, y1, x2, y2 = map(int, bbox)
        track_id = int(current_ids[index])
        object_name = labels[index]
        time_date = datetime.datetime.now().strftime('%Y-%m-%d__%H_%M_%S_%f')
        confidence = float(np.max(confidences[index]))

        # Crop save
        bbox_image_path = os.path.join(bbox_path, f'{track_id}_{time_date}.jpg')
        crop = result.orig_img[y1:y2, x1:x2, :]
        if crop.size > 0:
            crop = cv2.resize(crop, (72, 72))
            cv2.imwrite(bbox_image_path, crop)

        # Speed update
        cx, cy = _bbox_to_centroid([x1, y1, x2, y2])
        sp = speed_state.update(track_id, (cx, cy), fps=fps)

        # Fill dict
        tracked_objects[track_id] = {
            'bbox': [x1, y1, x2, y2],
            'track_id': track_id,
            'object_name': object_name,
            'time_date': time_date,
            'bbox_image_path': bbox_image_path,
            'confidence': confidence,
            'score': np.nan,                 # anomaly score from your log-likelihood step
            'tag': '',                       # not used here
            'centroid_x': cx,
            'centroid_y': cy,
            'speed_pxps': sp['speed_pxps'],
            'speed_smooth_pxps': sp['smooth'],
            'speed_anomaly': 0,              # to be set in anomaly loop
            'speed_z': 0.0,                  # to be set in anomaly loop
        }
    return tracked_objects

def save_tracked_objects_to_csv_project(tracked_objects, csv_filename):
    # Nothing to save this frame (e.g., no detections)
    if not tracked_objects:
        return

    df = pd.DataFrame(list(tracked_objects.values()))

    # Be defensive: only format if bbox exists and is list-like
    if 'bbox' in df.columns:
        def _fmt_bbox(b):
            # already a list/tuple/np array
            if isinstance(b, (list, tuple, np.ndarray)):
                return str([int(v) for v in b])
            # stringified like "[x1, y1, x2, y2]"
            s = str(b).strip()
            if s.startswith('[') and s.endswith(']'):
                try:
                    nums = [int(float(v)) for v in s[1:-1].split(',')]
                    return str(nums)
                except Exception:
                    return s
            return s
        df['bbox'] = df['bbox'].apply(_fmt_bbox)

    df.to_csv(csv_filename, mode='a', header=False, index=False)


def build_speed_model_from_videos(video_paths, out_model_path, tracker="bytetrack.yaml"):
    """
    Builds a robust speed model from a list of 'normal' videos.
    Saves to out_model_path (pkl).
    """
    # YOLO tracker instance (kept separate from tests)
    model = YOLO('yolov8n.pt')
    sp_state = SpeedState(alpha=0.4)
    builder = SpeedModel(k=3.0)

    for vp in video_paths:
        try:
            results = model.track(vp, stream=True, tracker=tracker)
        except Exception as e:
            print(f"[WARN] failed opening {vp}: {e}")
            continue

        for result in results:
            # detect
            bboxes, labels, confidences = detect_objects(result)
            # track+speed (we don't need CSV here, just observations)
            tracked_objects = {}
            tracked_objects = track_objects_with_speed(
                result, bboxes, labels, confidences, tracked_objects,
                bbox_path="./bbox_images_avenue_tmp", speed_state=sp_state, fps=DEFAULT_FPS
            )
            for t in tracked_objects.values():
                builder.observe(t['object_name'], t['speed_smooth_pxps'])

    os.makedirs(os.path.dirname(out_model_path) or ".", exist_ok=True)
    builder.finalize()
    builder.save(out_model_path)
    print(f"[Avenue] Saved speed model → {out_model_path}")


def run_speed_anomaly_on_videos(video_paths, speed_model_path, out_root=".", tracker="bytetrack.yaml", tag="avenue_test"):
    """
    Runs speed-based anomaly detection on a list of videos using a prebuilt speed model.
    Writes per-video CSVs and events under out_root.
    """
    if not os.path.isfile(speed_model_path):
        raise SystemExit(f"Missing speed model at {speed_model_path}. Run Avenue train first.")

    speed_model = SpeedModel.load(speed_model_path)
    model = YOLO('yolov8n.pt')

    os.makedirs(out_root, exist_ok=True)

    for vp in video_paths:
        base = os.path.splitext(os.path.basename(vp))[0]
        csv_path   = os.path.join(out_root, f"{tag}_{base}_tracked.csv")
        events_path= os.path.join(out_root, f"{tag}_{base}_events.csv")
        video_out  = os.path.join(out_root, f"{tag}_{base}_anomaly.mp4")

        # fresh CSV headers
        pd.DataFrame(columns=[
            'frame','bbox','track_id','object_name','time_date','bbox_image_path',
            'confidence','score','tag','centroid_x','centroid_y',
            'speed_pxps','speed_smooth_pxps','speed_anomaly','speed_z'
        ]).to_csv(csv_path, index=False)

        pd.DataFrame(columns=[
            'frame_start','frame_end','track_id','object_name','max_speed','mean_speed'
        ]).to_csv(events_path, index=False)

        try:
            results = model.track(vp, stream=True, tracker=tracker)
        except Exception as e:
            print(f"[WARN] failed opening {vp}: {e}")
            continue

        # output writer
        h = w = None
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = None

        sp_state = SpeedState(alpha=0.4)
        min_sustain_frames = 5
        active_events = {}
        sustain = {}

        frame_idx = 0

        def _flush_event(tid, end_frame):
            ev = active_events.pop(tid, None)
            if not ev: return
            row = {
                'frame_start': ev['start'],
                'frame_end': end_frame,
                'track_id': tid,
                'object_name': ev['object_name'],
                'max_speed': np.max(ev['speeds']) if ev['speeds'] else 0.0,
                'mean_speed': float(np.mean(ev['speeds'])) if ev['speeds'] else 0.0,
            }
            pd.DataFrame([row]).to_csv(events_path, mode='a', header=False, index=False)

        for result in results:
            frame_idx += 1

            if h is None:
                h, w, _ = result.orig_img.shape
                out = cv2.VideoWriter(video_out, fourcc, DEFAULT_FPS, (w, h))

            bboxes, labels, confidences = detect_objects(result)
            tracked_objects = {}
            tracked_objects = track_objects_with_speed(
                result, bboxes, labels, confidences, tracked_objects,
                bbox_path="./bbox_images_avenue_tmp", speed_state=sp_state, fps=DEFAULT_FPS
            )

            # flag speed anomaly & write CSV rows
            rows = []
            for tid, t in tracked_objects.items():
                is_anom, z, _st = speed_model.predict(t['object_name'], t['speed_smooth_pxps'])
                t['speed_anomaly'] = int(is_anom)
                t['speed_z'] = float(z)

                # CSV row with frame index
                row = dict(t)
                row['frame'] = frame_idx
                rows.append(row)

                # simple event logic
                if is_anom:
                    sustain[tid] = sustain.get(tid, 0) + 1
                    if sustain[tid] >= min_sustain_frames:
                        if tid not in active_events:
                            active_events[tid] = {
                                'start': frame_idx - min_sustain_frames + 1,
                                'speeds': [],
                                'object_name': t['object_name']
                            }
                        active_events[tid]['speeds'].append(float(t['speed_smooth_pxps']))
                else:
                    sustain[tid] = 0
                    if tid in active_events:
                        _flush_event(tid, frame_idx - 1)

            if rows:
                df = pd.DataFrame(rows)
                # format bbox field
                if 'bbox' in df.columns:
                    def _fmt(b):
                        if isinstance(b, (list, tuple, np.ndarray)):
                            return str([int(v) for v in b])
                        return str(b)
                    df['bbox'] = df['bbox'].apply(_fmt)
                df.to_csv(csv_path, mode='a', header=False, index=False)

            # (optional) render output frame — here we just copy the original result
            out.write(result.plot())

        # flush remaining events
        for tid in list(active_events.keys()):
            _flush_event(tid, frame_idx)

        if out: out.release()
        print(f"[Avenue] Wrote: {csv_path} , {events_path} , {video_out}")

def build_speed_model_ucsd_ped2(train_root: str, out_model_path: str, fps: int = DEFAULT_FPS):
    """
    Builds a robust speed model from UCSD Ped2 TrainXXX folders.
    """
    model = YOLO('yolov8n.pt')
    sp_state = SpeedState(alpha=0.4)
    builder = SpeedModel(k=3.0)

    temp_dir = os.path.join(train_root, "_temp_ucsd_videos")
    os.makedirs(temp_dir, exist_ok=True)

    train_clips = sorted(glob(os.path.join(train_root, "Train*")), key=_natural_key)
    if not train_clips:
        raise SystemExit(f"No TrainXXX dirs found under {train_root}")

    for clip_dir in train_clips:
        try:
            vid = _tif_dir_to_temp_video(clip_dir, temp_dir, fps=fps)
        except Exception as e:
            print(f"[UCSD] Skipping {clip_dir}: {e}")
            continue

        try:
            results = model.track(vid, stream=True, tracker="bytetrack.yaml")
        except Exception as e:
            print(f"[UCSD] Tracker failed on {vid}: {e}")
            continue

        for result in results:
            bboxes, labels, confidences = detect_objects(result)
            tracked_objects = {}
            tracked_objects = track_objects_with_speed(
                result, bboxes, labels, confidences, tracked_objects,
                bbox_path="./bbox_images_ucsd_tmp", speed_state=sp_state, fps=fps
            )
            for t in tracked_objects.values():
                builder.observe(t['object_name'], t['speed_smooth_pxps'])

    builder.finalize()
    os.makedirs(os.path.dirname(out_model_path) or ".", exist_ok=True)
    builder.save(out_model_path)
    print(f"[UCSD] Saved speed model → {out_model_path}")

    # Clean temp videos
    try:
        shutil.rmtree(temp_dir)
    except Exception:
        pass


def run_speed_anomaly_ucsd_ped2(test_root: str, speed_model_path: str, out_root="ucsd_ped2_outputs", fps: int = DEFAULT_FPS):
    """
    For each TestXXX folder (and its TestXXX_gt), builds a temp mp4, runs speed anomalies,
    writes:
      - ucsd_ped2_<clip>_tracked.csv  (per-object, per-frame with speed_anomaly)
      - ucsd_ped2_<clip>_events.csv   (sustained anomalies)
      - ucsd_ped2_<clip>_anomaly.mp4  (annotated)
      - ucsd_ped2_metrics.csv (aggregated per-clip frame-F1/precision/recall)
    """
    if not os.path.isfile(speed_model_path):
        raise SystemExit(f"[UCSD] Missing speed model at {speed_model_path}. Run train first.")

    speed_model = SpeedModel.load(speed_model_path)
    model = YOLO('yolov8n.pt')
    os.makedirs(out_root, exist_ok=True)

    temp_dir = os.path.join(test_root, "_temp_ucsd_videos")
    os.makedirs(temp_dir, exist_ok=True)

    metrics_rows = []

    test_clips = sorted(glob(os.path.join(test_root, "Test*")), key=_natural_key)
    # filter out *_gt folders from the list we treat as frames dir
    test_clips = [d for d in test_clips if not d.endswith("_gt")]

    for clip_dir in test_clips:
        clip_name = os.path.basename(clip_dir)
        gt_dir = clip_dir + "_gt"
        has_gt = os.path.isdir(gt_dir)

        csv_path    = os.path.join(out_root, f"ucsd_ped2_{clip_name}_tracked.csv")
        events_path = os.path.join(out_root, f"ucsd_ped2_{clip_name}_events.csv")
        video_out   = os.path.join(out_root, f"ucsd_ped2_{clip_name}_anomaly.mp4")

        pd.DataFrame(columns=[
            'frame','bbox','track_id','object_name','time_date','bbox_image_path',
            'confidence','score','tag','centroid_x','centroid_y',
            'speed_pxps','speed_smooth_pxps','speed_anomaly','speed_z'
        ]).to_csv(csv_path, index=False)
        pd.DataFrame(columns=[
            'frame_start','frame_end','track_id','object_name','max_speed','mean_speed'
        ]).to_csv(events_path, index=False)

        # make temp video
        try:
            vid = _tif_dir_to_temp_video(clip_dir, temp_dir, fps=fps)
        except Exception as e:
            print(f"[UCSD] Skipping {clip_dir}: {e}")
            continue

        try:
            results = model.track(vid, stream=True, tracker="bytetrack.yaml")
        except Exception as e:
            print(f"[UCSD] Tracker failed on {vid}: {e}")
            continue

        h = w = None
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = None

        sp_state = SpeedState(alpha=0.4)
        min_sustain_frames = 5
        active_events, sustain = {}, {}

        frame_idx = 0
        frame_pred_any = {}  # frame -> 0/1 (any speed anomaly in frame)

        def _flush_event(tid, end_frame):
            ev = active_events.pop(tid, None)
            if not ev: return
            row = {
                'frame_start': ev['start'],
                'frame_end': end_frame,
                'track_id': tid,
                'object_name': ev['object_name'],
                'max_speed': np.max(ev['speeds']) if ev['speeds'] else 0.0,
                'mean_speed': float(np.mean(ev['speeds'])) if ev['speeds'] else 0.0,
            }
            pd.DataFrame([row]).to_csv(events_path, mode='a', header=False, index=False)

        for result in results:
            frame_idx += 1
            if h is None:
                h, w, _ = result.orig_img.shape
                out = cv2.VideoWriter(video_out, fourcc, fps, (w, h))

            bboxes, labels, confidences = detect_objects(result)
            tracked_objects = {}
            tracked_objects = track_objects_with_speed(
                result, bboxes, labels, confidences, tracked_objects,
                bbox_path="./bbox_images_ucsd_tmp", speed_state=sp_state, fps=fps
            )

            rows = []
            frame_has_anom = 0
            for tid, t in tracked_objects.items():
                is_anom, z, _st = speed_model.predict(t['object_name'], t['speed_smooth_pxps'])
                t['speed_anomaly'] = int(is_anom)
                t['speed_z'] = float(z)
                frame_has_anom |= int(is_anom)

                row = dict(t)
                row['frame'] = frame_idx
                rows.append(row)

                # event logic
                if is_anom:
                    sustain[tid] = sustain.get(tid, 0) + 1
                    if sustain[tid] >= min_sustain_frames:
                        if tid not in active_events:
                            active_events[tid] = {
                                'start': frame_idx - min_sustain_frames + 1,
                                'speeds': [],
                                'object_name': t['object_name']
                            }
                        active_events[tid]['speeds'].append(float(t['speed_smooth_pxps']))
                else:
                    sustain[tid] = 0
                    if tid in active_events:
                        _flush_event(tid, frame_idx - 1)

            frame_pred_any[frame_idx] = frame_has_anom

            if rows:
                df = pd.DataFrame(rows)
                if 'bbox' in df.columns:
                    def _fmt(b):
                        if isinstance(b, (list, tuple, np.ndarray)):
                            return str([int(v) for v in b])
                        return str(b)
                    df['bbox'] = df['bbox'].apply(_fmt)
                df.to_csv(csv_path, mode='a', header=False, index=False)

            out.write(result.plot())

        # flush remaining events
        for tid in list(active_events.keys()):
            _flush_event(tid, frame_idx)

        if out: out.release()
        print(f"[UCSD] Wrote: {csv_path} , {events_path} , {video_out}")

        # ---- Optional: evaluate vs GT frame labels
        if has_gt:
            gt = _gt_masks_to_frame_labels(gt_dir)
            # align lengths
            max_f = min(len(gt), max(frame_pred_any.keys()) if frame_pred_any else 0)
            y_true = np.array(gt[:max_f], dtype=int)
            y_pred = np.array([frame_pred_any.get(i+1, 0) for i in range(max_f)], dtype=int)

            tp = int(((y_true == 1) & (y_pred == 1)).sum())
            fp = int(((y_true == 0) & (y_pred == 1)).sum())
            fn = int(((y_true == 1) & (y_pred == 0)).sum())
            precision = tp / (tp + fp + 1e-9)
            recall    = tp / (tp + fn + 1e-9)
            f1        = 2 * precision * recall / (precision + recall + 1e-9)
            metrics_rows.append({
                'clip': clip_name, 'frames_eval': max_f,
                'tp': tp, 'fp': fp, 'fn': fn,
                'precision': precision, 'recall': recall, 'f1': f1
            })

    # save summary metrics
    if metrics_rows:
        pd.DataFrame(metrics_rows).to_csv(os.path.join(out_root, "ucsd_ped2_metrics.csv"), index=False)

    # Clean temp videos
    try:
        shutil.rmtree(temp_dir)
    except Exception:
        pass

def run_main_routine_loop_project(video_path, project_name):
    arts, results, frame_counter = init_system_project(video_path, project_name)
    speed_state = SpeedState(alpha=0.4)
    speed_model_builder = SpeedModel(k=3.0)  # robust 3-sigma equivalent

    routine_map = None
    out = None

    for result in results:
        frame_counter += 1
        tracked_objects = {}

        if frame_counter == 1:
            h, w, _ = result.orig_img.shape
            cv2.imwrite(f'{arts.project}_background.png', result.orig_img)
            routine_map = np.ones((h, w), dtype=np.float32)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(arts.od_video, fourcc, DEFAULT_FPS, (w, h))

        # Detect & track with speed
        bboxes, labels, confidences = detect_objects(result)
        tracked_objects = track_objects_with_speed(
            result, bboxes, labels, confidences, tracked_objects, arts.bbox_dir, speed_state, fps=DEFAULT_FPS
        )

        # Observe speeds to build model
        for t in tracked_objects.values():
            speed_model_builder.observe(t['object_name'], t['speed_smooth_pxps'])

        # Save CSV
        save_tracked_objects_to_csv_project(tracked_objects, arts.csv_filename)

        # Build routine map frame & write
        routine_map, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, w, h)
        out.write(cv2.cvtColor((detection_frame * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Save routine map and speed model
    with open(arts.routine_map_pkl, 'wb') as f:
        pickle.dump(routine_map, f)
    speed_model_builder.finalize()
    speed_model_builder.save(arts.speed_model_pkl)

    if out: out.release()
    cv2.destroyAllWindows()


def run_main_anomaly_loop_project(video_path, project_name):
    arts, results, frame_counter = init_system_project(video_path, project_name)
    speed_state = SpeedState(alpha=0.4)

    # Load per-project routine map
    if not os.path.exists(arts.routine_map_pkl):
        first = next(results)
        h, w, _ = first.orig_img.shape
        routine_map = np.ones((h, w), dtype=np.float32)
        routine_map[0, 0] = 10
        results = iter([first, *list(results)])
    else:
        with open(arts.routine_map_pkl, 'rb') as f:
            routine_map = pickle.load(f)

    # Load speed model (if missing, we still run but without flags)
    speed_model = SpeedModel(k=3.0)
    if os.path.exists(arts.speed_model_pkl):
        speed_model = SpeedModel.load(arts.speed_model_pkl)

    out = None

    # simple event aggregator to avoid flicker
    min_sustain_frames = 5  # require 5 consecutive anomalous frames to start an event
    active_events = {}  # track_id -> {'start':frame, 'speeds':[], 'object_name':str}

    def _flush_event(tid, end_frame):
        ev = active_events.pop(tid, None)
        if not ev: return
        row = {
            'frame_start': ev['start'],
            'frame_end': end_frame,
            'track_id': tid,
            'object_name': ev['object_name'],
            'max_speed': np.max(ev['speeds']) if ev['speeds'] else 0.0,
            'mean_speed': float(np.mean(ev['speeds'])) if ev['speeds'] else 0.0,
        }
        pd.DataFrame([row]).to_csv(arts.speed_events_csv, mode='a', header=False, index=False)

    sustain_counters = {}  # track_id -> consecutive anomalous frames

    for result in results:
        frame_counter += 1
        tracked_objects = defaultdict(dict)

        if frame_counter == 1:
            h, w, _ = result.orig_img.shape
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(arts.anomaly_video, fourcc, DEFAULT_FPS, (w, h))

        # Detect & track with speed
        bboxes, labels, confidences = detect_objects(result)
        tracked_objects = track_objects_with_speed(
            result, bboxes, labels, confidences, tracked_objects, arts.bbox_dir, speed_state, fps=DEFAULT_FPS
        )

        # Anomaly scoring (existing log-likelihood)
        tracked_objects = anomaly_detection(tracked_objects, routine_map, result, height=h, width=w, out=out)

        # Speed anomaly flagging + event aggregation
        for tid, t in tracked_objects.items():
            is_anom, z, st = speed_model.predict(t['object_name'], t['speed_smooth_pxps'])
            t['speed_anomaly'] = int(is_anom)
            t['speed_z'] = float(z)

            # Event logic (sustained anomalies)
            if is_anom:
                sustain_counters[tid] = sustain_counters.get(tid, 0) + 1
                if sustain_counters[tid] >= min_sustain_frames:
                    if tid not in active_events:
                        active_events[tid] = {'start': frame_counter - min_sustain_frames + 1,
                                              'speeds': [], 'object_name': t['object_name']}
                    active_events[tid]['speeds'].append(float(t['speed_smooth_pxps']))
            else:
                sustain_counters[tid] = 0
                if tid in active_events:
                    _flush_event(tid, frame_counter - 1)

        # Save per-frame rows with speed flags
        save_tracked_objects_to_csv_project(tracked_objects, arts.csv_filename)

        # OPTIONAL: draw speed text / red box for anomaly (commented to keep batch mode clean)
        # for t in tracked_objects.values():
        #     x1, y1, x2, y2 = eval(t['bbox']) if isinstance(t['bbox'], str) else t['bbox']
        #     label = f"{t['speed_smooth_pxps']:.0f}px/s"
        #     color = (0, 0, 255) if t['speed_anomaly'] else (255, 255, 255)
        #     cv2.putText(result.orig_img, label, (x1, max(0, y1-6)),
        #                 cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Flush any remaining active events at end-of-video
    for tid in list(active_events.keys()):
        _flush_event(tid, frame_counter)

    if out: out.release()
    cv2.destroyAllWindows()


def build_detections_and_routine_map(tracked_objects, routine_map, width, height):

    # initialize the detection frame to zeros
    detection_frame = np.zeros((height, width))

    # go over all the tracked objects
    for track_object_index in tracked_objects.keys():

        # extract the x_upper_left, y_upper_left, x_lower_right, y_lower_right from the tracked_objects dictionary bbox key
        (x_upper_left, y_upper_left, x_lower_right, y_lower_right) = tracked_objects[track_object_index]['bbox']

        # calculate w and h
        h = y_lower_right - y_upper_left
        w = x_lower_right - x_upper_left

         # set the current detection as np.ones by the size w,h
        detection = np.ones((h, w))

        # create the detection frame by adding the detection at location x,y
        detection_frame[y_upper_left :y_lower_right, x_upper_left: x_lower_right] += detection

        # create the routine map frame by adding the detection at location x,y
        routine_map[y_upper_left :y_lower_right, x_upper_left: x_lower_right] += detection

    return routine_map, detection_frame

def run_main_routine_loop(video_path):

    # initialize the csv_filename, results, bbox_path, fame_counter variables
    csv_filename, results, bbox_path, fame_counter = init_system(video_path)

    for result in results:
        # Initialize dictionary to store tracked objects
        tracked_objects = {}

        # try to Read next frame from the video if fail than break
        try:
            next(results)
            fame_counter += 1
        except Exception as e:
            print(e)
            break

        # if first frame then
        if fame_counter == 1:
            # ---------------------------------------------------------lab3---------------------------------------------------
            # get the width and height from the shape of result.orig_img
            height, width, channels = [0, 0, 0]
            height, width, channels = result.orig_img.shape

            # save the first frame from result.orig_img as 'background.png'  using cv2.imwwrite
            cv2.imwrite('background.png', result.orig_img)

            # Initialize routine routine_map as a fame of ones
            routine_map = np.ones((height, width), dtype=np.float32)

            # Initialize video writer for anomaly_detection.mp4  width and height to be same as the video input
            fps = 30
            width = int(width)
            height = int(height)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('object_detection.mp4', fourcc, fps, (width, height))

        # Detect objects
        bboxes, labels, confidences = detect_objects(result)

        # Track objects
        tracked_objects = track_objects(result, bboxes, labels, confidences, tracked_objects, bbox_path)

        # # Save tracked objects to CSV
        save_tracked_objects_to_csv(tracked_objects, csv_filename)

        # build routine map
        routine_map, detection_frame = build_detections_and_routine_map(tracked_objects, routine_map, width, height)

        # multiply detection_frame by 255 and convert it to uint8 and to RGB
        output_frame = cv2.cvtColor((detection_frame*255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


        # show results (original frame, detection fame, noamalized routine_map as colormap_jet  # keep in comment for github
        # cv2.imshow('Frame', result.plot())
        # cv2.imshow('Detections', output_frame)
        routine_map_display = (routine_map/np.max(routine_map)*255).astype(np.uint8)
        routine_map_display = cv2.applyColorMap(routine_map_display, cv2.COLORMAP_JET)
        # cv2.imshow('routine map', routine_map_display)

        # save detection frame
        out.write(output_frame)

        # is pressed escape than break
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Save routine_map.pkl
    with open('routine_map.pkl', 'wb') as f:
        pickle.dump(routine_map, f)

    # release the output video
    out.release()

    # Close all windows
    cv2.destroyAllWindows()
pass

def anomaly_detection(tracked_objects, routine_map, result, height=None, width=None, out=None):

    # Create probability map (normalized routine map by dividing each pixel by its maximum global value)
    probability_map = routine_map/np.max(routine_map)
    # probability_map[probability_map==0]=1

    # create  the detection frame and send a copy of the routine map to prevent contamination
    _, detection_frame = build_detections_and_routine_map(tracked_objects, copy.deepcopy(routine_map), width, height)

    # create prediction_map as a multiplication between normalized motion frame and probability map
    prediction_map = detection_frame*probability_map

    # set pixel to 1 if prediction_map is equal to zero
    prediction_map[prediction_map==0]=1

    # create log_likelihood_map by the following formula 10*logarithm(prediction map)
    log_likelihood_map = -np.log(prediction_map)

    # # perform noise removal by morphological filters kernel_size_open = (3, 3) kernel_size_close = (10, 10)
    # kernel_open = np.ones((3, 3), np.float64)
    # kernel_close = np.ones((10, 10), np.float64)
    # log_likelihood_map = cv2.morphologyEx(log_likelihood_map, cv2.MORPH_OPEN, kernel_open)
    # log_likelihood_map = cv2.morphologyEx(log_likelihood_map, cv2.MORPH_CLOSE, kernel_close)

    # go over all the tracked objects keys
    for track_object_index in tracked_objects.keys():

        # extract bounding box data
        (x_upper_left, y_upper_left, x_lower_right, y_lower_right) = tracked_objects[track_object_index]['bbox']

        # calculate score as the mean score inside the bounding box
        score = np.mean(log_likelihood_map[y_upper_left :y_lower_right, x_upper_left: x_lower_right])

        # add the score to the tracked objects
        tracked_objects[track_object_index]['score'] = score
    # perform threshold on the log_likelihood_map (smaller than 2) equal to zero
    log_likelihood_map[log_likelihood_map < 2] = 0

    # create output frame by setting each pixel larger than zero to 255 and as uint8
    output_frame = ((log_likelihood_map > 0) * 255).astype(np.uint8)

    # write output video frame
    output_frame = cv2.cvtColor(output_frame, cv2.COLOR_GRAY2BGR)
    out.write(output_frame)

    # show results
    #cv2.imshow('Frame', result.plot())
    #cv2.imshow('anomaly frame', output_frame)

    return tracked_objects

def save_tracked_objects_to_csv(tracked_objects, csv_filename=None):

    tracked_objects_df = pd.DataFrame(tracked_objects.values())
    tracked_objects_df.to_csv(csv_filename, mode='a', header=False, index=False)


def run_main_anomaly_loop(video_name_routine=None):
    csv_filename, results, bbox_path, frame_counter = init_system(video_name_routine)

    if os.path.exists('routine_map.pkl')==False:
        result = next(results)
        routine_map = np.ones((result[0].orig_img.shape[0], result[0].orig_img.shape[1]), dtype=np.float32)
        routine_map[0,0] = 10
    else:
        # Read routine_map from routine_map.pkl
        with open('routine_map.pkl', 'rb') as f:
            routine_map = pickle.load(f)

    for result in results:
        # Initialize dictionary to store tracked objects
        tracked_objects = defaultdict(dict)

        # try to Read next frame from the video if fail than break
        try:
            next(results)
            frame_counter += 1
        except Exception as e:
            print(e)
            break

        if frame_counter == 1:

            # get the height, and width, from the original frame
            height, width, channels = result.orig_img.shape

            # Initialize video writer for anomaly_detection.mp4  width and height to be same as the video input
            fps = 30
            width = int(width)
            height = int(height)
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter('anomaly_detection.mp4', fourcc, fps, (width, height))
        # Detect objects
        bboxes, labels, confidences = detect_objects(result)

        # Track objects
        tracked_objects = track_objects(result, bboxes, labels, confidences, tracked_objects, bbox_path)

        # detect anomaly
        tracked_objects = anomaly_detection(tracked_objects, routine_map, result, height=height, width=width, out=out)

        # append the new tracked_objects data frame to the CSV file. no need to save header and index
        save_tracked_objects_to_csv(tracked_objects, csv_filename=csv_filename)

        # if pressed escape than break
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release video capture and writer
    out.release()

    # Close all windows
    cv2.destroyAllWindows()

    pass


def download_missing_video_files(video_link=None,
                                 video_name_routine=None):
    if not os.path.exists(video_name_routine):
        gdown.download(video_link, video_name_routine)
    pass


def detect_objects(result):
    # Extract bounding box coordinates (x,y,x,y), labels, and confidences
    bboxes = result.boxes.xyxy.numpy().astype(np.uint16).tolist() # The boxes in [x_upper_right, y_upper_right, x_lower_left, y_lower_left] format
    labels = [result.names[name] for name in result.boxes.cls.numpy().tolist()]
    confidences = result.boxes.conf.numpy().tolist()
    return bboxes, labels, confidences


def track_objects(result, bboxes, labels, confidences, tracked_objects, bbox_path):

    # extract the current_ids from the result,boxes.id only if its not None!!!
    if result.boxes.id is not None:
        current_ids = result.boxes.id.numpy().tolist()
    else:
        current_ids = -1

    # go over all the bboxes
    for index, bbox in enumerate(bboxes):
        # extract x_upper_left, y_upper_left, x_lower_right, y_lower_right from the bounding box as numpy to list
        (x_upper_left, y_upper_left, x_lower_right, y_lower_right) = map(int, bbox)

        # Extract tracked object information (track_id, object_name, time_date, confidence)
        track_id = current_ids[index]
        object_name = labels[index]
        time_date = datetime.datetime.now().strftime('%Y-%m-%d__%H_%M_%S_%f')
        confidence = confidences[index]

        # bounding box image name is the track_id_time_date.jpg
        bbox_image_path = os.path.join(bbox_path, f'{track_id}_{time_date}.jpg')

        # crop the bounding box from the frame
        output_image = result.orig_img[y_upper_left:y_lower_right, x_upper_left:x_lower_right,:]
        # resize the bounding box to 72X72 pixels
        output_image = cv2.resize(output_image, (72, 72))
        # Save bounding box image to the bbox_image_path
        cv2.imwrite(bbox_image_path, output_image)

        # Add tracked track_id, object_name, time_date, confidence to a tracked_objects dictionary with the track_id as its key
        tracked_objects[track_id] = {
            'bbox': bbox,
            'track_id': track_id,
            'object_name': object_name,
            'time_date': time_date,
            'bbox_image_path': bbox_image_path,
            'confidence': np.max(confidence)
        }
    return tracked_objects


def init_system(video_path):
    # Initialize YOLOv8 model
    model = YOLO('yolov8n.pt')

    # set path for the bounding box images as ./bbox_images and create if doesn't exists
    bbox_path = './bbox_images'
    if not os.path.exists(bbox_path):
        os.mkdir(bbox_path)

    # set the results to be the model.track of the video_path with stream=True
    results = model.track(video_path, stream=True)
    ######################## tracker + detector + recognizer #############################

    # current_date is the current date
    current_date = datetime.datetime.now().strftime('%Y-%m-%d')

    # csv file name is current_date_tracked_objects.csv
    csv_filename = f'tracked_objects.csv'

    # create a list of csv_header with the following  'bbox', 'track_id', 'object_name', 'time_date', 'confidence',
    # 'bbox_image_path', 'score', 'tag'
    csv_header = ['bbox', 'track_id', 'object_name', 'time_date', 'bbox_image_path', 'confidence', 'score','tag']

    # Create a csv if not exists using pandas dataframe to_csv function on the csv_header list
    if Path(csv_filename).is_file():
        os.remove(csv_filename)
    pd.DataFrame(columns=csv_header).to_csv(csv_filename, index=False)

    # set the frame_counter to zero
    fame_counter = 0

    return csv_filename, results, bbox_path, fame_counter

#--------------------------------- Lab 2 -----------------------------------------
def hello_world():
    print('Hello World!')

# define a function named hello_world
# (3)
# print "hello world!"

# (4) go to the git repo and find the problem!!!

# (5)change the code such that you will get 100 in your grade!
#--------------------------------- Lab 2 -----------------------------------------
if __name__ == "__main__":
    import argparse
    from glob import glob

    parser = argparse.ArgumentParser(description="Run CV pipeline")

    # ---------------------------- MODES ----------------------------
    parser.add_argument(
        "--mode",
        choices=["tests", "project", "project-one", "avenue", "ucsd-ped2"],
        default="tests",
        help=(
            "tests = run routine_frame+test1 (same as your assignments/tests); "
            "project = run all scenes (grass, concrete, hall) with speed detection; "
            "project-one = run a single scene (use --scene); "
            "avenue = download Avenue (Drive zips), train speed model on train split, "
            "and/or run speed anomalies on test split; "
            "ucsd-ped2 = download UCSD Ped2 (Drive zips), train on TrainXXX, "
            "and run speed anomalies on TestXXX using GT masks for frame metrics."
        ),
    )

    # ------------------------- PROJECT ARGS ------------------------
    parser.add_argument(
        "--scene",
        choices=["grass", "concrete", "hall"],
        help="Used only with --mode project-one",
    )

    # -------------------------- AVENUE ARGS ------------------------
    parser.add_argument(
        "--split",
        choices=["train", "test", "both"],
        default="both",
        help="For --mode avenue / --mode ucsd-ped2: which split(s) to process.",
    )
    parser.add_argument(
        "--avenue_out",
        default="avenue_outputs",
        help="For --mode avenue: output directory for CSVs/videos.",
    )

    # ------------------------- UCSD-PED2 ARGS ----------------------
    parser.add_argument(
        "--ucsd_out",
        default="ucsd_ped2_outputs",
        help="For --mode ucsd-ped2: output directory for CSVs/videos/metrics.",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=30,  # set to your DEFAULT_FPS if you have it globally
        help="FPS to assume when converting UCSD Ped2 .tif frame folders to temporary videos.",
    )

    # -------------------------- PARSE & RUN ------------------------
    args = parser.parse_args()
    current_direcotry = os.getcwd()

    # ---------------------------- HELP -----------------------------
    # How to run TESTS flow from CLI (same as pytest path used by assignments):
    #   python main.py --mode tests
    #
    # How to run PROJECT (all three scenes) from CLI:
    #   python main.py --mode project
    #
    # How to run PROJECT for a single scene:
    #   python main.py --mode project-one --scene hall
    #
    # How to run Avenue from CLI:
    #   Train + Test: python main.py --mode avenue --split both
    #   Train only :  python main.py --mode avenue --split train
    #   Test only  :  python main.py --mode avenue --split test
    #
    # How to run UCSD Ped2 from CLI:
    #   Train + Test: python main.py --mode ucsd-ped2 --split both
    #   Train only :  python main.py --mode ucsd-ped2 --split train
    #   Test only  :  python main.py --mode ucsd-ped2 --split test
    #   (Optionally add --fps 25 if your Ped2 conversion should use 25 fps)

    if args.mode == "tests":
        # === ORIGINAL ASSIGNMENT VIDEOS (used by your pytest) ===
        video_name_routine = os.path.join(current_direcotry, 'routine_frame.mp4')
        download_missing_video_files(video_name_routine=video_name_routine,
                                     video_link=params_links.routine_frame_link())
        run_main_routine_loop(video_name_routine)

        video_name_test = os.path.join(current_direcotry, 'test1.mp4')
        download_missing_video_files(video_name_routine=video_name_test,
                                     video_link=params_links.test1_link())
        run_main_anomaly_loop(video_name_test)

    elif args.mode == "project":
        # === PROJECT: run all scenes with speed detection (separate files per scene) ===
        scenes = [
            ("grass", "grass_routine.mp4", params_links.grass_routine_link(),
                      "grass_anomaly.mp4", params_links.grass_anomaly_link()),
            ("concrete", "concrete_routine.mp4", params_links.concrete_routine_link(),
                        "concrete_anomaly.mp4", params_links.concrete_anomaly_link()),
            ("hall", "hall_routine.mp4", params_links.hall_routine_link(),
                    "hall_anomaly.mp4", params_links.hall_anomaly_link()),
        ]
        for scene, routine_name, routine_link, anomaly_name, anomaly_link in scenes:
            routine_path = os.path.join(current_direcotry, routine_name)
            anomaly_path = os.path.join(current_direcotry, anomaly_name)

            download_missing_video_files(video_name_routine=routine_path, video_link=routine_link)
            run_main_routine_loop_project(routine_path, project_name=scene)

            download_missing_video_files(video_name_routine=anomaly_path, video_link=anomaly_link)
            run_main_anomaly_loop_project(anomaly_path, project_name=scene)

    elif args.mode == "project-one":
        # === PROJECT: run just one scene (faster to test) ===
        if not args.scene:
            raise SystemExit("Please pass --scene grass|concrete|hall with --mode project-one")

        scene = args.scene
        routine_name = f"{scene}_routine.mp4"
        anomaly_name = f"{scene}_anomaly.mp4"

        link_map = {
            "grass": (params_links.grass_routine_link(), params_links.grass_anomaly_link()),
            "concrete": (params_links.concrete_routine_link(), params_links.concrete_anomaly_link()),
            "hall": (params_links.hall_routine_link(), params_links.hall_anomaly_link()),
        }
        routine_link, anomaly_link = link_map[scene]

        routine_path = os.path.join(current_direcotry, routine_name)
        anomaly_path = os.path.join(current_direcotry, anomaly_name)

        download_missing_video_files(video_name_routine=routine_path, video_link=routine_link)
        run_main_routine_loop_project(routine_path, project_name=scene)

        download_missing_video_files(video_name_routine=anomaly_path, video_link=anomaly_link)
        run_main_anomaly_loop_project(anomaly_path, project_name=scene)

    elif args.mode == "avenue":
        # === AVENUE: download zips from Drive, extract, train on train split, run on test split ===
        # How to run Avenue from CLI:
        #   Train + Test: python main.py --mode avenue --split both
        #   Train only :  python main.py --mode avenue --split train
        #   Test only  :  python main.py --mode avenue --split test

        base_dir = current_direcotry
        train_dir, test_dir = ensure_avenue_dataset(base_dir)
        print(f"[Avenue] train dir: {train_dir}")
        print(f"[Avenue] test  dir: {test_dir}")

        model_path = os.path.join(base_dir, "avenue_speed_model.pkl")

        if args.split in ("train", "both"):
            train_videos = sorted(glob(os.path.join(train_dir, "*.avi")))
            if not train_videos:
                raise SystemExit(f"[Avenue] No .avi files found in {train_dir}. Check your ZIP structure.")
            build_speed_model_from_videos(train_videos, out_model_path=model_path)

        if args.split in ("test", "both"):
            test_videos = sorted(glob(os.path.join(test_dir, "*.avi")))
            if not test_videos:
                raise SystemExit(f"[Avenue] No .avi files found in {test_dir}. Check your ZIP structure.")
            out_root = os.path.join(base_dir, args.avenue_out)
            os.makedirs(out_root, exist_ok=True)
            if not os.path.isfile(model_path):
                raise SystemExit(f"[Avenue] Missing speed model at {model_path}. Run with --split train first.")
            run_speed_anomaly_on_videos(test_videos, speed_model_path=model_path,
                                        out_root=out_root, tag="avenue_test")

    elif args.mode == "ucsd-ped2":
        # === UCSD Ped2: download zips from Drive, extract, train on TrainXXX, run on TestXXX ===
        # How to run UCSD Ped2 from CLI:
        #   Train + Test: python main.py --mode ucsd-ped2 --split both
        #   Train only :  python main.py --mode ucsd-ped2 --split train
        #   Test only  :  python main.py --mode ucsd-ped2 --split test
        #   (Optionally add --fps 25 if needed: python main.py --mode ucsd-ped2 --split both --fps 25)

        base_dir = current_direcotry
        train_root, test_root = ensure_ucsd_ped2_dataset(base_dir)
        print(f"[UCSD] train root: {train_root}")
        print(f"[UCSD] test  root: {test_root}")

        model_path = os.path.join(base_dir, "ucsd_ped2_speed_model.pkl")

        if args.split in ("train", "both"):
            build_speed_model_ucsd_ped2(train_root, out_model_path=model_path, fps=args.fps)

        if args.split in ("test", "both"):
            if not os.path.isfile(model_path):
                raise SystemExit(f"[UCSD] Missing speed model at {model_path}. Run with --split train first.")
            run_speed_anomaly_ucsd_ped2(test_root, speed_model_path=model_path,
                                        out_root=args.ucsd_out, fps=args.fps)
