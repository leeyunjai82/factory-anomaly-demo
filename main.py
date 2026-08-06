"""Factory anomaly-inspection demo — single-file FastAPI + uvicorn app.

Everything (camera, detector, trainer, web server) is in this one file.
The UI is the sibling `index.html`. Just keep these two files in the same
folder.

Run:   python main.py  [--device CPU|GPU|NPU]
Open:  http://localhost:8000

Optional deps (auto-degrade if missing):
  - anomalib[openvino] + torch + openvino : real training/inference.
    Without them the app still runs in a synthetic MOCK mode.
  - pyrealsense2 : RealSense D405 capture. Without it a mock feed is used.

Sensing modes:
  - depth : D405 depth aligned to color, encoded as a colorized image. Robust
            to lighting / glare (default).
  - rgb   : plain color stream.
Trained models persist to models/view{i}/ and auto-load on startup.
"""
from __future__ import annotations
import os
import io
import json
import time
import glob
import zipfile
import shutil
import argparse
import threading
from contextlib import asynccontextmanager
from collections import deque

import numpy as np
import cv2
from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse

HERE = os.path.dirname(os.path.abspath(__file__))

# Optional heavy deps -------------------------------------------------------
try:
    import pyrealsense2 as rs
    HAS_RS = True
except Exception:
    HAS_RS = False

try:
    from anomalib.deploy import OpenVINOInferencer
    HAS_ANOMALIB = True
except Exception:
    HAS_ANOMALIB = False

_TURBO = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)


# ===========================================================================
# CAMERA
# ===========================================================================
def list_serials() -> list[str]:
    if not HAS_RS:
        return []
    try:
        ctx = rs.context()
        return [d.get_info(rs.camera_info.serial_number) for d in ctx.query_devices()]
    except Exception:
        return []


def colorize_depth(depth_mm: np.ndarray, near: float, far: float) -> np.ndarray:
    """mm depth -> 3ch uint8 RGB. Invalid(0) treated as far. near=bright/warm.
    Fixed [near, far] window keeps the encoding consistent frame-to-frame."""
    d = depth_mm.astype(np.float32)
    d[d <= 0] = far
    d = np.clip(d, near, far)
    norm = (d - near) / max(far - near, 1.0)
    u8 = (norm * 255.0).astype(np.uint8)
    inv = 255 - u8
    c = cv2.applyColorMap(inv, _TURBO)   # BGR
    return c[:, :, ::-1].copy()          # -> RGB


class RealSenseCamera:
    def __init__(self, serial=None, width=640, height=480, fps=30,
                 mode="depth", d_near_mm=80.0, d_far_mm=500.0):
        self.serial = serial
        self.width, self.height, self.fps = width, height, fps
        self.mode = mode
        self.d_near, self.d_far = float(d_near_mm), float(d_far_mm)
        self.pipeline = None
        self.align = None
        self.depth_scale = 0.001
        self._spatial = self._temporal = self._hole = None
        self.online = False

    def set_mode(self, m):
        if m in ("rgb", "depth"):
            self.mode = m

    def set_depth_range(self, near_mm, far_mm):
        if far_mm > near_mm:
            self.d_near, self.d_far = float(near_mm), float(far_mm)

    def start(self) -> bool:
        if not HAS_RS:
            return False
        try:
            self.pipeline = rs.pipeline()
            cfg = rs.config()
            if self.serial:
                cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)
            cfg.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
            profile = self.pipeline.start(cfg)
            try:
                self.depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
            except Exception:
                self.depth_scale = 0.001
            self.align = rs.align(rs.stream.color)
            self._spatial = rs.spatial_filter()
            self._temporal = rs.temporal_filter()
            self._hole = rs.hole_filling_filter()
            self.online = True
            return True
        except Exception:
            self.pipeline = None
            self.online = False
            return False

    def read(self):
        if not self.pipeline:
            return None
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms=2000)
            if self.align is not None:
                frames = self.align.process(frames)
            if self.mode == "rgb":
                color = frames.get_color_frame()
                if not color:
                    return None
                bgr = np.asanyarray(color.get_data())
                return bgr[:, :, ::-1].copy()
            depth = frames.get_depth_frame()
            if not depth:
                return None
            try:
                depth = self._spatial.process(depth)
                depth = self._temporal.process(depth)
                depth = self._hole.process(depth)
            except Exception:
                pass
            raw = np.asanyarray(depth.get_data()).astype(np.float32)
            depth_mm = raw * self.depth_scale * 1000.0
            return colorize_depth(depth_mm, self.d_near, self.d_far)
        except Exception:
            return None

    def stop(self):
        if self.pipeline:
            try:
                self.pipeline.stop()
            except Exception:
                pass
        self.pipeline = None
        self.online = False


class MockCamera:
    """Synthetic feed used when no RealSense is connected."""
    def __init__(self, seed=0, width=640, height=480, mode="depth",
                 d_near_mm=80.0, d_far_mm=500.0, **_):
        self.width, self.height = width, height
        self.mode = mode
        self.d_near, self.d_far = float(d_near_mm), float(d_far_mm)
        self.online = True
        self.t = seed * 37.0
        self.rng = np.random.default_rng(seed)

    def set_mode(self, m):
        if m in ("rgb", "depth"):
            self.mode = m

    def set_depth_range(self, near_mm, far_mm):
        if far_mm > near_mm:
            self.d_near, self.d_far = float(near_mm), float(far_mm)

    def start(self) -> bool:
        return True

    def read(self):
        self.t += 0.05
        h, w = self.height, self.width
        yy, xx = np.mgrid[0:h, 0:w]
        if self.mode == "rgb":
            base = (np.sin(xx / 40 + self.t) + np.cos(yy / 55 - self.t * 0.7)) * 30 + 110
            img = np.repeat(base[:, :, None], 3, axis=2)
            img += self.rng.normal(0, 6, img.shape)
            if int(self.t * 2) % 9 == 0:
                cy, cx = self.rng.integers(80, h - 80), self.rng.integers(80, w - 80)
                m = (xx - cx) ** 2 + (yy - cy) ** 2 < 28 ** 2
                img[m] += np.array([90, -40, -40])
            return np.clip(img, 0, 255).astype(np.uint8)
        cx, cy = w / 2 + 12 * np.sin(self.t * 0.3), h / 2
        rr = ((xx - cx) ** 2 + (yy - cy) ** 2) ** 0.5
        depth_mm = np.full((h, w), self.d_far * 0.85, np.float32)
        part = rr < 150
        depth_mm[part] = self.d_near + 60 + (rr[part] * 0.4)
        depth_mm += self.rng.normal(0, 2, (h, w))
        if int(self.t * 2) % 9 == 0:
            dy, dx = self.rng.integers(cy - 80, cy + 80), self.rng.integers(cx - 80, cx + 80)
            m = (xx - dx) ** 2 + (yy - dy) ** 2 < 26 ** 2
            depth_mm[m] = self.d_near + 10
        return colorize_depth(depth_mm, self.d_near, self.d_far)

    def stop(self):
        self.online = False


def build_cameras(count=1, width=640, height=480, fps=30,
                  mode="depth", d_near_mm=80.0, d_far_mm=500.0):
    serials = list_serials()
    cams = [RealSenseCamera(serial=s, width=width, height=height, fps=fps,
                            mode=mode, d_near_mm=d_near_mm, d_far_mm=d_far_mm)
            for s in serials[:count]]
    while len(cams) < count:
        cams.append(MockCamera(seed=len(cams), width=width, height=height,
                               mode=mode, d_near_mm=d_near_mm, d_far_mm=d_far_mm))
    return cams


# ===========================================================================
# DETECTOR
# ===========================================================================
DEBUG = True
HEATMAP = False        # toggled at runtime from the UI


def _first(obj, names, default=None):
    for n in names:
        v = getattr(obj, n, None)
        if v is not None:
            return v
    if isinstance(obj, dict):
        for n in names:
            if n in obj:
                return obj[n]
    return default


def _maybe_item(res):
    if _first(res, ["pred_score", "pred_scores", "anomaly_map", "anomaly_maps"]) is not None:
        return res
    try:
        items = list(res)
        if items:
            return items[0]
    except Exception:
        pass
    return res


def extract_score(res):
    v = _first(_maybe_item(res), ["pred_score", "pred_scores"])
    if v is None:
        return None
    arr = np.asarray(v, dtype=float).reshape(-1)
    return float(arr[0]) if arr.size else None


def extract_amap(res):
    v = _first(_maybe_item(res), ["anomaly_map", "anomaly_maps"])
    if v is None:
        return None
    return np.asarray(v, dtype=np.float32).squeeze()


def _overlay(rgb, a01):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not HEATMAP or a01 is None or a01.size == 0:
        return bgr
    a01 = cv2.resize(a01.astype(np.float32), (bgr.shape[1], bgr.shape[0]))
    heat = cv2.applyColorMap((a01 * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (a01 * 0.65)[:, :, None]
    return (bgr * (1 - alpha) + heat * alpha).astype(np.uint8)


class Detector:
    def __init__(self, model_path=None, device="CPU", name=""):
        self._lock = threading.Lock()
        self.inferencer = None
        self.device = device
        self.name = name
        self.mode = "mock"
        self.calib = None
        self.last_raw = 0.0
        self._dbg = 0
        self._amax = 0.0       # EMA of anomaly-map max, for stable heatmap scaling

    def load(self, model_path, device=None, calib=None) -> bool:
        if not HAS_ANOMALIB:
            print("[detector] anomalib not installed; staying in mock mode")
            return False
        device = device or self.device
        try:
            inf = OpenVINOInferencer(path=model_path, device=device)
            with self._lock:
                self.inferencer = inf
                self.device = device
                self.calib = calib
                self.mode = f"openvino:{device}"
            print(f"[detector:{self.name}] loaded {model_path} on {device} | calib={calib}")
            return True
        except Exception as e:
            print(f"[detector:{self.name}] load failed: {e}")
            return False

    def set_calib(self, calib):
        with self._lock:
            self.calib = calib

    def predict(self, rgb):
        with self._lock:
            inf, calib = self.inferencer, self.calib
        if inf is not None:
            try:
                return self._predict_real(inf, calib, rgb)
            except Exception as e:
                if DEBUG and self._dbg % 30 == 0:
                    print(f"[detector:{self.name}] INFERENCE ERROR ({type(e).__name__}: {e}) -> mock")
                self._dbg += 1
        return self._predict_mock(rgb)

    def _predict_real(self, inf, calib, rgb):
        img = rgb.astype(np.float32) / 255.0
        res = inf.predict(image=img)
        raw = extract_score(res)
        amap = extract_amap(res)
        if raw is None or not np.isfinite(raw):
            raw = 0.0
        self.last_raw = float(raw)
        score = self._calibrate(raw, calib)
        self._dbg += 1
        if DEBUG and self._dbg % 15 == 0:
            if amap is not None and amap.size:
                am = f"[min={amap.min():.3f} max={amap.max():.3f} mean={amap.mean():.3f}]"
            else:
                am = "amap=None"
            print(f"[detector:{self.name}] {self.mode} raw={raw:.4f} {am} -> score={score:.3f}")
        a01 = None
        if amap is not None and amap.size:
            # Stable scaling: normalize by a slowly-moving max (EMA) instead of
            # this frame's own min/max, so the heatmap doesn't flicker frame to
            # frame. Intensity is gated by the calibrated score.
            m = float(amap.max())
            self._amax = m if self._amax <= 0 else 0.9 * self._amax + 0.1 * m
            a01 = np.clip(amap / (self._amax + 1e-9), 0, 1)
            a01 = a01 * float(np.clip(score * 1.3, 0, 1))
        return score, _overlay(rgb, a01)

    @staticmethod
    def _calibrate(raw, calib):
        if not calib:
            return float(np.clip(raw, 0, 1))
        lo = calib.get("normal", calib.get("mean"))
        hi = calib.get("anomaly")
        if lo is None:
            return float(np.clip(raw, 0, 1))
        lo = float(lo)
        if hi is not None and float(hi) > lo:
            return float(np.clip((raw - lo) / (float(hi) - lo), 0, 1))
        std = float(calib.get("std", 0.0))
        scale = max(std, 0.05 * max(abs(lo), 1e-6), 1e-6)
        return float(np.clip(0.5 * (raw - lo) / (6.0 * scale), 0, 1))

    def _predict_mock(self, rgb):
        f = rgb.astype(np.float32)
        sat = cv2.GaussianBlur(f.max(2) - f.min(2), (0, 0), 4)
        a01 = np.clip((sat - 30.0) / 100.0, 0, 1)
        self.last_raw = float(a01.max())
        self._dbg += 1
        if DEBUG and self._dbg % 30 == 0:
            print(f"[detector:{self.name}] MOCK score={float(a01.max()):.3f} (no model loaded / inference failing)")
        return float(a01.max()), _overlay(rgb, a01)


# ===========================================================================
# TRAINER  (per-view PatchCore train + OpenVINO export + normal calibration)
# ===========================================================================
_status_lock = threading.Lock()
_train_gate = threading.Lock()       # serialize fit+export across all views
_STATUS: dict = {}
MIN_SAMPLES = 10
BACKBONE = "wide_resnet50_2"
LAYERS = ["layer2", "layer3"]
CORESET = 0.2


def _blank():
    return {"state": "idle", "message": "", "progress": 0.0, "model_path": None}


def set_status(key, **kw):
    with _status_lock:
        _STATUS.setdefault(str(key), _blank()).update(kw)


def get_status(key) -> dict:
    with _status_lock:
        return dict(_STATUS.get(str(key), _blank()))


def good_dir(root: str, category: str) -> str:
    return os.path.join(root, category, "train", "good")


def count_samples(root: str, category: str) -> int:
    return len(glob.glob(os.path.join(good_dir(root, category), "*.png")))


def clear_dataset(root: str, category: str):
    d = os.path.join(root, category)
    if os.path.isdir(d):
        shutil.rmtree(d)


def train_async(key, root, category, device, on_done):
    threading.Thread(target=_train, args=(key, root, category, device, on_done),
                     daemon=True).start()


def _reset_onnx_flag():
    for getter in (
        lambda: __import__("torch.onnx._globals", fromlist=["GLOBALS"]).GLOBALS,
        lambda: __import__("torch", fromlist=["onnx"]).onnx._globals.GLOBALS,
    ):
        try:
            getter().in_onnx_export = False
            return
        except Exception:
            continue


def _train(key, root, category, device, on_done):
    try:
        from anomalib.data import Folder
        from anomalib.models import Patchcore
        from anomalib.engine import Engine
        from anomalib.deploy import ExportType
    except Exception as e:
        set_status(key, state="error", message=f"anomalib import failed: {e}")
        return

    n = count_samples(root, category)
    if n < MIN_SAMPLES:
        set_status(key, state="error", message=f"Not enough normal samples ({n}/{MIN_SAMPLES})")
        return

    if not _train_gate.acquire(blocking=False):
        set_status(key, state="training", progress=0.05, message="Another view training - waiting")
        _train_gate.acquire()
    try:
        set_status(key, state="training", progress=0.15, message=f"Loading data ({n} imgs)")
        fkwargs = dict(name=category, root=root,
                       normal_dir=os.path.join(category, "train", "good"))
        try:
            from anomalib.data.utils import TestSplitMode, ValSplitMode
            fkwargs.update(test_split_mode=TestSplitMode.SYNTHETIC,
                           val_split_mode=ValSplitMode.SAME_AS_TEST)
        except Exception:
            fkwargs.update(test_split_mode="synthetic", val_split_mode="same_as_test")
        datamodule = Folder(**fkwargs)
        model = Patchcore(backbone=BACKBONE, layers=LAYERS,
                          coreset_sampling_ratio=CORESET,
                          post_processor=False, evaluator=False, visualizer=False)
        engine = Engine(enable_progress_bar=False, enable_model_summary=False)

        set_status(key, state="training", progress=0.45, message="Training PatchCore")
        engine.fit(datamodule=datamodule, model=model)

        set_status(key, state="training", progress=0.8, message="Exporting to OpenVINO")
        _reset_onnx_flag()
        try:
            exported = engine.export(model=model, export_type=ExportType.OPENVINO)
        finally:
            _reset_onnx_flag()
        xml = _resolve_xml(str(exported))
        if not xml:
            set_status(key, state="error", message="model.xml not found")
            return

        set_status(key, state="training", progress=0.92, message="Calibrating normal baseline")
        calib = _calibrate_normals(xml, device, root, category)

        applied = on_done(xml, device, calib)
        msg = "Training done - applied" if applied else "Training done (apply failed)"
        set_status(key, state="done", progress=1.0, message=msg, model_path=xml)
    except Exception as e:
        import traceback
        print("\n[trainer] ===== TRAIN FAILED (view %s) =====\n%s"
              % (key, traceback.format_exc()))
        set_status(key, state="error", message=f"Training failed: {e}")
    finally:
        _reset_onnx_flag()
        _train_gate.release()


def _calibrate_normals(xml, device, root, category):
    try:
        from anomalib.deploy import OpenVINOInferencer as _OV
    except Exception as e:
        print(f"[trainer] calib import fail: {e}")
        return None
    try:
        inf = _OV(path=xml, device=device)
        scores = []
        for p in glob.glob(os.path.join(good_dir(root, category), "*.png")):
            bgr = cv2.imread(p)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            s = extract_score(inf.predict(image=rgb))
            if s is not None and np.isfinite(s):
                scores.append(float(s))
        if not scores:
            return None
        a = np.array(scores, dtype=float)
        calib = {"mean": float(a.mean()), "std": float(a.std()),
                 "max": float(a.max()), "n": len(a)}
        print(f"[trainer] calib(view {category}): {calib}")
        return calib
    except Exception as e:
        print(f"[trainer] calibration failed: {e}")
        return None


def _resolve_xml(path: str):
    if path.endswith(".xml") and os.path.isfile(path):
        return path
    base = path if os.path.isdir(path) else os.path.dirname(path)
    hits = glob.glob(os.path.join(base, "**", "*.xml"), recursive=True)
    return hits[0] if hits else None


# ===========================================================================
# APP STATE
# ===========================================================================
DEVICE = os.environ.get("ANOMALIB_DEVICE", "CPU")
NUM_VIEWS = 1
VIEW_NAMES = ["VIEW 01"]
DATASET_ROOT = os.path.join(HERE, "dataset")
MODELS_ROOT = os.path.join(HERE, "models")

CONFIG = {"threshold": 0.50, "roi": [0.0, 0.0, 1.0, 1.0],
          "mode": "depth", "depth_near": 80.0, "depth_far": 500.0}
DETECTORS: list[Detector] = []
stations: list = []
EVENTS: deque = deque(maxlen=50)
START_TS = time.time()


def cat(idx: int) -> str:
    return f"view{idx}"


def _crop_roi(rgb):
    r = CONFIG["roi"]
    h, w = rgb.shape[:2]
    x0, y0 = int(r[0] * w), int(r[1] * h)
    x1, y1 = int(r[2] * w), int(r[3] * h)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return rgb
    return rgb[y0:y1, x0:x1]


def model_dir(idx: int) -> str:
    return os.path.join(MODELS_ROOT, f"view{idx}")


def has_model(idx: int) -> bool:
    return os.path.exists(os.path.join(model_dir(idx), "model.xml"))


def _save_calib(idx, calib):
    try:
        with open(os.path.join(model_dir(idx), "calib.json"), "w") as f:
            json.dump(calib or {}, f)
    except Exception as e:
        print(f"[app] calib save failed (view {idx}): {e}")


def _sample_live_raw(idx, seconds=5.0):
    det = DETECTORS[idx]
    time.sleep(0.8)
    vals = []
    t0 = time.time()
    while time.time() - t0 < seconds:
        vals.append(float(det.last_raw))
        time.sleep(0.1)
    a = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    return a if a.size >= 5 else None


def _apply_model(idx, xml, device, calib):
    d = model_dir(idx)
    os.makedirs(d, exist_ok=True)
    try:
        shutil.copy(xml, os.path.join(d, "model.xml"))
        binp = os.path.splitext(xml)[0] + ".bin"
        if os.path.exists(binp):
            shutil.copy(binp, os.path.join(d, "model.bin"))
    except Exception as e:
        print(f"[app] persist failed (view {idx}): {e}")
    ok = DETECTORS[idx].load(os.path.join(d, "model.xml"), device, None)
    if ok:
        set_status(idx, state="training", progress=0.96,
                   message="Calibrating normal baseline - keep good part in view (6s)")
        a = _sample_live_raw(idx, 6.0)
        cal = {}
        if a is not None:
            cal = {"normal": float(np.median(a)), "mean": float(np.median(a)),
                   "std": float(a.std())}
            print(f"[app] normal anchor view{idx}: {cal}")
        DETECTORS[idx].set_calib(cal)
        _save_calib(idx, cal)
    return ok


def _recalibrate_job(idx, kind):
    label = "DEFECT" if kind == "anomaly" else "NORMAL"
    set_status(idx, state="training", progress=0.4,
               message=f"Calibrating {label} baseline - keep {label} in view (5s)")
    a = _sample_live_raw(idx, 5.0)
    if a is None:
        set_status(idx, state="error", message="Calibration failed (check model loaded)")
        return
    med = float(np.median(a))
    cur = dict(DETECTORS[idx].calib or {})
    if kind == "anomaly":
        cur["anomaly"] = med
    else:
        cur["normal"] = med
        cur["mean"] = med
        cur["std"] = float(a.std())
    DETECTORS[idx].set_calib(cur)
    _save_calib(idx, cur)
    extra = f"normal={cur.get('normal', 0):.2f}"
    if "anomaly" in cur:
        extra += f" anomaly={cur['anomaly']:.2f}"
    set_status(idx, state="done", progress=1.0,
               message=f"{label} baseline calibrated ({extra})")


def _load_saved(idx, device):
    d = model_dir(idx)
    xml = os.path.join(d, "model.xml")
    if not os.path.exists(xml):
        return
    calib = None
    cj = os.path.join(d, "calib.json")
    if os.path.exists(cj):
        try:
            calib = json.load(open(cj)) or None
        except Exception:
            calib = None
    DETECTORS[idx].load(xml, device, calib)
    print(f"[app] auto-loaded saved model for view {idx}")


class Station:
    def __init__(self, idx, name, camera, detector):
        self.idx, self.name = idx, name
        self.camera, self.detector = camera, detector
        self.lock = threading.Lock()
        self.jpeg = None
        self.raw = None
        self.score = 0.0
        self.label = "IDLE"
        self.online = False
        self.inspected = 0
        self.defects = 0
        self.fps = 0.0
        self._prev_label = "PASS"
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def start(self):
        self.online = self.camera.start()
        self._thread.start()

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=3)
        self.camera.stop()

    def get_raw(self):
        with self.lock:
            return None if self.raw is None else self.raw.copy()

    def _loop(self):
        t_last = time.time()
        miss = 0
        while not self._stop.is_set():
            try:
                rgb = self.camera.read()
                if rgb is None:
                    miss += 1
                    self.online = getattr(self.camera, "online", False)
                    if miss >= 40:
                        print(f"[{self.name}] no frames for ~2s; restarting camera")
                        try:
                            self.camera.stop(); time.sleep(0.3); self.camera.start()
                        except Exception as e:
                            print(f"[{self.name}] camera restart failed: {e}")
                        miss = 0
                    time.sleep(0.05)
                    continue
                miss = 0
                self.online = True
                rgb = _crop_roi(rgb)
                score, overlay = self.detector.predict(rgb)
                thr = CONFIG["threshold"]
                label = "FAIL" if score >= thr else "PASS"

                self.inspected += 1
                if label == "FAIL":
                    self.defects += 1
                if label == "FAIL" and self._prev_label == "PASS":
                    EVENTS.appendleft({"ts": time.strftime("%H:%M:%S"),
                                       "station": self.name, "score": round(score, 4),
                                       "msg": "ANOMALY DETECTED"})
                self._prev_label = label

                now = time.time()
                dt = now - t_last
                t_last = now
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)

                self._draw(overlay, score, label)
                ok, buf = cv2.imencode(".jpg", overlay, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self.lock:
                    self.raw = rgb
                    if ok:
                        self.jpeg = buf.tobytes()
                    self.score = score
                    self.label = label
            except Exception as e:
                print(f"[{self.name}] loop error ({type(e).__name__}: {e}); continuing")
                time.sleep(0.1)

    def _draw(self, img, score, label):
        h, w = img.shape[:2]
        color = (48, 59, 255) if label == "FAIL" else (126, 217, 0)
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 3)
        cv2.rectangle(img, (0, 0), (w, 34), (20, 24, 33), -1)
        cv2.putText(img, self.name, (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (197, 205, 214), 1, cv2.LINE_AA)
        cv2.putText(img, f"{label}  {score*100:5.1f}%", (w - 200, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    def snapshot(self):
        with self.lock:
            yld = (1 - self.defects / self.inspected) * 100 if self.inspected else 100.0
            base = {"id": self.idx, "name": self.name, "online": self.online,
                    "score": round(self.score, 4), "label": self.label,
                    "fps": round(self.fps, 1), "inspected": self.inspected,
                    "defects": self.defects, "yield": round(yld, 2)}
        base["mode"] = self.detector.mode
        base["raw"] = round(float(self.detector.last_raw), 4)
        base["samples"] = count_samples(DATASET_ROOT, cat(self.idx))
        base["has_model"] = has_model(self.idx)
        ts = get_status(self.idx)
        base["train"] = {"state": ts["state"], "progress": ts["progress"],
                         "message": ts["message"]}
        return base


@asynccontextmanager
async def lifespan(app: FastAPI):
    cams = build_cameras(count=NUM_VIEWS, mode=CONFIG["mode"],
                         d_near_mm=CONFIG["depth_near"], d_far_mm=CONFIG["depth_far"])
    for i in range(NUM_VIEWS):
        DETECTORS.append(Detector(device=DEVICE, name=VIEW_NAMES[i]))
        _load_saved(i, DEVICE)
    for i, (name, cam) in enumerate(zip(VIEW_NAMES, cams)):
        st = Station(i, name, cam, DETECTORS[i])
        st.start()
        stations.append(st)
    print(f"[lifespan] {len(stations)} views up | device={DEVICE} | "
          f"anomalib={'yes' if HAS_ANOMALIB else 'NO (mock)'} | "
          f"realsense={'yes' if HAS_RS else 'NO (mock)'}")
    yield
    for st in stations:
        st.stop()
    print("[lifespan] views stopped")


app = FastAPI(title="Anomaly Inspection HMI", lifespan=lifespan)


def _mjpeg(st):
    while True:
        with st.lock:
            jpeg = st.jpeg
        if jpeg:
            yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
        time.sleep(0.03)


@app.get("/stream/{station_id}")
def stream(station_id: int):
    if station_id < 0 or station_id >= len(stations):
        return JSONResponse({"error": "no such view"}, status_code=404)
    return StreamingResponse(_mjpeg(stations[station_id]),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def status():
    snaps = [st.snapshot() for st in stations]
    labels = [s["label"] for s in snaps]
    online = [s["online"] for s in snaps]
    total_insp = sum(s["inspected"] for s in snaps)
    total_def = sum(s["defects"] for s in snaps)
    if not snaps or not all(online):
        part = "IDLE"
    elif "FAIL" in labels:
        part = "FAIL"
    else:
        part = "PASS"
    sys_status = "ALARM" if part == "FAIL" else ("RUNNING" if part == "PASS" else "FAULT")
    yld = (1 - total_def / total_insp) * 100 if total_insp else 100.0
    return {"system": sys_status, "part": part,
            "uptime": int(time.time() - START_TS), "threshold": CONFIG["threshold"],
            "total_inspected": total_insp, "total_defects": total_def,
            "yield": round(yld, 2), "mode": CONFIG["mode"],
            "depth_near": CONFIG["depth_near"], "depth_far": CONFIG["depth_far"],
            "heatmap": HEATMAP,
            "stations": snaps, "events": list(EVENTS)[:12]}


@app.post("/api/config")
def set_config(body: dict):
    global HEATMAP
    if "threshold" in body:
        CONFIG["threshold"] = max(0.0, min(1.0, float(body["threshold"])))
    if "heatmap" in body:
        HEATMAP = bool(body["heatmap"])
    if "roi" in body and isinstance(body["roi"], list) and len(body["roi"]) == 4:
        CONFIG["roi"] = [max(0.0, min(1.0, float(v))) for v in body["roi"]]
    if body.get("mode") in ("rgb", "depth"):
        CONFIG["mode"] = body["mode"]
        for st in stations:
            try:
                st.camera.set_mode(CONFIG["mode"])
            except Exception:
                pass
    if "depth_near" in body or "depth_far" in body:
        near = float(body.get("depth_near", CONFIG["depth_near"]))
        far = float(body.get("depth_far", CONFIG["depth_far"]))
        if far > near:
            CONFIG["depth_near"], CONFIG["depth_far"] = near, far
            for st in stations:
                try:
                    st.camera.set_depth_range(near, far)
                except Exception:
                    pass
    return {"threshold": CONFIG["threshold"], "roi": CONFIG["roi"], "mode": CONFIG["mode"],
            "depth_near": CONFIG["depth_near"], "depth_far": CONFIG["depth_far"],
            "heatmap": HEATMAP}


@app.post("/api/capture")
def capture(body: dict):
    i = int(body.get("station", 0))
    if i < 0 or i >= len(stations):
        return JSONResponse({"error": "bad station"}, status_code=400)
    d = good_dir(DATASET_ROOT, cat(i))
    os.makedirs(d, exist_ok=True)
    rgb = stations[i].get_raw()
    saved = 0
    if rgb is not None:
        cv2.imwrite(os.path.join(d, f"{int(time.time()*1000)}.png"),
                    cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        saved = 1
    return {"saved": saved, "count": count_samples(DATASET_ROOT, cat(i))}


@app.delete("/api/dataset")
def dataset_clear(body: dict | None = None):
    sel = (body or {}).get("station", "all")
    if sel == "all":
        for i in range(NUM_VIEWS):
            clear_dataset(DATASET_ROOT, cat(i))
    else:
        clear_dataset(DATASET_ROOT, cat(int(sel)))
    return {"ok": True}


@app.post("/api/train")
def train(body: dict):
    i = int(body.get("station", 0))
    if i < 0 or i >= len(stations):
        return JSONResponse({"error": "bad station"}, status_code=400)
    if get_status(i)["state"] == "training":
        return {"state": "training", "message": "Already training"}
    set_status(i, state="training", progress=0.0, message="Start", model_path=None)
    train_async(i, DATASET_ROOT, cat(i), DEVICE,
                lambda p, dev, cal, idx=i: _apply_model(idx, p, dev, cal))
    return {"state": "training", "station": i}


@app.post("/api/calibrate")
def calibrate(body: dict):
    i = int(body.get("station", 0))
    kind = body.get("kind", "normal")
    if i < 0 or i >= len(stations):
        return JSONResponse({"error": "bad station"}, status_code=400)
    if DETECTORS[i].inferencer is None:
        return JSONResponse({"error": "Train/load a model first"}, status_code=400)
    threading.Thread(target=_recalibrate_job, args=(i, kind), daemon=True).start()
    return {"ok": True}


@app.get("/api/model/{i}/download")
def model_download(i: int):
    d = model_dir(i)
    if not has_model(i):
        return JSONResponse({"error": "no model"}, status_code=404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in ("model.xml", "model.bin", "calib.json"):
            p = os.path.join(d, fn)
            if os.path.exists(p):
                z.write(p, fn)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="view{i}_model.zip"'})


@app.post("/api/model/{i}/upload")
async def model_upload(i: int, file: UploadFile = File(...)):
    if i < 0 or i >= NUM_VIEWS:
        return JSONResponse({"error": "bad view"}, status_code=400)
    d = model_dir(i)
    os.makedirs(d, exist_ok=True)
    data = await file.read()
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            if "model.xml" not in names:
                return JSONResponse({"error": "model.xml missing in zip"}, status_code=400)
            for fn in ("model.xml", "model.bin", "calib.json"):
                if fn in names:
                    with open(os.path.join(d, fn), "wb") as f:
                        f.write(z.read(fn))
    except zipfile.BadZipFile:
        return JSONResponse({"error": "Not a valid zip"}, status_code=400)
    calib = None
    cj = os.path.join(d, "calib.json")
    if os.path.exists(cj):
        try:
            calib = json.load(open(cj)) or None
        except Exception:
            calib = None
    ok = DETECTORS[i].load(os.path.join(d, "model.xml"), DEVICE, calib)
    return {"ok": ok}


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="CPU", help="CPU | GPU | NPU")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    args = p.parse_args()
    os.environ["ANOMALIB_DEVICE"] = args.device
    DEVICE = args.device
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
