"""Factory anomaly-inspection HMI - FastAPI + uvicorn.

Files (keep in one folder):
  main.py       web server, cameras, live inspection loop
  pipeline.py   stage 1 (PatchCore) / stage 2 (type classifier) training,
                inference, evaluation + test report
  jig_align.py  ArUco 4-marker jig alignment
  index.html    web UI

Run:   python main.py  [--device CPU|GPU|NPU] [--port 8000]
Open:  http://localhost:8000

Optional deps (auto-degrade if missing):
  anomalib[openvino] + torch + torchvision + openvino : real training/inference
  pyrealsense2 : RealSense D405 capture (otherwise a synthetic feed is used)
"""
from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import threading
import time
import zipfile
from collections import deque
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

import pipeline as P
from jig_align import JigAligner, JigLayout, MARKER_IDS, DICT_ID

HERE = os.path.dirname(os.path.abspath(__file__))

try:
    import pyrealsense2 as rs
    HAS_RS = True
except Exception:
    HAS_RS = False

_TURBO = getattr(cv2, "COLORMAP_TURBO", cv2.COLORMAP_JET)


# ===========================================================================
# CAMERA
# ===========================================================================
def list_serials():
    if not HAS_RS:
        return []
    try:
        return [d.get_info(rs.camera_info.serial_number) for d in rs.context().query_devices()]
    except Exception:
        return []


def colorize_depth(depth_mm, near, far):
    """mm depth -> 3ch uint8 RGB with a fixed [near, far] window (stable encoding)."""
    d = depth_mm.astype(np.float32)
    d[d <= 0] = far
    d = np.clip(d, near, far)
    u8 = ((d - near) / max(far - near, 1.0) * 255.0).astype(np.uint8)
    return cv2.applyColorMap(255 - u8, _TURBO)[:, :, ::-1].copy()


class RealSenseCamera:
    def __init__(self, serial=None, width=640, height=480, fps=30,
                 mode="rgb", d_near_mm=80.0, d_far_mm=500.0):
        self.serial = serial
        self.width, self.height, self.fps = width, height, fps
        self.mode = mode
        self.d_near, self.d_far = float(d_near_mm), float(d_far_mm)
        self.pipeline = self.align = None
        self.depth_scale = 0.001
        self._spatial = self._temporal = self._hole = None
        self.online = False
        self.last_color = None     # RGB color frame, pixel-aligned with the returned image

    def set_mode(self, m):
        if m in ("rgb", "depth"):
            self.mode = m

    def set_depth_range(self, near_mm, far_mm):
        if far_mm > near_mm:
            self.d_near, self.d_far = float(near_mm), float(far_mm)

    def start(self):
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
        except Exception as e:
            print(f"[camera] RealSense start failed: {e}")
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
            color = frames.get_color_frame()
            if not color:
                return None
            rgb = np.asanyarray(color.get_data())[:, :, ::-1].copy()
            self.last_color = rgb
            if self.mode == "rgb":
                return rgb
            depth = frames.get_depth_frame()
            if not depth:
                return None
            try:
                depth = self._hole.process(self._temporal.process(self._spatial.process(depth)))
            except Exception:
                pass
            raw = np.asanyarray(depth.get_data()).astype(np.float32)
            return colorize_depth(raw * self.depth_scale * 1000.0, self.d_near, self.d_far)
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
    """Synthetic feed when no RealSense is connected. Renders an ArUco jig
    (with small placement jitter) when alignment is enabled."""

    def __init__(self, seed=0, width=640, height=480, mode="rgb",
                 d_near_mm=80.0, d_far_mm=500.0, **_):
        self.width, self.height = width, height
        self.mode = mode
        self.d_near, self.d_far = float(d_near_mm), float(d_far_mm)
        self.online = True
        self.t = seed * 37.0
        self.rng = np.random.default_rng(seed)
        self.layout = None
        self.last_color = None

    def set_mode(self, m):
        if m in ("rgb", "depth"):
            self.mode = m

    def set_depth_range(self, near_mm, far_mm):
        if far_mm > near_mm:
            self.d_near, self.d_far = float(near_mm), float(far_mm)

    def set_jig(self, layout):
        self.layout = layout

    def start(self):
        return True

    def _part(self, h, w):
        yy, xx = np.mgrid[0:h, 0:w]
        base = (np.sin(xx / 14) + np.cos(yy / 19)) * 25 + 120
        img = np.repeat(base[:, :, None], 3, axis=2)
        img += self.rng.normal(0, 4, img.shape)
        if int(self.t * 2) % 9 == 0:
            cy, cx = self.rng.integers(h // 4, 3 * h // 4), self.rng.integers(w // 4, 3 * w // 4)
            m = (xx - cx) ** 2 + (yy - cy) ** 2 < (min(h, w) // 14) ** 2
            img[m] += np.array([80, -40, -40])
        return np.clip(img, 0, 255).astype(np.uint8)

    def read(self):
        time.sleep(0.03)
        self.t += 0.05
        h, w = self.height, self.width
        if self.layout is not None:
            img = self._jig_frame(h, w)
        else:
            img = self._part(h, w)
        self.last_color = img
        if self.mode == "rgb":
            return img
        g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        depth_mm = self.d_near + 60 + (255 - g) * 0.5
        return colorize_depth(depth_mm, self.d_near, self.d_far)

    def _jig_frame(self, h, w):
        L = self.layout
        ppm = min((w - 40) / L.w, (h - 40) / L.h)
        jw, jh = int(L.w * ppm), int(L.h * ppm)
        jig = np.full((jh, jw, 3), 205, np.uint8)
        dic = cv2.aruco.getPredefinedDictionary(DICT_ID)
        s = int(round(L.s * ppm))
        for i in MARKER_IDS:
            x, y = L.origin[i]
            x, y = int(round(x * ppm)), int(round(y * ppm))
            jig[y:y + s, x:x + s] = cv2.cvtColor(cv2.aruco.generateImageMarker(dic, i, s),
                                                 cv2.COLOR_GRAY2RGB)
        x0, y0, x1, y1 = [int(v * ppm) for v in L.roi_mm()]
        if x1 > x0 + 16 and y1 > y0 + 16:
            jig[y0:y1, x0:x1] = self._part(y1 - y0, x1 - x0)
        ang = self.rng.normal(0, 1.5)
        M = cv2.getRotationMatrix2D((jw / 2, jh / 2), ang, 1.0)
        M[:, 2] += [(w - jw) / 2 + self.rng.normal(0, 4), (h - jh) / 2 + self.rng.normal(0, 4)]
        return cv2.warpAffine(jig, M, (w, h), borderValue=(45, 45, 45))

    def stop(self):
        self.online = False


def build_cameras(count, mode, near, far):
    serials = list_serials()
    cams = [RealSenseCamera(serial=s, mode=mode, d_near_mm=near, d_far_mm=far)
            for s in serials[:count]]
    while len(cams) < count:
        cams.append(MockCamera(seed=len(cams), mode=mode, d_near_mm=near, d_far_mm=far))
    return cams


# ===========================================================================
# APP STATE
# ===========================================================================
DEVICE = os.environ.get("ANOMALIB_DEVICE", "CPU")
NUM_VIEWS = 1
VIEW_NAMES = ["VIEW 01"]
SET = P.load_settings()
_set_lock = threading.Lock()
HEATMAP = False
INSPECTORS: list = []
stations: list = []
EVENTS: deque = deque(maxlen=50)
START_TS = time.time()
ALIGNER = {"obj": None}


def rebuild_aligner():
    a = SET["align"]
    if not a.get("enabled"):
        ALIGNER["obj"] = None
    else:
        L = JigLayout(a["jig_w"], a["jig_h"], a["marker_mm"], a["margin"], a.get("roi_pad", 2.0))
        ALIGNER["obj"] = JigAligner(L, px_per_mm=a["px_per_mm"])
    for st in stations:
        if isinstance(st.camera, MockCamera):
            st.camera.set_jig(ALIGNER["obj"].L if ALIGNER["obj"] else None)


def crop_roi(rgb):
    r = SET["roi"]
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = int(r[0] * w), int(r[1] * h), int(r[2] * w), int(r[3] * h)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return rgb
    return rgb[y0:y1, x0:x1]


def preprocess(frame, color=None):
    """Live preprocessing: marker alignment if enabled, else center ROI crop.
    Returns (image or None, reason)."""
    al = ALIGNER["obj"]
    if al is None:
        return crop_roi(frame), ""
    ref = color if color is not None and color.shape[:2] == frame.shape[:2] else frame
    out, info = al.align(ref, target=frame)
    return out, ("" if out is not None else info["reason"])


def preprocess_offline(rgb):
    """For raw frames uploaded for evaluation (markers must be in the image)."""
    out, _ = preprocess(rgb, rgb)
    return out


def _overlay(rgb, a01):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if not HEATMAP or a01 is None or a01.size == 0:
        return bgr
    a = cv2.resize(a01.astype(np.float32), (bgr.shape[1], bgr.shape[0]))
    heat = cv2.applyColorMap((a * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (a * 0.6)[:, :, None]
    return (bgr * (1 - alpha) + heat * alpha).astype(np.uint8)


class Station:
    def __init__(self, idx, name, camera, inspector):
        self.idx, self.name = idx, name
        self.camera, self.insp = camera, inspector
        self.lock = threading.Lock()
        self.jpeg = None
        self.raw = None
        self.score = 0.0
        self.label = "IDLE"
        self.type = None
        self.type_conf = None
        self.ms = 0.0
        self.online = False
        self.inspected = 0
        self.defects = 0
        self.fps = 0.0
        self.reason = ""
        self._prev = "PASS"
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
                frame = self.camera.read()
                if frame is None:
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
                img, reason = preprocess(frame, getattr(self.camera, "last_color", None))
                now = time.time()
                dt, t_last = now - t_last, now
                self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt if dt > 0 else 0.0)
                if img is None:
                    vis = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                    self._draw(vis, 0.0, "NO JIG", None, None, reason)
                    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
                    with self.lock:
                        self.raw = None
                        self.jpeg = buf.tobytes() if ok else self.jpeg
                        self.label, self.score, self.type, self.reason = "NO JIG", 0.0, None, reason
                    continue

                r = self.insp.inspect(img, float(SET["threshold"]), classify=True)
                label = r["label"]
                self.inspected += 1
                if label == "FAIL":
                    self.defects += 1
                    if self._prev == "PASS":
                        t = f" [{r['type']}]" if r.get("type") else ""
                        EVENTS.appendleft({"ts": time.strftime("%H:%M:%S"), "station": self.name,
                                           "score": round(r["score"], 4), "msg": "DEFECT" + t})
                self._prev = label
                vis = _overlay(img, r.get("amap"))
                if r.get("box"):
                    x0, y0, s = r["box"]
                    cv2.rectangle(vis, (x0, y0), (x0 + s, y0 + s), (0, 200, 255), 2)
                self._draw(vis, r["score"], label, r.get("type"), r.get("type_conf"), "")
                ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
                with self.lock:
                    self.raw = img
                    if ok:
                        self.jpeg = buf.tobytes()
                    self.score, self.label = r["score"], label
                    self.type, self.type_conf, self.ms = r.get("type"), r.get("type_conf"), r["ms"]
                    self.reason = ""
            except Exception as e:
                print(f"[{self.name}] loop error ({type(e).__name__}: {e}); continuing")
                time.sleep(0.1)

    def _draw(self, img, score, label, typ, conf, reason):
        h, w = img.shape[:2]
        color = {"FAIL": (48, 59, 255), "PASS": (126, 217, 0)}.get(label, (0, 170, 255))
        cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, 3)
        cv2.rectangle(img, (0, 0), (w, 30), (20, 24, 33), -1)
        txt = f"{label} {score * 100:4.0f}%" if label in ("PASS", "FAIL") else label
        cv2.putText(img, txt, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        if typ:
            cv2.putText(img, f"{typ} {conf * 100:.0f}%", (w // 2, 21), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 200, 255), 2, cv2.LINE_AA)
        if reason:
            cv2.putText(img, reason, (w // 2 - 40, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 170, 255), 1, cv2.LINE_AA)

    def snapshot(self):
        with self.lock:
            yld = (1 - self.defects / self.inspected) * 100 if self.inspected else 100.0
            base = {"id": self.idx, "name": self.name, "online": self.online,
                    "score": round(self.score, 4), "label": self.label, "type": self.type,
                    "type_conf": None if self.type_conf is None else round(self.type_conf, 3),
                    "ms": round(self.ms, 1), "fps": round(self.fps, 1),
                    "inspected": self.inspected, "defects": self.defects,
                    "yield": round(yld, 2), "reason": self.reason}
        i = self.idx
        md = P.model_dir(i)
        base["mode"] = self.insp.mode
        base["real"] = self.insp.real
        base["has_stage2"] = self.insp.has_stage2
        base["counts"] = P.counts(i)
        base["calib"] = _brief_calib(self.insp.calib)
        base["cls"] = _brief_cls(self.insp.cls_meta)
        base["meta"] = P._read_json(os.path.join(md, "meta.json"))
        base["job"] = P.get_status(i)
        base["report"] = _brief_report(P.latest_report(i))
        base["eval_sources"] = eval_sources(i)
        return base


def _brief_calib(c):
    if not c:
        return None
    return {"method": c.get("method"), "lo": c.get("lo"), "thr": c.get("thr"),
            "n_normal": (c.get("normal") or {}).get("n", 0),
            "n_defect": (c.get("defect") or {}).get("n", 0),
            "val": c.get("val"), "at": c.get("calibrated_at")}


def _brief_cls(m):
    if not m:
        return None
    return {"classes": m.get("classes"), "val_acc": m.get("val_acc"),
            "train_acc": m.get("train_acc"), "n_val": m.get("n_val"), "at": m.get("trained_at")}


def _brief_report(r):
    if not r:
        return None
    return {"created_at": r["created_at"], "dir": os.path.basename(r.get("dir", "")),
            "kpi": r["kpi"], "stage1": r["stage1"], "per_type": r["per_type"],
            "stage2": None if not r["stage2"] else {k: r["stage2"][k] for k in
                                                   ("type_accuracy", "macro_f1", "n_detected",
                                                    "end_to_end_type_accuracy")},
            "timing": r["timing"], "warnings": r["warnings"],
            "n_good": r["n_good"], "n_defect": r["n_defect"], "source": r["source"]}


def eval_sources(i):
    out = [{"id": "eval", "label": "captured (eval/)"}]
    ext = os.path.join(P.view_root(i), "eval_ext")
    if os.path.isdir(ext):
        for d in sorted(os.listdir(ext), reverse=True):
            if os.path.isdir(os.path.join(ext, d)):
                out.append({"id": d, "label": f"uploaded: {d}"})
    return out


# ===========================================================================
# APP
# ===========================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    cams = build_cameras(NUM_VIEWS, SET["mode"], SET["depth_near"], SET["depth_far"])
    for i in range(NUM_VIEWS):
        INSPECTORS.append(P.Inspector(i, DEVICE))
    for i, (name, cam) in enumerate(zip(VIEW_NAMES, cams)):
        st = Station(i, name, cam, INSPECTORS[i])
        stations.append(st)
    rebuild_aligner()
    for st in stations:
        st.start()
    print(f"[lifespan] {len(stations)} views | device={DEVICE} | "
          f"anomalib={'yes' if P.HAS_ANOMALIB else 'NO -> MOCK'} | "
          f"openvino={'yes' if P.HAS_OV else 'NO'} | realsense={'yes' if HAS_RS else 'NO -> MOCK'}")
    yield
    for st in stations:
        st.stop()


app = FastAPI(title="Anomaly Inspection HMI", lifespan=lifespan)


def _bad(msg, code=400):
    return JSONResponse({"error": msg}, status_code=code)


def _view(body_or_i):
    i = int(body_or_i.get("station", 0)) if isinstance(body_or_i, dict) else int(body_or_i)
    if i < 0 or i >= len(stations):
        raise ValueError("bad station")
    return i


def _mjpeg(st):
    while True:
        with st.lock:
            jpeg = st.jpeg
        if jpeg:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
        time.sleep(0.04)


@app.get("/stream/{station_id}")
def stream(station_id: int):
    if station_id < 0 or station_id >= len(stations):
        return _bad("no such view", 404)
    return StreamingResponse(_mjpeg(stations[station_id]),
                             media_type="multipart/x-mixed-replace; boundary=frame")


@app.get("/api/status")
def status():
    snaps = [st.snapshot() for st in stations]
    labels = [s["label"] for s in snaps]
    tot_i = sum(s["inspected"] for s in snaps)
    tot_d = sum(s["defects"] for s in snaps)
    if not snaps or not all(s["online"] for s in snaps) or "NO JIG" in labels:
        part = "IDLE"
    elif "FAIL" in labels:
        part = "FAIL"
    else:
        part = "PASS"
    return {"system": {"FAIL": "ALARM", "PASS": "RUNNING"}.get(part, "FAULT"), "part": part,
            "uptime": int(time.time() - START_TS), "total_inspected": tot_i,
            "total_defects": tot_d, "yield": round((1 - tot_d / tot_i) * 100 if tot_i else 100.0, 2),
            "heatmap": HEATMAP, "settings": SET, "device": DEVICE,
            "deps": {"anomalib": P.HAS_ANOMALIB, "openvino": P.HAS_OV, "realsense": HAS_RS},
            "stations": snaps, "events": list(EVENTS)[:12]}


_NUM_KEYS = {"threshold": (0.0, 1.0), "image_size": (128, 2048), "coreset": (0.001, 1.0),
             "holdout_ratio": (0.05, 0.5), "recall_target": (0.5, 1.0), "sigma_k": (1.0, 10.0),
             "crop_frac": (0.05, 1.0), "cls_epochs": (1, 300), "depth_near": (0, 5000),
             "depth_far": (0, 5000), "num_neighbors": (1, 50)}


@app.post("/api/config")
def set_config(body: dict):
    global HEATMAP
    if "heatmap" in body:
        HEATMAP = bool(body["heatmap"])
    with _set_lock:
        for k, (lo, hi) in _NUM_KEYS.items():
            if k in body:
                v = max(lo, min(hi, float(body[k])))
                SET[k] = int(v) if k in ("image_size", "cls_epochs", "num_neighbors") else v
        if "roi" in body and isinstance(body["roi"], list) and len(body["roi"]) == 4:
            SET["roi"] = [max(0.0, min(1.0, float(v))) for v in body["roi"]]
        if body.get("threshold_policy") in ("f1", "recall"):
            SET["threshold_policy"] = body["threshold_policy"]
        if "cls_use_normal_class" in body:
            SET["cls_use_normal_class"] = bool(body["cls_use_normal_class"])
        if isinstance(body.get("defect_types"), list):
            t = [P.safe_label(x) for x in body["defect_types"] if str(x).strip()]
            SET["defect_types"] = list(dict.fromkeys(t))[:12] or SET["defect_types"]
        if isinstance(body.get("align"), dict):
            a = dict(SET["align"])
            for k in ("jig_w", "jig_h", "marker_mm", "margin", "px_per_mm", "roi_pad"):
                if k in body["align"]:
                    a[k] = max(0.0, float(body["align"][k]))
            if "enabled" in body["align"]:
                a["enabled"] = bool(body["align"]["enabled"])
            SET["align"] = a
        if isinstance(body.get("kpi"), dict):
            k = dict(SET["kpi"])
            if body["kpi"].get("metric") in ("recall", "f1", "precision", "accuracy"):
                k["metric"] = body["kpi"]["metric"]
            for kk in ("target", "baseline", "sota", "min_samples", "min_types"):
                if kk in body["kpi"]:
                    k[kk] = float(body["kpi"][kk])
            SET["kpi"] = k
        if body.get("mode") in ("rgb", "depth"):
            SET["mode"] = body["mode"]
        if SET["depth_far"] <= SET["depth_near"]:
            SET["depth_far"] = SET["depth_near"] + 10
        P.save_settings(SET)
    for st in stations:
        try:
            st.camera.set_mode(SET["mode"])
            st.camera.set_depth_range(SET["depth_near"], SET["depth_far"])
        except Exception:
            pass
    if "align" in body:
        rebuild_aligner()
    return {"settings": SET, "heatmap": HEATMAP}


@app.post("/api/capture")
def capture(body: dict):
    """kind: normal | defect | eval ; label: defect type (defect) or 'good'/type (eval)."""
    try:
        i = _view(body)
    except ValueError as e:
        return _bad(str(e))
    kind = body.get("kind", "normal")
    rgb = stations[i].get_raw()
    if rgb is None:
        return _bad("no inspectable frame (markers not found?)")
    if kind == "normal":
        d = P.normal_dir(i)
    elif kind == "defect":
        lab = P.safe_label(body.get("label", ""))
        if lab not in SET["defect_types"]:
            return _bad(f"unknown defect type '{lab}'")
        d = P.defect_dir(i, lab)
    elif kind == "eval":
        lab = P.safe_label(body.get("label", "good"))
        if lab != "good" and lab not in SET["defect_types"]:
            return _bad(f"unknown label '{lab}'")
        d = os.path.join(P.eval_dir(i), lab)
    else:
        return _bad("bad kind")
    P.save_image(d, rgb)
    return {"saved": 1, "counts": P.counts(i)}


@app.delete("/api/dataset")
def dataset_clear(body: dict):
    try:
        i = _view(body)
    except ValueError as e:
        return _bad(str(e))
    kind = body.get("kind", "all")
    targets = {"normal": [os.path.join(P.view_root(i), "train")],
               "defect": [P.defect_dir(i)],
               "eval": [P.eval_dir(i), os.path.join(P.view_root(i), "eval_ext")],
               "all": [P.view_root(i)]}.get(kind)
    if targets is None:
        return _bad("bad kind")
    lab = body.get("label")
    for t in targets:
        if lab and kind in ("defect", "eval"):
            t = os.path.join(t, P.safe_label(lab))
        shutil.rmtree(t, ignore_errors=True)
    return {"ok": True, "counts": P.counts(i)}


def _job_train1(i):
    msg = P.train_stage1(i, DEVICE)
    INSPECTORS[i].load()
    return msg


def _job_train2(i):
    msg = P.train_stage2(i, DEVICE)
    INSPECTORS[i].load()
    return msg


def _job_train_all(i):
    m1 = P.train_stage1(i, DEVICE)
    INSPECTORS[i].load()
    has_def = any(n >= 3 for n in P.counts(i)["defect"].values())
    if not has_def:
        return m1 + " | stage2 skipped (no defect samples)"
    m2 = P.train_stage2(i, DEVICE)
    INSPECTORS[i].load()
    return m1 + " | " + m2


def _job_recal(i):
    c = P.calibrate_stage1(i, DEVICE)
    INSPECTORS[i].load()
    return f"recalibrated: thr raw {c['thr']:.4f} ({c['method']})"


@app.post("/api/train")
def train(body: dict):
    try:
        i = _view(body)
    except ValueError as e:
        return _bad(str(e))
    if P.is_busy(i):
        return _bad("a job is already running")
    stage = str(body.get("stage", "1"))
    if not P.HAS_ANOMALIB:
        return _bad("anomalib not installed (MOCK mode) - install anomalib[openvino] torch openvino")
    fn = {"1": _job_train1, "2": _job_train2, "all": _job_train_all, "recal": _job_recal}.get(stage)
    if fn is None:
        return _bad("bad stage")
    P.run_job(i, {"1": "train stage1", "2": "train stage2", "all": "train all",
                  "recal": "recalibrate"}[stage], fn)
    return {"ok": True}


def _job_eval(i, source, pre):
    src = P.eval_dir(i) if source == "eval" else os.path.join(P.view_root(i), "eval_ext", source)
    rep = P.evaluate(i, DEVICE, src, preprocess_offline if pre else None,
                     progress=lambda p, m: P.set_status(i, progress=p, message=m))
    s1 = rep["stage1"]
    return (f"eval done: {rep['kpi']['metric']} {rep['kpi']['achieved']}% "
            f"({'PASS' if rep['kpi']['pass'] else 'FAIL'} vs {rep['kpi']['target']}%) "
            f"P {s1['precision']} R {s1['recall']} F1 {s1['f1']}")


@app.post("/api/eval")
def run_eval(body: dict):
    try:
        i = _view(body)
    except ValueError as e:
        return _bad(str(e))
    if P.is_busy(i):
        return _bad("a job is already running")
    if not INSPECTORS[i].real:
        return _bad("no real model loaded (MOCK) - evaluation refused")
    source = body.get("source", "eval")
    if source != "eval" and source not in [s["id"] for s in eval_sources(i)]:
        return _bad("unknown eval source")
    pre = bool(body.get("preprocess", source != "eval"))
    P.run_job(i, "evaluate", _job_eval, source, pre)
    return {"ok": True}


@app.post("/api/eval/{i}/upload")
async def eval_upload(i: int, file: UploadFile = File(...)):
    """zip with good/ and <type>/ folders (any depth: the last two path parts are used)."""
    if i < 0 or i >= NUM_VIEWS:
        return _bad("bad view")
    data = await file.read()
    name = P.safe_label(os.path.splitext(file.filename or "upload")[0]) + time.strftime("_%m%d_%H%M%S")
    dst = os.path.join(P.view_root(i), "eval_ext", name)
    n = 0
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for info in z.infolist():
                if info.is_dir() or not info.filename.lower().endswith(P.IMG_EXT):
                    continue
                parts = [p for p in info.filename.replace("\\", "/").split("/") if p]
                if len(parts) < 2 or parts[-1].startswith("."):
                    continue
                lab = P.safe_label(parts[-2])
                os.makedirs(os.path.join(dst, lab), exist_ok=True)
                with open(os.path.join(dst, lab, P.safe_label(os.path.splitext(parts[-1])[0])
                                       + os.path.splitext(parts[-1])[1].lower()), "wb") as f:
                    f.write(z.read(info))
                n += 1
    except zipfile.BadZipFile:
        return _bad("not a valid zip")
    if n == 0:
        shutil.rmtree(dst, ignore_errors=True)
        return _bad("no images found (expected good/ and <type>/ folders)")
    return {"ok": True, "source": name, "images": n, "labels": P._count_by_label(dst)}


@app.get("/api/report/{i}/html")
def report_html(i: int):
    r = P.latest_report(i)
    if not r or not os.path.exists(os.path.join(r["dir"], "report.html")):
        return HTMLResponse("<p>no report yet</p>", status_code=404)
    return FileResponse(os.path.join(r["dir"], "report.html"), media_type="text/html")


@app.get("/api/report/{i}/zip")
def report_zip(i: int):
    r = P.latest_report(i)
    if not r or not os.path.isdir(r["dir"]):
        return _bad("no report", 404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in os.listdir(r["dir"]):
            z.write(os.path.join(r["dir"], fn), fn)
    buf.seek(0)
    name = os.path.basename(r["dir"])
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{name}.zip"'})


MODEL_FILES = ("model.xml", "model.bin", "calib.json", "meta.json", "holdout.json",
               "cls.xml", "cls.bin", "cls.json")


@app.get("/api/model/{i}/download")
def model_download(i: int):
    d = P.model_dir(i)
    if not os.path.exists(os.path.join(d, "model.xml")):
        return _bad("no model", 404)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for fn in MODEL_FILES:
            p = os.path.join(d, fn)
            if os.path.exists(p):
                z.write(p, fn)
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="view{i}_model.zip"'})


@app.post("/api/model/{i}/upload")
async def model_upload(i: int, file: UploadFile = File(...)):
    if i < 0 or i >= NUM_VIEWS:
        return _bad("bad view")
    data = await file.read()
    d = P.model_dir(i)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            if "model.xml" not in names:
                return _bad("model.xml missing in zip")
            os.makedirs(d, exist_ok=True)
            for fn in ("cls.xml", "cls.bin", "cls.json"):   # drop stale stage 2
                if os.path.exists(os.path.join(d, fn)) and fn not in names:
                    os.remove(os.path.join(d, fn))
            for fn in MODEL_FILES:
                if fn in names:
                    with open(os.path.join(d, fn), "wb") as f:
                        f.write(z.read(fn))
    except zipfile.BadZipFile:
        return _bad("not a valid zip")
    INSPECTORS[i].load()
    return {"ok": INSPECTORS[i].real}


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "index.html"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="CPU", help="CPU | GPU | NPU")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    os.environ["ANOMALIB_DEVICE"] = args.device
    DEVICE = args.device
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.port)
