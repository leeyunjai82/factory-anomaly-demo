"""
pipeline.py - 2-stage inspection pipeline (training, inference, evaluation).

  Stage 1 : PatchCore (anomalib) -> anomaly score + heatmap -> PASS / FAIL
            * trained on normal images only
            * threshold decided on HOLD-OUT normals (+ defect samples if any)
  Stage 2 : defect-type classifier on a crop around the heatmap peak
            * torchvision ResNet18 fine-tuned, exported to OpenVINO
            * runs only when stage 1 says FAIL

Dataset layout (per view, under dataset/view{i}/):
  train/good/*.png          normal samples           (stage 1 training + hold-out)
  defect/<type>/*.png       defect samples by type   (stage 1 threshold + stage 2 training)
  eval/good/*.png           evaluation normals       (never used for training)
  eval/<type>/*.png         evaluation defects

Models (per view, under models/view{i}/):
  model.xml/.bin  calib.json      stage 1
  cls.xml/.bin    cls.json        stage 2

CLI (headless, same code path as the web UI):
  python pipeline.py train1 --view 0
  python pipeline.py train2 --view 0
  python pipeline.py recal  --view 0
  python pipeline.py eval   --view 0 [--dir path/to/eval]
"""
from __future__ import annotations

import csv
import glob
import json
import math
import os
import random
import shutil
import threading
import time
import html as _html

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATASET_ROOT = os.path.join(HERE, "dataset")
MODELS_ROOT = os.path.join(HERE, "models")
REPORTS_ROOT = os.path.join(HERE, "reports")
SETTINGS_PATH = os.path.join(HERE, "settings.json")
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp")

try:
    from anomalib.deploy import OpenVINOInferencer
    HAS_ANOMALIB = True
except Exception:
    OpenVINOInferencer = None
    HAS_ANOMALIB = False

try:
    import openvino as ov
    HAS_OV = True
except Exception:
    ov = None
    HAS_OV = False


# ===========================================================================
# SETTINGS
# ===========================================================================
DEFAULT_SETTINGS = {
    # stage 1
    "backbone": "wide_resnet50_2",
    "layers": ["layer2", "layer3"],
    "image_size": 512,            # model input (square). larger = smaller defects, more RAM
    "coreset": 0.1,
    "num_neighbors": 9,
    "holdout_ratio": 0.2,         # normals kept out of training for calibration
    "group_gap_s": 1.0,           # captures closer than this belong to one burst group
    "threshold_policy": "f1",     # f1 | recall
    "recall_target": 0.95,        # used when policy == recall
    "sigma_k": 4.0,               # used when there are no defect samples
    # stage 2
    "defect_types": ["scratch", "dent", "foreign", "crack", "missing"],
    "crop_frac": 0.3,             # crop side = crop_frac * min(h, w)
    "cls_input": 224,
    "cls_epochs": 30,
    "cls_use_normal_class": True,
    # runtime
    "threshold": 0.5,             # UI decision threshold on calibrated score (0.5 = auto threshold)
    "roi": [0.0, 0.0, 1.0, 1.0],
    "mode": "rgb",
    "depth_near": 80.0,
    "depth_far": 500.0,
    "align": {"enabled": False, "jig_w": 160.0, "jig_h": 120.0, "marker_mm": 20.0,
              "margin": 2.0, "px_per_mm": 6.0, "roi_pad": 2.0},
    # test KPI (from the project spec table)
    "kpi": {"metric": "recall", "target": 80.0, "baseline": 65.0, "sota": 92.0,
            "min_samples": 100, "min_types": 5},
}


def _deep_merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_settings() -> dict:
    s = dict(DEFAULT_SETTINGS)
    if os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, encoding="utf-8") as f:
                s = _deep_merge(DEFAULT_SETTINGS, json.load(f))
        except Exception as e:
            print(f"[settings] load failed, using defaults: {e}")
    return s


def save_settings(s: dict):
    tmp = SETTINGS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, ensure_ascii=False, indent=2)
    os.replace(tmp, SETTINGS_PATH)


# ===========================================================================
# PATHS / DATA
# ===========================================================================
def view_root(i):
    return os.path.join(DATASET_ROOT, f"view{i}")


def model_dir(i):
    return os.path.join(MODELS_ROOT, f"view{i}")


def normal_dir(i):
    return os.path.join(view_root(i), "train", "good")


def defect_dir(i, t=None):
    d = os.path.join(view_root(i), "defect")
    return os.path.join(d, t) if t else d


def eval_dir(i):
    return os.path.join(view_root(i), "eval")


def safe_label(s: str) -> str:
    s = "".join(c if (c.isalnum() or c in "-_") else "_" for c in str(s).strip())
    return s[:40] or "unknown"


def list_images(d):
    if not os.path.isdir(d):
        return []
    return sorted(p for p in glob.glob(os.path.join(d, "*")) if p.lower().endswith(IMG_EXT))


def list_labeled(root):
    """root/<label>/*.png -> [(path, label)]"""
    out = []
    if not os.path.isdir(root):
        return out
    for lab in sorted(os.listdir(root)):
        sub = os.path.join(root, lab)
        if os.path.isdir(sub) and not lab.startswith("_"):
            out += [(p, lab) for p in list_images(sub)]
    return out


def counts(i):
    return {
        "normal": len(list_images(normal_dir(i))),
        "defect": {lab: n for lab, n in _count_by_label(defect_dir(i)).items()},
        "eval": {lab: n for lab, n in _count_by_label(eval_dir(i)).items()},
    }


def _count_by_label(root):
    c = {}
    for _, lab in list_labeled(root):
        c[lab] = c.get(lab, 0) + 1
    return c


def save_image(d, rgb, prefix=""):
    os.makedirs(d, exist_ok=True)
    p = os.path.join(d, f"{prefix}{int(time.time() * 1000)}.png")
    cv2.imwrite(p, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    return p


def read_rgb(p):
    bgr = cv2.imread(p, cv2.IMREAD_COLOR)
    return None if bgr is None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _ts_of(p):
    try:
        return int(os.path.splitext(os.path.basename(p))[0].split("_")[-1]) / 1000.0
    except Exception:
        return os.path.getmtime(p)


def split_holdout(paths, ratio=0.2, gap_s=1.0, seed=0):
    """
    Group captures into bursts by time gap, then hold out whole groups.
    Consecutive frames of one burst are near-duplicates; holding out single
    frames would leak them into training and make calibration optimistic.
    """
    paths = sorted(paths, key=_ts_of)
    groups, cur, last = [], [], None
    for p in paths:
        t = _ts_of(p)
        if cur and last is not None and t - last > gap_s:
            groups.append(cur)
            cur = []
        cur.append(p)
        last = t
    if cur:
        groups.append(cur)
    n_hold = max(1, int(round(len(paths) * ratio)))
    if len(groups) >= 3:
        rng = random.Random(seed)
        order = list(range(len(groups)))
        rng.shuffle(order)
        hold, train = [], []
        for gi in order:
            (hold if len(hold) < n_hold else train).extend(groups[gi])
        if train:
            return sorted(train, key=_ts_of), sorted(hold, key=_ts_of), len(groups), True
    # too few groups: hold out the time-tail (least correlated with the rest)
    return paths[:-n_hold], paths[-n_hold:], len(groups), False


# ===========================================================================
# STATUS (per view background job)
# ===========================================================================
_status_lock = threading.Lock()
_STATUS: dict = {}
_job_gate = threading.Lock()   # one heavy job (train / eval) at a time


def _blank():
    return {"state": "idle", "job": "", "message": "", "progress": 0.0}


def set_status(key, **kw):
    with _status_lock:
        _STATUS.setdefault(str(key), _blank()).update(kw)


def get_status(key) -> dict:
    with _status_lock:
        return dict(_STATUS.get(str(key), _blank()))


def is_busy(key):
    return get_status(key)["state"] == "running"


def run_job(key, name, fn, *args):
    def _wrap():
        set_status(key, state="running", job=name, progress=0.02, message=f"{name}: waiting")
        with _job_gate:
            try:
                msg = fn(key, *args) or f"{name} done"
                set_status(key, state="done", progress=1.0, message=msg)
            except Exception as e:
                import traceback
                print(f"\n[{name}] ===== FAILED (view {key}) =====\n{traceback.format_exc()}")
                set_status(key, state="error", message=f"{name} failed: {e}")
    threading.Thread(target=_wrap, daemon=True).start()


def _prog(key, p, msg):
    set_status(key, progress=float(p), message=msg)
    print(f"[view{key}] {int(p * 100):3d}% {msg}")


# ===========================================================================
# STAGE 1 : PatchCore
# ===========================================================================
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


def _link_or_copy(src, dst):
    try:
        os.link(src, dst)
    except Exception:
        shutil.copy2(src, dst)


def first_score(res):
    v = getattr(res, "pred_score", None)
    if v is None:
        return None
    a = np.asarray(v, dtype=float).reshape(-1)
    return float(a[0]) if a.size else None


def first_amap(res):
    v = getattr(res, "anomaly_map", None)
    if v is None:
        return None
    return np.asarray(v, dtype=np.float32).squeeze()


def train_stage1(i, device="CPU"):
    if not HAS_ANOMALIB:
        raise RuntimeError("anomalib not installed (MOCK mode) - cannot train")
    from anomalib.data import Folder
    from anomalib.models import Patchcore
    from anomalib.engine import Engine
    from anomalib.deploy import ExportType

    S = load_settings()
    normals = list_images(normal_dir(i))
    if len(normals) < 15:
        raise RuntimeError(f"need >= 15 normal samples (have {len(normals)})")
    train, hold, n_groups, by_group = split_holdout(
        normals, S["holdout_ratio"], S["group_gap_s"])
    _prog(i, 0.08, f"split: train {len(train)} / hold-out {len(hold)} "
                   f"({n_groups} capture groups{'' if by_group else ', tail split'})")

    work = os.path.join(view_root(i), "_work")
    shutil.rmtree(work, ignore_errors=True)
    tdir = os.path.join(work, "train", "good")
    os.makedirs(tdir)
    for p in train:
        _link_or_copy(p, os.path.join(tdir, os.path.basename(p)))

    size = int(S["image_size"])
    _prog(i, 0.15, f"PatchCore fit ({S['backbone']}, {size}px, coreset {S['coreset']})")
    dm = Folder(name=f"view{i}", root=work, normal_dir="train/good",
                test_split_mode="synthetic", val_split_mode="same_as_test",
                train_batch_size=8, eval_batch_size=8, num_workers=0, seed=0)
    model = Patchcore(backbone=S["backbone"], layers=list(S["layers"]),
                      coreset_sampling_ratio=float(S["coreset"]),
                      num_neighbors=int(S["num_neighbors"]),
                      pre_processor=Patchcore.configure_pre_processor(image_size=(size, size)),
                      post_processor=False, evaluator=False, visualizer=False)
    engine = Engine(enable_progress_bar=False, enable_model_summary=False, logger=False,
                    default_root_dir=os.path.join(work, "results"))
    t0 = time.time()
    engine.fit(datamodule=dm, model=model)
    fit_s = time.time() - t0

    _prog(i, 0.7, "export to OpenVINO")
    _reset_onnx_flag()
    try:
        exported = engine.export(model=model, export_type=ExportType.OPENVINO,
                                 export_root=os.path.join(work, "export"))
    finally:
        _reset_onnx_flag()
    xml = _resolve_xml(str(exported) if exported else os.path.join(work, "export"))
    if not xml:
        raise RuntimeError("exported model.xml not found")

    md = model_dir(i)
    os.makedirs(md, exist_ok=True)
    shutil.copy(xml, os.path.join(md, "model.xml"))
    shutil.copy(os.path.splitext(xml)[0] + ".bin", os.path.join(md, "model.bin"))
    with open(os.path.join(md, "holdout.json"), "w") as f:
        json.dump([os.path.relpath(p, view_root(i)) for p in hold], f)
    meta = {"trained_at": time.strftime("%Y-%m-%d %H:%M:%S"), "n_train": len(train),
            "n_holdout": len(hold), "image_size": size, "backbone": S["backbone"],
            "layers": S["layers"], "coreset": S["coreset"], "fit_s": round(fit_s, 1)}
    with open(os.path.join(md, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    shutil.rmtree(work, ignore_errors=True)

    calib = calibrate_stage1(i, device, base=0.75)
    return (f"stage1 done: train {len(train)}, hold-out {len(hold)}, "
            f"thr raw {calib['thr']:.3f} ({calib['method']})")


def _resolve_xml(path):
    if path.endswith(".xml") and os.path.isfile(path):
        return path
    base = path if os.path.isdir(path) else os.path.dirname(path)
    hits = glob.glob(os.path.join(base, "**", "*.xml"), recursive=True)
    return hits[0] if hits else None


def _holdout_paths(i):
    p = os.path.join(model_dir(i), "holdout.json")
    if not os.path.exists(p):
        return []
    with open(p) as f:
        rel = json.load(f)
    return [q for q in (os.path.join(view_root(i), r) for r in rel) if os.path.exists(q)]


def choose_threshold(neg, pos, policy="f1", recall_target=0.95, sigma_k=4.0):
    """neg = normal raw scores, pos = defect raw scores. Returns (thr, method, stats)."""
    neg = np.asarray(neg, float)
    pos = np.asarray(pos, float)
    mu, sd = float(neg.mean()), float(neg.std())
    if pos.size == 0:
        thr = max(mu + sigma_k * max(sd, 1e-6), float(neg.max()) * 1.02)
        return thr, f"normal-only (mean+{sigma_k}σ)", {}
    vals = np.unique(np.concatenate([neg, pos]))
    cands = np.concatenate([[vals[0] - 1e-6], (vals[:-1] + vals[1:]) / 2, [vals[-1] + 1e-6]])
    best = None
    for t in cands:
        tp = int((pos >= t).sum()); fn = pos.size - tp
        fp = int((neg >= t).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        # margin = distance to the nearest sample (prefer thresholds in wide gaps)
        margin = float(np.min(np.abs(np.concatenate([neg, pos]) - t)))
        if policy == "recall":
            if rec + 1e-9 < recall_target:
                continue
            key = (-fp, margin, t)        # fewest false alarms, then widest gap, then highest
        else:
            key = (f1, margin)
        if best is None or key > best[0]:
            best = (key, float(t), {"precision": prec, "recall": rec, "f1": f1, "fp": fp, "fn": fn})
    if best is None:   # recall target unreachable -> lowest threshold that keeps every defect
        t = float(pos.min()) - 1e-6
        return t, "recall-fallback(min defect)", {}
    return best[1], f"val-{policy}", best[2]


def calibrate_stage1(i, device="CPU", base=0.0):
    """Hold-out normals + defect samples -> raw threshold. No retraining."""
    S = load_settings()
    xml = os.path.join(model_dir(i), "model.xml")
    if not os.path.exists(xml):
        raise RuntimeError("no stage-1 model")
    inf = OpenVINOInferencer(path=xml, device=device)
    hold = _holdout_paths(i)
    if len(hold) < 3:
        raise RuntimeError("hold-out normals missing - retrain stage 1")
    defects = list_labeled(defect_dir(i))
    neg, pos = [], []
    tot = len(hold) + len(defects)
    for k, p in enumerate(hold):
        s = first_score(inf.predict(image=read_rgb(p)))
        if s is not None and np.isfinite(s):
            neg.append(s)
        if k % 5 == 0:
            _prog(i, base + (1 - base) * 0.9 * k / tot, f"calibrating hold-out {k}/{len(hold)}")
    pos_by = {}
    for k, (p, lab) in enumerate(defects):
        s = first_score(inf.predict(image=read_rgb(p)))
        if s is not None and np.isfinite(s):
            pos.append(s)
            pos_by.setdefault(lab, []).append(s)
    thr, method, st = choose_threshold(neg, pos, S["threshold_policy"],
                                       float(S["recall_target"]), float(S["sigma_k"]))
    lo = float(np.median(neg))
    if thr <= lo:
        thr = lo + max(float(np.std(neg)), 1e-3)
    calib = {"lo": lo, "thr": float(thr), "method": method,
             "normal": _stats(neg), "defect": _stats(pos),
             "defect_by_type": {k: _stats(v) for k, v in pos_by.items()},
             "val": st, "calibrated_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(model_dir(i), "calib.json"), "w") as f:
        json.dump(calib, f, indent=2)
    print(f"[calib view{i}] lo={lo:.4f} thr={thr:.4f} method={method} "
          f"normal={calib['normal']} defect={calib['defect']}")
    return calib


def _stats(a):
    a = np.asarray(a, float)
    if a.size == 0:
        return {"n": 0}
    return {"n": int(a.size), "mean": float(a.mean()), "std": float(a.std()),
            "min": float(a.min()), "max": float(a.max()),
            "p50": float(np.percentile(a, 50)), "p95": float(np.percentile(a, 95))}


def to_score(raw, calib):
    """raw distance -> 0..1 where 0 = typical normal, 0.5 = auto threshold."""
    if not calib or "thr" not in calib:
        return float(np.clip(raw, 0, 1))
    lo, thr = float(calib["lo"]), float(calib["thr"])
    return float(np.clip(0.5 * (raw - lo) / max(thr - lo, 1e-9), 0.0, 1.0))


# ===========================================================================
# STAGE 2 : defect-type classifier on heatmap-peak crop
# ===========================================================================
IMNET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMNET_STD = np.array([0.229, 0.224, 0.225], np.float32)
NORMAL_CLASS = "_normal"


def peak_xy(amap, shape_hw):
    h, w = shape_hw
    a = cv2.resize(np.asarray(amap, np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    a = cv2.GaussianBlur(a, (0, 0), max(1.0, min(h, w) / 100))
    y, x = np.unravel_index(int(np.argmax(a)), a.shape)
    return int(x), int(y)


def crop_box(cx, cy, shape_hw, frac):
    h, w = shape_hw
    side = max(16, int(round(frac * min(h, w))))
    side = min(side, h, w)
    x0 = int(np.clip(cx - side // 2, 0, w - side))
    y0 = int(np.clip(cy - side // 2, 0, h - side))
    return x0, y0, side


def crop_at(rgb, cx, cy, frac, out=224):
    x0, y0, s = crop_box(cx, cy, rgb.shape[:2], frac)
    c = rgb[y0:y0 + s, x0:x0 + s]
    return cv2.resize(c, (out, out), interpolation=cv2.INTER_AREA), (x0, y0, s)


def _norm_chw(rgb224):
    x = rgb224.astype(np.float32) / 255.0
    x = (x - IMNET_MEAN) / IMNET_STD
    return x.transpose(2, 0, 1)


def train_stage2(i, device="CPU"):
    import torch
    import torch.nn as nn
    import torchvision

    S = load_settings()
    xml = os.path.join(model_dir(i), "model.xml")
    if not os.path.exists(xml):
        raise RuntimeError("train stage 1 first (crops are located by its heatmap)")
    inf = OpenVINOInferencer(path=xml, device=device)
    frac, size = float(S["crop_frac"]), int(S["cls_input"])

    defects = list_labeled(defect_dir(i))
    by = {}
    for p, lab in defects:
        by.setdefault(lab, []).append(p)
    by = {k: v for k, v in by.items() if len(v) >= 3}
    if len(by) < 1:
        raise RuntimeError("need >= 3 defect samples for at least one type")
    if S["cls_use_normal_class"]:
        normals = _holdout_paths(i) + list_images(normal_dir(i))
        rng = random.Random(0)
        rng.shuffle(normals)
        n_norm = int(min(len(normals), max(10, np.mean([len(v) for v in by.values()]) * 1.5)))
        by[NORMAL_CLASS] = normals[:n_norm]
    classes = sorted(by)
    if len(classes) < 2:
        raise RuntimeError("need >= 2 classes (add another defect type or enable normal class)")

    # locate peaks once with stage 1 (same procedure as at inference time)
    items = []
    tot = sum(len(v) for v in by.values())
    k = 0
    for ci, c in enumerate(classes):
        for p in by[c]:
            rgb = read_rgb(p)
            if rgb is None:
                continue
            amap = first_amap(inf.predict(image=rgb))
            cx, cy = peak_xy(amap, rgb.shape[:2]) if amap is not None else (
                rgb.shape[1] // 2, rgb.shape[0] // 2)
            items.append((rgb, cx, cy, ci, p))
            k += 1
            if k % 5 == 0:
                _prog(i, 0.05 + 0.25 * k / tot, f"locating defects {k}/{tot}")

    # stratified split (20% val where a class has >= 5 samples)
    rng = random.Random(0)
    tr, va = [], []
    for ci in range(len(classes)):
        ci_items = [it for it in items if it[3] == ci]
        rng.shuffle(ci_items)
        nv = len(ci_items) // 5 if len(ci_items) >= 5 else 0
        va += ci_items[:nv]
        tr += ci_items[nv:]

    def sample(it, aug):
        rgb, cx, cy, ci, _ = it
        f = frac
        if aug:
            side = frac * min(rgb.shape[:2])
            cx = cx + rng.uniform(-0.15, 0.15) * side
            cy = cy + rng.uniform(-0.15, 0.15) * side
            f = frac * rng.uniform(0.85, 1.15)
        c, _ = crop_at(rgb, int(cx), int(cy), f, size)
        if aug:
            if rng.random() < 0.5:
                c = c[:, ::-1]
            if rng.random() < 0.5:
                c = c[::-1, :]
            c = np.rot90(c, rng.randint(0, 3))
            c = np.clip(c.astype(np.float32) * rng.uniform(0.9, 1.1) + rng.uniform(-10, 10),
                        0, 255).astype(np.uint8)
        return _norm_chw(np.ascontiguousarray(c)), ci

    torch.manual_seed(0)
    try:
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        pre = "imagenet"
    except Exception as e:
        print(f"[stage2] pretrained weights unavailable ({e}); training from scratch")
        net = torchvision.models.resnet18(weights=None)
        pre = "none"
    net.fc = nn.Linear(net.fc.in_features, len(classes))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    epochs = int(S["cls_epochs"])
    steps_per_epoch = max(4, math.ceil(len(tr) * 4 / 16))   # ~4 augmented views per sample/epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch)
    counts_c = np.bincount([it[3] for it in tr], minlength=len(classes)).astype(float)
    weights = torch.tensor(counts_c.sum() / np.maximum(counts_c, 1) / len(classes), dtype=torch.float32)
    lossf = nn.CrossEntropyLoss(weight=weights)

    def evaluate(split):
        if not split:
            return None
        net.eval()
        ok = 0
        with torch.no_grad():
            for it in split:
                x, y = sample(it, False)
                ok += int(net(torch.from_numpy(x[None])).argmax(1).item() == y)
        return ok / len(split)

    best_acc, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        tl = 0.0
        for _ in range(steps_per_epoch):
            batch = [sample(rng.choice(tr), True) for _ in range(16)]
            x = torch.from_numpy(np.stack([b[0] for b in batch]))
            y = torch.tensor([b[1] for b in batch])
            opt.zero_grad()
            loss = lossf(net(x), y)
            loss.backward()
            opt.step()
            sched.step()
            tl += float(loss)
        acc = evaluate(va)
        score = acc if acc is not None else -tl
        if score >= best_acc:
            best_acc = score
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        _prog(i, 0.3 + 0.6 * (ep + 1) / epochs,
              f"classifier epoch {ep + 1}/{epochs} loss {tl / steps_per_epoch:.3f}"
              + (f" val {acc * 100:.0f}%" if acc is not None else ""))
    net.load_state_dict(best_state)
    net.eval()
    tr_acc = evaluate(tr)
    va_acc = evaluate(va)

    _prog(i, 0.93, "export classifier to OpenVINO")
    if not HAS_OV:
        raise RuntimeError("openvino not installed")
    md = model_dir(i)
    m = ov.convert_model(net, example_input=torch.zeros(1, 3, size, size))
    ov.save_model(m, os.path.join(md, "cls.xml"))
    meta = {"classes": classes, "crop_frac": frac, "input": size, "pretrained": pre,
            "n_per_class": {c: int(sum(1 for it in items if it[3] == ci)) for ci, c in enumerate(classes)},
            "train_acc": tr_acc, "val_acc": va_acc, "n_val": len(va), "epochs": epochs,
            "trained_at": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(os.path.join(md, "cls.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return (f"stage2 done: {len(classes)} classes, train acc {tr_acc * 100:.0f}%"
            + (f", val acc {va_acc * 100:.0f}% (n={len(va)})" if va_acc is not None else ", no val split"))


# ===========================================================================
# INSPECTOR (runtime: stage 1 + stage 2)
# ===========================================================================
class Inspector:
    def __init__(self, i, device="CPU"):
        self.i = i
        self.device = device
        self.lock = threading.Lock()
        self.inf = None
        self.calib = None
        self.cls = None
        self.cls_meta = None
        self.mode = "mock"
        self.load()

    def load(self):
        md = model_dir(self.i)
        xml = os.path.join(md, "model.xml")
        inf = calib = cls = cmeta = None
        mode = "mock"
        if HAS_ANOMALIB and os.path.exists(xml):
            try:
                inf = OpenVINOInferencer(path=xml, device=self.device)
                mode = f"openvino:{self.device}"
                cj = os.path.join(md, "calib.json")
                if os.path.exists(cj):
                    calib = json.load(open(cj))
            except Exception as e:
                print(f"[inspector view{self.i}] stage1 load failed: {e}")
                inf = None
        cx = os.path.join(md, "cls.xml")
        if HAS_OV and inf is not None and os.path.exists(cx):
            try:
                cls = ov.Core().compile_model(cx, self.device)
                cmeta = json.load(open(os.path.join(md, "cls.json"), encoding="utf-8"))
            except Exception as e:
                print(f"[inspector view{self.i}] stage2 load failed: {e}")
                cls = None
        with self.lock:
            self.inf, self.calib, self.cls, self.cls_meta, self.mode = inf, calib, cls, cmeta, mode
        print(f"[inspector view{self.i}] mode={mode} calib={'yes' if calib else 'no'} "
              f"stage2={'yes' if cls is not None else 'no'}")

    @property
    def real(self):
        return self.inf is not None

    @property
    def has_stage2(self):
        return self.cls is not None

    def inspect(self, rgb, threshold=0.5, classify=True):
        """Returns dict: raw, score, label, amap(0..1 or None), type, type_conf, box, ms."""
        t0 = time.perf_counter()
        with self.lock:
            inf, calib, cls, cmeta = self.inf, self.calib, self.cls, self.cls_meta
        if inf is None:
            return self._mock(rgb, threshold, t0)
        res = inf.predict(image=rgb)
        raw = first_score(res)
        raw = 0.0 if raw is None or not np.isfinite(raw) else raw
        amap = first_amap(res)
        score = to_score(raw, calib)
        label = "FAIL" if score >= threshold else "PASS"
        t1 = time.perf_counter()
        out = {"raw": raw, "score": score, "label": label, "type": None, "type_conf": None,
               "probs": None, "box": None, "ms1": (t1 - t0) * 1000, "ms2": 0.0}
        a01 = None
        if amap is not None and amap.size and calib and "thr" in calib:
            lo, thr = float(calib["lo"]), float(calib["thr"])
            a01 = np.clip((amap - lo) / max(2 * (thr - lo), 1e-9), 0, 1)
        out["amap"] = a01
        if classify and label == "FAIL" and cls is not None and amap is not None:
            cx, cy = peak_xy(amap, rgb.shape[:2])
            crop, box = crop_at(rgb, cx, cy, float(cmeta["crop_frac"]), int(cmeta["input"]))
            logits = cls(_norm_chw(crop)[None])[0][0]
            e = np.exp(logits - logits.max())
            p = e / e.sum()
            k = int(np.argmax(p))
            out.update(type=cmeta["classes"][k], type_conf=float(p[k]), box=box,
                       probs={c: float(v) for c, v in zip(cmeta["classes"], p)})
            out["ms2"] = (time.perf_counter() - t1) * 1000
        out["ms"] = (time.perf_counter() - t0) * 1000
        return out

    def _mock(self, rgb, threshold, t0):
        f = rgb.astype(np.float32)
        sat = cv2.GaussianBlur(f.max(2) - f.min(2), (0, 0), 4)
        a01 = np.clip((sat - 30.0) / 100.0, 0, 1)
        s = float(a01.max())
        ms = (time.perf_counter() - t0) * 1000
        return {"raw": s, "score": s, "label": "FAIL" if s >= threshold else "PASS",
                "amap": a01, "type": None, "type_conf": None, "probs": None, "box": None,
                "ms": ms, "ms1": ms, "ms2": 0.0}


# ===========================================================================
# EVALUATION (test-spec metrics)
# ===========================================================================
def _wilson(k, n, z=1.96):
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _auroc(neg, pos):
    if not neg or not pos:
        return None
    allv = np.concatenate([neg, pos])
    ranks = allv.argsort().argsort().astype(float) + 1
    # average ranks for ties
    for v in np.unique(allv):
        m = allv == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    rp = ranks[len(neg):].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def _pct(x):
    return None if x is None else round(100.0 * x, 2)


def binary_metrics(gt_pos, pred_pos):
    gt = np.asarray(gt_pos, bool)
    pr = np.asarray(pred_pos, bool)
    tp = int((gt & pr).sum()); fn = int((gt & ~pr).sum())
    fp = int((~gt & pr).sum()); tn = int((~gt & ~pr).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    n = tp + fn + fp + tn
    return {"tp": tp, "fn": fn, "fp": fp, "tn": tn, "n": n,
            "precision": _pct(prec), "recall": _pct(rec), "f1": _pct(f1),
            "accuracy": _pct((tp + tn) / n if n else None),
            "fnr": _pct(fn / (tp + fn) if tp + fn else None),
            "fpr": _pct(fp / (fp + tn) if fp + tn else None),
            "recall_ci95": [_pct(v) for v in _wilson(tp, tp + fn)],
            "precision_ci95": [_pct(v) for v in _wilson(tp, tp + fp)]}


def evaluate(i, device="CPU", src_dir=None, preprocess=None, progress=None):
    """
    Run the full 2-stage pipeline on a labeled folder (good/ + <type>/) and
    compute test-spec metrics. Writes reports/view{i}_<ts>/ and returns report dict.
    preprocess: optional fn(rgb)->rgb|None (alignment / ROI for raw frames).
    """
    S = load_settings()
    src = src_dir or eval_dir(i)
    samples = list_labeled(src)
    if not samples:
        raise RuntimeError(f"no evaluation images in {src} (expected good/ and <type>/ folders)")
    insp = Inspector(i, device)
    if not insp.real:
        raise RuntimeError("no real stage-1 model loaded (MOCK) - evaluation refused")
    thr = float(S["threshold"])
    rows = []
    for k, (p, lab) in enumerate(samples):
        rgb = read_rgb(p)
        reason = ""
        if rgb is not None and preprocess is not None:
            rgb2 = preprocess(rgb)
            if rgb2 is None:
                reason = "preprocess failed (markers not found)"
            rgb = rgb2
        if rgb is None:
            r = {"raw": None, "score": None, "label": "FAIL", "type": None, "type_conf": None,
                 "ms": 0.0, "ms1": 0.0, "ms2": 0.0}
            reason = reason or "unreadable"
        else:
            r = insp.inspect(rgb, thr, classify=True)
        gt_pos = lab.lower() != "good"
        rows.append({"file": os.path.relpath(p, src), "gt": "defect" if gt_pos else "good",
                     "gt_type": lab if gt_pos else "", "raw": r["raw"], "score": r["score"],
                     "pred": "defect" if r["label"] == "FAIL" else "good",
                     "pred_type": r.get("type") or "", "type_conf": r.get("type_conf"),
                     "ms": r["ms"], "ms1": r["ms1"], "ms2": r["ms2"], "note": reason})
        if progress and (k % 3 == 0 or k == len(samples) - 1):
            progress((k + 1) / len(samples), f"evaluating {k + 1}/{len(samples)}")

    gt = [r["gt"] == "defect" for r in rows]
    pr = [r["pred"] == "defect" for r in rows]
    s1 = binary_metrics(gt, pr)
    neg = [r["raw"] for r in rows if r["gt"] == "good" and r["raw"] is not None]
    pos = [r["raw"] for r in rows if r["gt"] == "defect" and r["raw"] is not None]
    s1["auroc"] = _pct(_auroc(neg, pos))
    s1["threshold_score"] = thr
    s1["threshold_raw"] = (insp.calib or {}).get("thr")

    # reference only: best-F1 threshold ON THE TEST SET (must not be used to tune for the test)
    if neg and pos:
        t_best, _, st = choose_threshold(neg, pos, "f1")
        s1["oracle_best_f1"] = {"raw_thr": t_best, "f1": _pct(st.get("f1")),
                                "precision": _pct(st.get("precision")), "recall": _pct(st.get("recall"))}

    types = sorted({r["gt_type"] for r in rows if r["gt_type"]})
    per_type = {}
    for t in types:
        sub = [r for r in rows if r["gt_type"] == t]
        det = sum(1 for r in sub if r["pred"] == "defect")
        per_type[t] = {"n": len(sub), "detected": det, "recall": _pct(det / len(sub)),
                       "type_correct": sum(1 for r in sub if r["pred"] == "defect" and r["pred_type"] == t)}

    # stage 2: type classification on correctly detected defects
    s2 = None
    if insp.has_stage2:
        det = [r for r in rows if r["gt"] == "defect" and r["pred"] == "defect"]
        labels = sorted(set(types) | set(insp.cls_meta["classes"]))
        cm = {a: {b: 0 for b in labels} for a in types}
        for r in det:
            if r["pred_type"] in cm.get(r["gt_type"], {}):
                cm[r["gt_type"]][r["pred_type"]] += 1
        ok = sum(1 for r in det if r["pred_type"] == r["gt_type"])
        f1s = []
        for t in types:
            tp_ = cm[t].get(t, 0)
            fp_ = sum(cm[a].get(t, 0) for a in types if a != t)
            fn_ = sum(cm[t].values()) - tp_
            p_ = tp_ / (tp_ + fp_) if tp_ + fp_ else 0.0
            r_ = tp_ / (tp_ + fn_) if tp_ + fn_ else 0.0
            f1s.append(2 * p_ * r_ / (p_ + r_) if p_ + r_ else 0.0)
        unknown = [t for t in types if t not in insp.cls_meta["classes"]]
        s2 = {"n_detected": len(det), "type_accuracy": _pct(ok / len(det) if det else None),
              "macro_f1": _pct(float(np.mean(f1s)) if f1s else None),
              "confusion": cm, "classes": insp.cls_meta["classes"],
              "untrained_types": unknown,
              "end_to_end_type_accuracy": _pct(ok / sum(gt) if sum(gt) else None)}

    ms = np.array([r["ms"] for r in rows if r["raw"] is not None], float)
    timing = {"mean_ms": float(ms.mean()) if ms.size else None,
              "std_ms": float(ms.std()) if ms.size else None,
              "max_ms": float(ms.max()) if ms.size else None,
              "p95_ms": float(np.percentile(ms, 95)) if ms.size else None,
              "fps": float(1000.0 / ms.mean()) if ms.size and ms.mean() > 0 else None,
              "device": device}

    kpi = dict(S["kpi"])
    val = s1.get(kpi["metric"])
    kpi["achieved"] = val
    kpi["pass"] = val is not None and val >= float(kpi["target"])
    warnings = []
    if s1["n"] < int(kpi["min_samples"]):
        warnings.append(f"sample count {s1['n']} < spec {kpi['min_samples']}")
    if len(types) < int(kpi["min_types"]):
        warnings.append(f"defect types {len(types)} < spec {kpi['min_types']}")
    if s1["tp"] + s1["fn"] == 0:
        warnings.append("no defect samples in the test set")
    if s1["fp"] + s1["tn"] == 0:
        warnings.append("no normal samples in the test set (precision meaningless)")
    if any(r["note"] for r in rows):
        warnings.append(f"{sum(1 for r in rows if r['note'])} images failed preprocessing (counted as FAIL)")

    report = {"view": i, "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "source": os.path.abspath(src), "n_good": s1["fp"] + s1["tn"],
              "n_defect": s1["tp"] + s1["fn"], "types": types,
              "stage1": s1, "per_type": per_type, "stage2": s2, "timing": timing,
              "kpi": kpi, "warnings": warnings,
              "model": _read_json(os.path.join(model_dir(i), "meta.json")),
              "calib": insp.calib, "classifier": insp.cls_meta,
              "settings": {k: S[k] for k in ("image_size", "coreset", "backbone", "layers",
                                             "threshold_policy", "threshold", "crop_frac")}}
    out = os.path.join(REPORTS_ROOT, f"view{i}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out, "results.csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out, "report.html"), "w", encoding="utf-8") as f:
        f.write(render_report_html(report, rows))
    report["dir"] = out
    with open(os.path.join(REPORTS_ROOT, f"view{i}_latest.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False)
    return report


def _read_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def latest_report(i):
    return _read_json(os.path.join(REPORTS_ROOT, f"view{i}_latest.json"))


def _f(v, suf="", nd=1):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}{suf}"
    return f"{v}{suf}"


def render_report_html(rep, rows):
    e = _html.escape
    s1, k, tm = rep["stage1"], rep["kpi"], rep["timing"]
    ci = s1.get("recall_ci95") or [None, None]
    verdict = "달성" if k["pass"] else "미달"
    vcol = "#1f7a32" if k["pass"] else "#b3261e"
    pt_rows = "".join(
        f"<tr><td>{e(t)}</td><td>{v['n']}</td><td>{v['detected']}</td><td>{_f(v['recall'], '%')}</td>"
        f"<td>{v['type_correct'] if rep['stage2'] else '-'}</td></tr>"
        for t, v in rep["per_type"].items())
    s2html = ""
    s2 = rep["stage2"]
    if s2:
        labs = sorted({c for row in s2["confusion"].values() for c in row})
        head = "".join(f"<th>{e(c)}</th>" for c in labs)
        body = "".join(
            "<tr><th>" + e(a) + "</th>" + "".join(f"<td>{row.get(c, 0)}</td>" for c in labs) + "</tr>"
            for a, row in s2["confusion"].items())
        s2html = f"""
<h2>2단계 · 불량 유형 분류</h2>
<table><tr><th>검출된 불량 수</th><td>{s2['n_detected']}</td><th>유형 정확도</th><td>{_f(s2['type_accuracy'], '%')}</td>
<th>Macro-F1</th><td>{_f(s2['macro_f1'], '%')}</td><th>End-to-end</th><td>{_f(s2['end_to_end_type_accuracy'], '%')}</td></tr></table>
<p class="sm">행 = 실제 유형, 열 = 예측 유형 (1단계에서 검출된 불량만 대상)</p>
<table><tr><th></th>{head}</tr>{body}</table>
{"<p class='warn'>분류기 미학습 유형: " + e(", ".join(s2['untrained_types'])) + "</p>" if s2['untrained_types'] else ""}"""
    miss = [r for r in rows if r["gt"] != r["pred"]]
    miss_html = "".join(
        f"<tr><td>{e(r['file'])}</td><td>{e(r['gt'])}{(' / ' + e(r['gt_type'])) if r['gt_type'] else ''}</td>"
        f"<td>{e(r['pred'])}</td><td>{_f(r['score'], '', 3)}</td><td>{e(r['note'])}</td></tr>"
        for r in miss[:200])
    warn = "".join(f"<li>{e(w)}</li>" for w in rep["warnings"])
    ob = s1.get("oracle_best_f1")
    return f"""<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>불량 검출 시험 리포트</title>
<style>
body{{font-family:-apple-system,"Malgun Gothic",sans-serif;max-width:960px;margin:24px auto;padding:0 16px;color:#1d1d1d;background:#fff}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:26px 0 8px;border-bottom:2px solid #333;padding-bottom:4px}}
table{{border-collapse:collapse;width:100%;margin:6px 0;font-size:13px}}
th,td{{border:1px solid #bbb;padding:5px 8px;text-align:center}} th{{background:#f0f0f0}}
.kpi{{display:flex;gap:12px;flex-wrap:wrap}} .box{{flex:1;min-width:150px;border:1px solid #bbb;border-radius:6px;padding:10px}}
.box .v{{font-size:24px;font-weight:700}} .box .l{{font-size:12px;color:#555}}
.sm{{font-size:12px;color:#555}} .warn{{color:#b3261e}} .verdict{{color:{vcol};font-weight:800}}
@media print{{body{{margin:0}}}}
</style></head><body>
<h1>불량 검출율 시험 리포트 (View {rep['view']})</h1>
<div class="sm">생성 {e(rep['created_at'])} · 시료 경로 {e(rep['source'])}</div>

<h2>핵심 성능지표</h2>
<div class="kpi">
 <div class="box"><div class="l">지표 ({e(k['metric'])})</div><div class="v">{_f(k['achieved'], '%')}</div>
   <div class="sm">목표 {k['target']}% · 개발전 {k['baseline']}% · 세계최고 {k['sota']}%</div></div>
 <div class="box"><div class="l">판정</div><div class="v verdict">{verdict}</div></div>
 <div class="box"><div class="l">Recall 95% 신뢰구간</div><div class="v" style="font-size:18px">{_f(ci[0], '%')} ~ {_f(ci[1], '%')}</div></div>
</div>
{"<ul class='warn'>" + warn + "</ul>" if warn else ""}

<h2>1단계 · 양품/불량 판정</h2>
<table>
<tr><th>시료 수</th><th>정상</th><th>불량</th><th>유형 수</th><th>TP</th><th>FN</th><th>FP</th><th>TN</th></tr>
<tr><td>{s1['n']}</td><td>{rep['n_good']}</td><td>{rep['n_defect']}</td><td>{len(rep['types'])}</td>
<td>{s1['tp']}</td><td>{s1['fn']}</td><td>{s1['fp']}</td><td>{s1['tn']}</td></tr></table>
<table>
<tr><th>Precision</th><th>Recall</th><th>F1</th><th>Accuracy</th><th>미탐율(FNR)</th><th>과검율(FPR)</th><th>AUROC</th></tr>
<tr><td>{_f(s1['precision'], '%')}</td><td>{_f(s1['recall'], '%')}</td><td>{_f(s1['f1'], '%')}</td>
<td>{_f(s1['accuracy'], '%')}</td><td>{_f(s1['fnr'], '%')}</td><td>{_f(s1['fpr'], '%')}</td><td>{_f(s1['auroc'], '%')}</td></tr></table>
<p class="sm">판정 임계값: score {s1['threshold_score']} (raw {_f(s1['threshold_raw'], '', 4)}) — 학습 시 hold-out 정상 및 불량 샘플로 결정, 시험셋으로 조정하지 않음.
{f"참고: 시험셋 기준 사후 최적 F1 {_f(ob['f1'], '%')} (raw {ob['raw_thr']:.4f}) — 튜닝 용도로 사용 금지." if ob else ""}</p>

<h2>불량 유형별 검출</h2>
<table><tr><th>유형</th><th>시료</th><th>검출</th><th>검출율</th><th>유형 정답</th></tr>{pt_rows}</table>
{s2html}

<h2>처리 시간</h2>
<table><tr><th>장치</th><th>평균</th><th>표준편차</th><th>P95</th><th>최대</th><th>처리량</th></tr>
<tr><td>{e(str(tm['device']))}</td><td>{_f(tm['mean_ms'], ' ms')}</td><td>{_f(tm['std_ms'], ' ms')}</td>
<td>{_f(tm['p95_ms'], ' ms')}</td><td>{_f(tm['max_ms'], ' ms')}</td><td>{_f(tm['fps'], ' img/s')}</td></tr></table>

<h2>오판정 목록 ({len(miss)}건)</h2>
<table><tr><th>파일</th><th>정답</th><th>예측</th><th>score</th><th>비고</th></tr>{miss_html or '<tr><td colspan=5>없음</td></tr>'}</table>

<h2>모델 정보</h2>
<pre class="sm">{e(json.dumps({'model': rep['model'], 'settings': rep['settings'], 'calib_method': (rep['calib'] or {}).get('method')}, ensure_ascii=False, indent=2))}</pre>
</body></html>"""


# ===========================================================================
# CLI
# ===========================================================================
def _cli():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train1", "train2", "recal", "eval"])
    ap.add_argument("--view", type=int, default=0)
    ap.add_argument("--device", default="CPU")
    ap.add_argument("--dir", default=None, help="eval folder (good/ + <type>/)")
    a = ap.parse_args()
    if a.cmd == "train1":
        print(train_stage1(a.view, a.device))
    elif a.cmd == "train2":
        print(train_stage2(a.view, a.device))
    elif a.cmd == "recal":
        print(calibrate_stage1(a.view, a.device))
    else:
        rep = evaluate(a.view, a.device, a.dir,
                       progress=lambda p, m: print(f"\r{m}", end="", flush=True))
        s1 = rep["stage1"]
        print(f"\nP {s1['precision']}  R {s1['recall']}  F1 {s1['f1']}  FNR {s1['fnr']}  "
              f"FPR {s1['fpr']}  AUROC {s1['auroc']}")
        print(f"KPI {rep['kpi']['metric']} {rep['kpi']['achieved']} / target {rep['kpi']['target']} "
              f"-> {'PASS' if rep['kpi']['pass'] else 'FAIL'}")
        if rep["stage2"]:
            print(f"stage2 type accuracy {rep['stage2']['type_accuracy']}")
        for w in rep["warnings"]:
            print("WARN:", w)
        print("report:", rep["dir"])


if __name__ == "__main__":
    _cli()
