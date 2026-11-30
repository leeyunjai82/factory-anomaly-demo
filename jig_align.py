"""
jig_align.py - ArUco 4-marker jig alignment for PatchCore input normalization.

Jig layout (top view, mm, origin = jig top-left):

    [ID0] ---------------- [ID1]
      |                      |
      |     inspection       |
      |        area          |
      |                      |
    [ID3] ---------------- [ID2]

Every marker's 4 corners (16 points total) are mapped to their known mm
positions, a homography is fitted with RANSAC, and the frame is warped into a
fixed, metric top-down image (px_per_mm). The same physical point on the jig
always lands on the same output pixel, so PatchCore sees no position / rotation
/ scale variation from conveyor placement.

Usage:
  # 1) print markers (exact mm size at the given DPI)
  python jig_align.py make --marker-mm 20 --dpi 600 --out markers.png

  # 2) self-test on a synthetic jig with random perspective
  python jig_align.py selftest

  # 3) align a folder of captured images
  python jig_align.py align --in raw_dir --out aligned_dir \
      --jig-w 160 --jig-h 120 --marker-mm 20 --px-per-mm 10

Requires: opencv-contrib-python (or opencv-python >= 4.7), numpy
"""
import argparse
import glob
import os
import sys

import cv2
import numpy as np

DICT_ID = cv2.aruco.DICT_4X4_50
MARKER_IDS = (0, 1, 2, 3)  # TL, TR, BR, BL


# ---------------------------------------------------------------------------
# Jig geometry
# ---------------------------------------------------------------------------
class JigLayout:
    """Physical layout in mm. Markers sit inside the jig corners with `margin`."""

    def __init__(self, jig_w, jig_h, marker_mm, margin=0.0, roi_pad=2.0):
        self.w, self.h = float(jig_w), float(jig_h)
        self.s = float(marker_mm)
        self.m = float(margin)
        self.roi_pad = float(roi_pad)
        m, s, w, h = self.m, self.s, self.w, self.h
        # top-left corner of each marker (mm)
        self.origin = {
            0: (m, m),
            1: (w - m - s, m),
            2: (w - m - s, h - m - s),
            3: (m, h - m - s),
        }

    def marker_corners_mm(self, mid):
        """ArUco corner order: TL, TR, BR, BL."""
        x, y = self.origin[mid]
        s = self.s
        return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], np.float32)

    def roi_mm(self):
        """Inspection area = region between markers (markers excluded)."""
        x0 = self.m + self.s + self.roi_pad
        y0 = self.m + self.s + self.roi_pad
        x1 = self.w - self.m - self.s - self.roi_pad
        y1 = self.h - self.m - self.s - self.roi_pad
        return x0, y0, x1, y1


# ---------------------------------------------------------------------------
# Detection + alignment
# ---------------------------------------------------------------------------
def make_detector():
    dic = cv2.aruco.getPredefinedDictionary(DICT_ID)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    params.cornerRefinementWinSize = 5
    params.cornerRefinementMaxIterations = 50
    params.cornerRefinementMinAccuracy = 0.01
    return cv2.aruco.ArucoDetector(dic, params)


class JigAligner:
    def __init__(self, layout: JigLayout, px_per_mm=10.0, min_markers=3,
                 max_reproj_mm=0.5, crop_roi=True):
        self.L = layout
        self.ppm = float(px_per_mm)
        self.min_markers = int(min_markers)
        self.max_reproj_mm = float(max_reproj_mm)
        self.crop_roi = crop_roi
        self.det = make_detector()

    def detect(self, bgr):
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
        corners, ids, _ = self.det.detectMarkers(gray)
        found = {}
        if ids is not None:
            for c, i in zip(corners, ids.flatten()):
                i = int(i)
                if i in MARKER_IDS and i not in found:
                    found[i] = c.reshape(4, 2).astype(np.float32)
        return found

    def align(self, bgr, target=None):
        """
        Detect markers on `bgr`, warp `target` (default: bgr itself).
        `target` must be pixel-aligned with `bgr` (e.g. depth aligned to color).
        Returns (aligned_img, info). aligned_img is None on failure.
        info: {ok, markers, reproj_mm, reason}
        """
        if target is None:
            target = bgr
        found = self.detect(bgr)
        info = {"ok": False, "markers": sorted(found), "reproj_mm": None, "reason": ""}
        if len(found) < self.min_markers:
            info["reason"] = f"markers {len(found)}/{self.min_markers}"
            return None, info

        src = np.concatenate([found[i] for i in sorted(found)])
        dst_mm = np.concatenate([self.L.marker_corners_mm(i) for i in sorted(found)])
        H, inl = cv2.findHomography(src, dst_mm, cv2.RANSAC, 1.0)
        if H is None:
            info["reason"] = "homography failed"
            return None, info

        proj = cv2.perspectiveTransform(src.reshape(-1, 1, 2), H).reshape(-1, 2)
        err = float(np.sqrt(((proj - dst_mm) ** 2).sum(1)).mean())
        info["reproj_mm"] = err
        if err > self.max_reproj_mm:
            info["reason"] = f"reprojection {err:.3f}mm > {self.max_reproj_mm}mm"
            return None, info

        # mm -> output pixels
        if self.crop_roi:
            x0, y0, x1, y1 = self.L.roi_mm()
        else:
            x0, y0, x1, y1 = 0.0, 0.0, self.L.w, self.L.h
        S = np.array([[self.ppm, 0, -x0 * self.ppm],
                      [0, self.ppm, -y0 * self.ppm],
                      [0, 0, 1]], np.float64)
        out_w = int(round((x1 - x0) * self.ppm))
        out_h = int(round((y1 - y0) * self.ppm))
        warped = cv2.warpPerspective(target, S @ H, (out_w, out_h),
                                     flags=cv2.INTER_CUBIC,
                                     borderMode=cv2.BORDER_REPLICATE)
        info["ok"] = True
        return warped, info


# ---------------------------------------------------------------------------
# Marker sheet generation
# ---------------------------------------------------------------------------
def make_marker_sheet(marker_mm, dpi, out_path):
    dic = cv2.aruco.getPredefinedDictionary(DICT_ID)
    px = int(round(marker_mm / 25.4 * dpi))
    quiet = int(round(px * 0.25))  # white border >= 1 module recommended
    tiles = []
    for i in MARKER_IDS:
        m = cv2.aruco.generateImageMarker(dic, i, px)
        m = cv2.copyMakeBorder(m, quiet, quiet, quiet, quiet,
                               cv2.BORDER_CONSTANT, value=255)
        cv2.putText(m, f"ID{i}", (4, quiet - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    max(0.4, quiet / 60), 0, 1, cv2.LINE_AA)
        tiles.append(m)
    gap = np.full((tiles[0].shape[0], quiet), 255, np.uint8)
    sheet = np.hstack([t if k == 0 else np.hstack([gap, t]) for k, t in enumerate(tiles)])
    cv2.imwrite(out_path, sheet, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    print(f"[make] {out_path}: marker {marker_mm}mm = {px}px @ {dpi}dpi "
          f"(print at 100% scale, no 'fit to page')")


# ---------------------------------------------------------------------------
# Self-test: synthetic jig + random perspective -> align -> compare
# ---------------------------------------------------------------------------
def _render_jig(L: JigLayout, ppm):
    W, H = int(L.w * ppm), int(L.h * ppm)
    img = np.full((H, W, 3), 200, np.uint8)
    dic = cv2.aruco.getPredefinedDictionary(DICT_ID)
    s = int(round(L.s * ppm))
    for i in MARKER_IDS:
        x, y = L.origin[i]
        m = cv2.aruco.generateImageMarker(dic, i, s)
        x, y = int(round(x * ppm)), int(round(y * ppm))
        img[y:y + s, x:x + s] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)
    # "part" with fine texture in the middle
    cx, cy = W // 2, H // 2
    cv2.circle(img, (cx, cy), int(25 * ppm), (60, 90, 140), -1)
    for k in range(0, int(50 * ppm), max(2, int(ppm))):
        cv2.line(img, (cx - int(25 * ppm) + k, cy - 5), (cx - int(25 * ppm) + k, cy + 5),
                 (230, 230, 230), 1)
    return img


def selftest(n=20, seed=0):
    rng = np.random.default_rng(seed)
    L = JigLayout(160, 120, 20, margin=2)
    ppm_src = 12.0
    ref = _render_jig(L, ppm_src)
    A = JigAligner(L, px_per_mm=10.0)
    ref_aligned, info = A.align(ref)
    assert info["ok"], info
    errs, fails = [], 0
    for _ in range(n):
        h, w = ref.shape[:2]
        canvas_w, canvas_h = 1600, 1200
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        # random placement: shift, rotation, scale, mild perspective
        ang = np.deg2rad(rng.uniform(-25, 25))
        sc = rng.uniform(0.4, 0.55)  # keep whole jig inside frame
        c = np.array([canvas_w / 2 + rng.uniform(-150, 150),
                      canvas_h / 2 + rng.uniform(-100, 100)])
        R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        dst = (src - [w / 2, h / 2]) @ R.T * sc + c
        dst += rng.normal(0, 8, dst.shape)  # perspective
        M = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
        frame = cv2.warpPerspective(ref, M, (canvas_w, canvas_h),
                                    borderValue=(40, 40, 40))
        frame = cv2.GaussianBlur(frame, (3, 3), 0.6)
        frame = np.clip(frame + rng.normal(0, 3, frame.shape), 0, 255).astype(np.uint8)
        out, inf = A.align(frame)
        if not inf["ok"]:
            fails += 1
            continue
        d = cv2.absdiff(out, ref_aligned).astype(np.float32).mean()
        errs.append((inf["reproj_mm"], d))
    if errs:
        e = np.array(errs)
        print(f"[selftest] ok {len(errs)}/{n}, fail {fails} | "
              f"reproj mean {e[:,0].mean():.3f}mm max {e[:,0].max():.3f}mm | "
              f"pixel diff vs ref mean {e[:,1].mean():.2f} max {e[:,1].max():.2f} (0-255)")
    else:
        print(f"[selftest] all {n} failed")
    return fails == 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("make")
    a.add_argument("--marker-mm", type=float, default=20)
    a.add_argument("--dpi", type=int, default=600)
    a.add_argument("--out", default="markers.png")

    sub.add_parser("selftest")

    b = sub.add_parser("align")
    b.add_argument("--in", dest="inp", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--jig-w", type=float, required=True, help="jig width mm")
    b.add_argument("--jig-h", type=float, required=True, help="jig height mm")
    b.add_argument("--marker-mm", type=float, required=True)
    b.add_argument("--margin", type=float, default=0.0, help="marker inset from jig edge mm")
    b.add_argument("--px-per-mm", type=float, default=10.0)
    b.add_argument("--full", action="store_true", help="keep whole jig (no ROI crop)")
    args = ap.parse_args()

    if args.cmd == "make":
        make_marker_sheet(args.marker_mm, args.dpi, args.out)
    elif args.cmd == "selftest":
        sys.exit(0 if selftest() else 1)
    elif args.cmd == "align":
        L = JigLayout(args.jig_w, args.jig_h, args.marker_mm, args.margin)
        A = JigAligner(L, px_per_mm=args.px_per_mm, crop_roi=not args.full)
        os.makedirs(args.out, exist_ok=True)
        files = sorted(glob.glob(os.path.join(args.inp, "*.png")) +
                       glob.glob(os.path.join(args.inp, "*.jpg")))
        ok = 0
        for p in files:
            img = cv2.imread(p)
            out, info = A.align(img)
            if out is None:
                print(f"[skip] {os.path.basename(p)}: {info['reason']}")
                continue
            cv2.imwrite(os.path.join(args.out, os.path.splitext(os.path.basename(p))[0] + ".png"), out)
            ok += 1
        print(f"[align] {ok}/{len(files)} aligned -> {args.out}")


if __name__ == "__main__":
    main()
