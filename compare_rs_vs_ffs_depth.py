"""RealSense 深度 と Fast-FoundationStereo (FFS) 深度の比較スクリプト．

同一フレームセットから
  - RGB
  - RealSense 深度（RGB に align, フィルタ無し = raw）
  - RealSense 深度（本番と同じ depth_filter_like_viewer をかけたもの = filtered）
  - 赤外線 左右画像
を保存し，左右赤外線画像から FFS で深度を推定して RGB 座標に揃え，3 者を比較する．

使い方:
  # 撮影して比較（Enter で 1 枚ずつ撮影, q で終了）
  python compare_rs_vs_ffs_depth.py capture --out ../FFS比較/20261202

  # 保存済みショットを再処理（FFS のパラメータを変えて試す時など）
  python compare_rs_vs_ffs_depth.py process ../FFS比較/20261202/shot_000

  # 統計の範囲を ROI に絞る（x,y,w,h, RGB 画素座標）
  python compare_rs_vs_ffs_depth.py process ../FFS比較/20261202/shot_000 --roi 300,100,700,500

FFS は別 venv で実行する（SAM3 環境を汚さないため）．既定のパスは下の
DEFAULT_FFS_* で，環境変数 FFS_PYTHON / FFS_REPOSITORY / FFS_MODEL_WEIGHTS で上書きできる．
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from storage_ffs_depth import (
    _extrinsics_dict,
    _intrinsics_dict,
    align_rectified_left_depth_to_rgb,
    disparity_to_metric_depth,
    rectify_stereo_pair,
)

HOME = Path.home()
DEFAULT_FFS_REPOSITORY = HOME / "Fast-FoundationStereo"
DEFAULT_FFS_PYTHON = DEFAULT_FFS_REPOSITORY / ".venv_ffs" / "bin" / "python"
DEFAULT_FFS_WEIGHTS = (
    DEFAULT_FFS_REPOSITORY / "weights" / "23-36-37" / "model_best_bp2_serialize.pth"
)
RUNNER = Path(__file__).resolve().with_name("fast_foundation_stereo_runner.py")

# 比較で「正常な深度」とみなす範囲 [m]．これ外は異常値として数える．
VALID_MIN_M = 0.10
VALID_MAX_M = 1.50
# 65.535 m（uint16 最大値 × 0.001）付近を「65m 異常値」として別カウント
SATURATED_MIN_M = 60.0
# RS と FFS の差がこれを超えたら「不一致」とみなす [m]
DISAGREE_THRESHOLD_M = 0.010


# ---------------------------------------------------------------------------
# 撮影
# ---------------------------------------------------------------------------

def depth_filter_like_viewer(rs, raw_depth_frame):
    """detection/pro_handbook/sam_py_demo/Storage_rev.py と同一のフィルタ（本番と揃える）．"""
    spat = rs.spatial_filter()
    spat.set_option(rs.option.filter_magnitude, 2.0)
    spat.set_option(rs.option.filter_smooth_alpha, 0.5)
    spat.set_option(rs.option.filter_smooth_delta, 20.0)
    hole_fill = rs.hole_filling_filter()
    depth_to_disparity = rs.disparity_transform(True)
    disparity_to_depth = rs.disparity_transform(False)
    filtered = depth_to_disparity.process(raw_depth_frame)
    filtered = spat.process(filtered)
    filtered = disparity_to_depth.process(filtered)
    filtered = hole_fill.process(filtered)
    return filtered.as_depth_frame()


def capture_session(out_dir: Path, width: int, height: int, fps: int,
                    emitter: bool, args: argparse.Namespace) -> None:
    import pyrealsense2 as rs

    out_dir.mkdir(parents=True, exist_ok=True)
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
    config.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)
    config.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, fps)
    profile = pipeline.start(config)
    try:
        depth_sensor = profile.get_device().first_depth_sensor()
        if depth_sensor.supports(rs.option.emitter_enabled):
            depth_sensor.set_option(rs.option.emitter_enabled, 1.0 if emitter else 0.0)
        depth_scale = float(depth_sensor.get_depth_scale())
        align = rs.align(rs.stream.color)

        color_profile = rs.video_stream_profile(profile.get_stream(rs.stream.color))
        depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
        left_profile = rs.video_stream_profile(profile.get_stream(rs.stream.infrared, 1))
        right_profile = rs.video_stream_profile(profile.get_stream(rs.stream.infrared, 2))
        calibration_base = {
            "color_intrinsics": _intrinsics_dict(color_profile.get_intrinsics()),
            "depth_intrinsics": _intrinsics_dict(depth_profile.get_intrinsics()),
            "infrared_left_intrinsics": _intrinsics_dict(left_profile.get_intrinsics()),
            "infrared_right_intrinsics": _intrinsics_dict(right_profile.get_intrinsics()),
            "infrared_left_to_right": _extrinsics_dict(
                left_profile.get_extrinsics_to(right_profile)),
            "infrared_left_to_color": _extrinsics_dict(
                left_profile.get_extrinsics_to(color_profile)),
            "depth_to_color": _extrinsics_dict(
                depth_profile.get_extrinsics_to(color_profile)),
            "depth_scale": depth_scale,
            "emitter_enabled": bool(emitter),
            "stream_size": [width, height, fps],
            "rotation_convention": ROTATION_CONVENTION,
        }

        for _ in range(30):  # 自動露光の安定待ち
            pipeline.wait_for_frames()

        shot_index = len(sorted(out_dir.glob("shot_*")))
        while True:
            key = input(f"[shot_{shot_index:03d}] メジャー値[mm]を入力して Enter で撮影"
                        "（空 Enter なら記録なし）/ q で終了: ").strip()
            if key.lower() == "q":
                break
            tape_mm = None
            if key:
                try:
                    tape_mm = float(key)
                except ValueError:
                    print(f"  数値として読めません: {key!r}．もう一度入力してください")
                    continue
            for _ in range(5):  # 入力待ちの間の古いフレームを捨てる
                pipeline.wait_for_frames()
            frames = pipeline.wait_for_frames()
            ir_left = frames.get_infrared_frame(1)
            ir_right = frames.get_infrared_frame(2)
            aligned = align.process(frames)
            color = aligned.get_color_frame()
            depth_aligned = aligned.get_depth_frame()
            if not all((ir_left, ir_right, color, depth_aligned)):
                print("  フレームが揃わなかったので撮り直してください")
                continue
            depth_raw = np.asanyarray(depth_aligned.get_data()).copy()
            depth_filtered = np.asanyarray(
                depth_filter_like_viewer(rs, depth_aligned).get_data()).copy()

            shot_dir = out_dir / f"shot_{shot_index:03d}"
            shot_dir.mkdir(parents=True, exist_ok=False)
            cv2.imwrite(str(shot_dir / "color.png"), np.asanyarray(color.get_data()))
            cv2.imwrite(str(shot_dir / "infrared_left.png"), np.asanyarray(ir_left.get_data()))
            cv2.imwrite(str(shot_dir / "infrared_right.png"), np.asanyarray(ir_right.get_data()))
            np.save(shot_dir / "depth_rs_raw_u16.npy", depth_raw)
            np.save(shot_dir / "depth_rs_filtered_u16.npy", depth_filtered)
            calibration = dict(calibration_base)
            calibration["frame_number"] = int(frames.get_frame_number())
            calibration["tape_measure_mm"] = tape_mm
            calibration["captured_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            (shot_dir / "calibration.json").write_text(
                json.dumps(calibration, ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"  保存: {shot_dir}")
            try:
                process_shot(shot_dir, args)
            except Exception as exc:  # 撮影は続けられるようにする
                print(f"  FFS 処理に失敗: {exc}")
            shot_index += 1
    finally:
        pipeline.stop()


# ---------------------------------------------------------------------------
# FFS 推論・比較
# ---------------------------------------------------------------------------

def run_ffs(left_rect: Path, right_rect: Path, out_disp: Path, out_disp_right: Path,
            scale: float, valid_iters: int) -> float:
    python = Path(os.environ.get("FFS_PYTHON", DEFAULT_FFS_PYTHON))
    repository = Path(os.environ.get("FFS_REPOSITORY", DEFAULT_FFS_REPOSITORY))
    weights = Path(os.environ.get("FFS_MODEL_WEIGHTS", DEFAULT_FFS_WEIGHTS))
    command = [
        str(python), str(RUNNER),
        "--repository", str(repository),
        "--weights", str(weights),
        "--left", str(left_rect), "--right", str(right_rect),
        "--output-disparity", str(out_disp),
        "--output-right-disparity", str(out_disp_right),
        "--scale", str(scale), "--valid-iters", str(valid_iters),
        "--max-disp", "192",
    ]
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)  # ROS 等の PYTHONPATH が FFS venv に混ざらないように
    started = time.perf_counter()
    completed = subprocess.run(command, capture_output=True, text=True, env=env, timeout=300)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(f"FFS 推論失敗 (rc={completed.returncode}):\n{completed.stderr[-3000:]}")
    return elapsed


def depth_stats(depth_m: np.ndarray, roi_mask: np.ndarray) -> dict[str, Any]:
    d = depth_m[roi_mask]
    total = int(d.size)
    finite = np.isfinite(d)
    zero_or_nan = (~finite) | (d <= 0.0)
    valid = finite & (d >= VALID_MIN_M) & (d <= VALID_MAX_M)
    too_far = finite & (d > VALID_MAX_M)
    saturated = finite & (d >= SATURATED_MIN_M)
    too_near = finite & (d > 0.0) & (d < VALID_MIN_M)
    return {
        "pixels": total,
        "median_valid_mm": float(np.median(d[valid]) * 1000) if valid.any() else None,
        "valid_ratio": float(valid.mean()) if total else 0.0,
        "missing_ratio(0/NaN)": float(zero_or_nan.mean()) if total else 0.0,
        "too_far_ratio(>1.5m)": float(too_far.mean()) if total else 0.0,
        "saturated_65m_pixels": int(saturated.sum()),
        "too_near_ratio(<0.1m)": float(too_near.mean()) if total else 0.0,
        "max_m": float(np.nanmax(np.where(finite, d, np.nan))) if finite.any() else None,
    }


def compare_stats(a: np.ndarray, b: np.ndarray, roi_mask: np.ndarray) -> dict[str, Any]:
    common = (roi_mask & np.isfinite(a) & np.isfinite(b)
              & (a >= VALID_MIN_M) & (a <= VALID_MAX_M)
              & (b >= VALID_MIN_M) & (b <= VALID_MAX_M))
    if not common.any():
        return {"common_pixels": 0}
    diff = (a - b)[common]
    return {
        "common_pixels": int(common.sum()),
        "median_diff_mm(a-b)": float(np.median(diff) * 1000),
        "median_abs_diff_mm": float(np.median(np.abs(diff)) * 1000),
        "p90_abs_diff_mm": float(np.percentile(np.abs(diff), 90) * 1000),
        f"disagree_ratio(>{DISAGREE_THRESHOLD_M*1000:.0f}mm)":
            float((np.abs(diff) > DISAGREE_THRESHOLD_M).mean()),
    }


def colorize(depth_m: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """深度をカラー化．欠損=黒，1.5m 超（65m 等）=マゼンタ．"""
    d = np.nan_to_num(depth_m.astype(np.float32), nan=0.0)
    norm = np.clip((d - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[d <= 0.0] = (0, 0, 0)
    img[d > VALID_MAX_M] = (255, 0, 255)
    return img


def label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 44), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                cv2.LINE_AA)
    return out


ROTATION_CONVENTION = "R_row_major_transposed_from_librealsense"


def normalize_calibration(calibration: dict[str, Any]) -> dict[str, Any]:
    """回転行列の向きを揃える．

    2026-12-02 以前に保存した calibration は librealsense の列優先配列をそのまま
    3x3 にしており R^T になっている．rotation_convention キーが無ければ転置する．
    """
    calibration = dict(calibration)
    if calibration.get("rotation_convention") != ROTATION_CONVENTION:
        for key in ("infrared_left_to_right", "infrared_left_to_color", "depth_to_color"):
            if key in calibration:
                extr = dict(calibration[key])
                extr["rotation"] = np.asarray(extr["rotation"], float).T.tolist()
                calibration[key] = extr
        calibration["rotation_convention"] = ROTATION_CONVENTION
    return calibration


def compute_ffs_depth_rgb(ir_left: np.ndarray, ir_right: np.ndarray,
                          calibration: dict[str, Any], work_dir: Path, *,
                          ffs_scale: float = 0.5, valid_iters: int = 8,
                          lr_check: bool = False) -> tuple[np.ndarray, float, dict[str, Any]]:
    """左右赤外線画像から FFS 深度 [m] を求め，RGB 画素座標に揃えて返す（欠損は NaN）．"""
    calibration = normalize_calibration(calibration)
    work_dir = Path(work_dir)
    left_rect, right_rect, rect_meta, left_valid, right_valid = rectify_stereo_pair(
        ir_left, ir_right, calibration)
    cv2.imwrite(str(work_dir / "infrared_left_rectified.png"), left_rect)
    cv2.imwrite(str(work_dir / "infrared_right_rectified.png"), right_rect)

    disp_path = work_dir / "ffs_disparity.npy"
    disp_right_path = work_dir / "ffs_disparity_right.npy"
    elapsed = run_ffs(work_dir / "infrared_left_rectified.png",
                      work_dir / "infrared_right_rectified.png",
                      disp_path, disp_right_path, ffs_scale, valid_iters)
    disparity = np.load(disp_path)
    disparity_right = np.load(disp_right_path) if lr_check else None
    ffs_left, ffs_valid_left, disp_meta = disparity_to_metric_depth(
        disparity,
        fx_px=float(rect_meta["rectified_fx_px"]),
        baseline_m=float(rect_meta["rectified_baseline_m"]),
        left_rectified_valid=left_valid,
        right_rectified_valid=right_valid,
        disparity_right_px=disparity_right,
    )
    ffs_rgb, _, align_meta = align_rectified_left_depth_to_rgb(
        ffs_left, ffs_valid_left,
        rectification=rect_meta,
        left_to_color=calibration["infrared_left_to_color"],
        color_intrinsics=calibration["color_intrinsics"],
    )
    # RGB の方が角度あたりの画素が多いので，赤外線→RGB への投影で 1〜2 画素の隙間が
    # 網目状に残る．周囲 3x3 に値があればその最小値（手前側）で埋める（2 回まで）．
    for _ in range(2):
        holes = ~np.isfinite(ffs_rgb)
        filled = cv2.erode(np.where(holes, np.inf, ffs_rgb).astype(np.float32),
                           np.ones((3, 3), np.uint8))
        fill = holes & np.isfinite(filled)
        ffs_rgb[fill] = filled[fill]
    return ffs_rgb, elapsed, rect_meta


def process_shot(shot_dir: Path, args: argparse.Namespace) -> dict[str, Any]:
    shot_dir = Path(shot_dir)
    calibration = json.loads((shot_dir / "calibration.json").read_text(encoding="utf-8"))
    ir_left = cv2.imread(str(shot_dir / "infrared_left.png"), cv2.IMREAD_GRAYSCALE)
    ir_right = cv2.imread(str(shot_dir / "infrared_right.png"), cv2.IMREAD_GRAYSCALE)
    color = cv2.imread(str(shot_dir / "color.png"), cv2.IMREAD_COLOR)
    scale_m = float(calibration["depth_scale"])
    rs_raw = np.load(shot_dir / "depth_rs_raw_u16.npy").astype(np.float32) * scale_m
    rs_filtered = np.load(shot_dir / "depth_rs_filtered_u16.npy").astype(np.float32) * scale_m
    ffs_rgb, elapsed, rect_meta = compute_ffs_depth_rgb(
        ir_left, ir_right, calibration, shot_dir,
        ffs_scale=args.ffs_scale, valid_iters=args.valid_iters, lr_check=args.lr_check)
    np.save(shot_dir / "depth_ffs_aligned_rgb_m.npy", ffs_rgb)

    h, w = rs_raw.shape
    roi_rect = parse_roi(args.roi, w, h)
    roi_mask = np.zeros((h, w), dtype=bool)
    if roi_rect:
        x, y, rw, rh = roi_rect
        roi_mask[y:y + rh, x:x + rw] = True
    else:
        roi_mask[:] = True
    tape_mm = calibration.get("tape_measure_mm")
    # FFS は左カメラ視野外（RGB 画像の端）を原理的に出せないので，
    # 「RS raw が見えている範囲」に限った比較も別途出す
    stats = {
        "shot": str(shot_dir),
        "roi": args.roi or "full",
        "ffs": {"scale": args.ffs_scale, "valid_iters": args.valid_iters,
                "lr_check": bool(args.lr_check), "inference_sec": elapsed,
                "rectified_fx_px": rect_meta["rectified_fx_px"],
                "rectified_baseline_m": rect_meta["rectified_baseline_m"]},
        "rs_raw": depth_stats(rs_raw, roi_mask),
        "rs_filtered": depth_stats(rs_filtered, roi_mask),
        "ffs": depth_stats(ffs_rgb, roi_mask) | {"inference_sec": elapsed},
        "rs_raw_vs_ffs": compare_stats(rs_raw, ffs_rgb, roi_mask),
        "rs_filtered_vs_ffs": compare_stats(rs_filtered, ffs_rgb, roi_mask),
        "tape_measure_mm": tape_mm,
    }
    if tape_mm is not None:
        # ROI 内中央値 − メジャー値．メジャーはカメラ前面から測るので，深度原点
        # （前面ガラスより奥）とのずれが一定量のせる．距離を変えて比べること．
        stats["error_vs_tape_mm"] = {
            key: (stats[key]["median_valid_mm"] - float(tape_mm)
                  if stats[key]["median_valid_mm"] is not None else None)
            for key in ("rs_raw", "rs_filtered", "ffs")
        }
    (shot_dir / "comparison.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    # 可視化（深度レンジは ROI 内の RS raw と FFS を合わせた 2〜98% 点で自動決定）
    ref = np.concatenate([
        src[roi_mask & np.isfinite(src) & (src >= VALID_MIN_M) & (src <= VALID_MAX_M)]
        for src in (rs_raw, ffs_rgb)
    ])
    if ref.size:
        vmin, vmax = np.percentile(ref, 2), np.percentile(ref, 98)
    else:
        vmin, vmax = 0.2, 1.0
    diff = np.where(np.isfinite(ffs_rgb) & (rs_filtered > 0) & (rs_filtered <= VALID_MAX_M),
                    np.abs(rs_filtered - np.nan_to_num(ffs_rgb)), 0.0)
    diff_img = cv2.applyColorMap(
        (np.clip(diff / 0.02, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    ir_bgr = cv2.cvtColor(ir_left, cv2.COLOR_GRAY2BGR)
    if ir_bgr.shape[:2] != (h, w):
        ir_bgr = cv2.resize(ir_bgr, (w, h))
    tiles = [
        label(color, "RGB"),
        label(ir_bgr, "IR left"),
        label(colorize(rs_raw, vmin, vmax), "RealSense raw"),
        label(colorize(rs_filtered, vmin, vmax), "RealSense filtered (production)"),
        label(colorize(ffs_rgb, vmin, vmax), "FFS"),
        label(diff_img, "|filtered - FFS|  (0-20 mm)"),
    ]
    if roi_rect:
        x, y, rw, rh = roi_rect
        tiles = [cv2.rectangle(t, (x, y), (x + rw, y + rh), (255, 255, 255), 2) for t in tiles]
    grid = np.vstack([np.hstack(tiles[0:3]), np.hstack(tiles[3:6])])
    note = (f"depth color range {vmin:.3f}-{vmax:.3f} m / black=missing / "
            f"magenta=>{VALID_MAX_M} m (e.g. 65 m)")
    footer = np.zeros((50, grid.shape[1], 3), np.uint8)
    cv2.putText(footer, note, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                cv2.LINE_AA)
    cv2.imwrite(str(shot_dir / "comparison.png"), np.vstack([grid, footer]))

    print_summary(stats)
    return stats


def parse_roi(roi: str | None, width: int, height: int) -> tuple[int, int, int, int] | None:
    """--roi の解釈．"x,y,w,h" か "center"（中央 160x160）か "center:N"（中央 NxN）．"""
    if not roi:
        return None
    if roi.startswith("center"):
        size = int(roi.split(":")[1]) if ":" in roi else 160
        return ((width - size) // 2, (height - size) // 2, size, size)
    x, y, rw, rh = (int(v) for v in roi.split(","))
    return (x, y, rw, rh)


def print_summary(stats: dict[str, Any]) -> None:
    print(f"  --- {stats['shot']} (ROI={stats['roi']}) ---")
    tape = stats.get("tape_measure_mm")
    print(f"  {'':12s} {'正常':>7s} {'欠損':>7s} {'>1.5m':>7s} {'65m画素':>8s} {'ROI中央値':>10s}"
          + (f" {'−メジャー':>9s}" if tape is not None else ""))
    for key in ("rs_raw", "rs_filtered", "ffs"):
        s = stats[key]
        med = s.get("median_valid_mm")
        line = (f"  {key:12s} {s['valid_ratio']*100:6.1f}% {s['missing_ratio(0/NaN)']*100:6.1f}% "
                f"{s['too_far_ratio(>1.5m)']*100:6.2f}% {s['saturated_65m_pixels']:8d} "
                + (f"{med:8.1f}mm" if med is not None else f"{'測定不可':>8s}"))
        if tape is not None:
            err = stats["error_vs_tape_mm"][key]
            line += f" {err:+8.1f}mm" if err is not None else f" {'-':>9s}"
        print(line)
    if tape is not None:
        print(f"  メジャー値: {float(tape):.1f} mm（カメラ前面から）")
    for key in ("rs_raw_vs_ffs", "rs_filtered_vs_ffs"):
        c = stats[key]
        if c.get("common_pixels"):
            print(f"  {key}: 差の中央値 {c['median_diff_mm(a-b)']:+.1f} mm, "
                  f"|差| 中央値 {c['median_abs_diff_mm']:.1f} mm, 90% 点 {c['p90_abs_diff_mm']:.1f} mm")
    print(f"  FFS 推論時間 {stats['ffs']['inference_sec']:.1f} s（モデル読み込み込み）")


def write_session_csv(shot_dirs: list[Path], csv_path: Path) -> None:
    rows = []
    for shot in shot_dirs:
        path = shot / "comparison.json"
        if not path.is_file():
            continue
        s = json.loads(path.read_text(encoding="utf-8"))
        row = {"shot": shot.name, "roi": s["roi"], "tape_mm": s.get("tape_measure_mm")}
        for key in ("rs_raw", "rs_filtered", "ffs"):
            med = s[key].get("median_valid_mm")
            row[f"{key}_roi_median_mm"] = round(med, 2) if med is not None else None
            err = (s.get("error_vs_tape_mm") or {}).get(key)
            row[f"{key}_minus_tape_mm"] = round(err, 2) if err is not None else None
            row[f"{key}_valid_%"] = round(s[key]["valid_ratio"] * 100, 2)
            row[f"{key}_missing_%"] = round(s[key]["missing_ratio(0/NaN)"] * 100, 2)
            row[f"{key}_over1.5m_%"] = round(s[key]["too_far_ratio(>1.5m)"] * 100, 3)
            row[f"{key}_65m_px"] = s[key]["saturated_65m_pixels"]
        for key in ("rs_raw_vs_ffs", "rs_filtered_vs_ffs"):
            c = s[key]
            row[f"{key}_median_mm"] = round(c.get("median_diff_mm(a-b)", float("nan")), 2)
            row[f"{key}_abs_median_mm"] = round(c.get("median_abs_diff_mm", float("nan")), 2)
        rows.append(row)
    if not rows:
        return
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"集計 CSV: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    for name in ("capture", "process"):
        p = sub.add_parser(name)
        p.add_argument("--ffs-scale", type=float, default=0.5,
                       help="FFS 入力の縮小率（公式推奨: 幅 1000px 未満）")
        p.add_argument("--valid-iters", type=int, default=8)
        p.add_argument("--lr-check", action="store_true",
                       help="左右一貫性チェックで怪しい FFS 画素を除外する")
        p.add_argument("--roi", type=str, default=None, help="統計範囲 x,y,w,h（RGB 画素）")
    cap = sub.choices["capture"]
    cap.add_argument("--out", type=Path, required=True)
    cap.add_argument("--width", type=int, default=1280)
    cap.add_argument("--height", type=int, default=720)
    cap.add_argument("--fps", type=int, default=15)
    cap.add_argument("--emitter", choices=("on", "off"), default="on")
    proc = sub.choices["process"]
    proc.add_argument("shot_dirs", type=Path, nargs="+")
    args = parser.parse_args()

    if args.mode == "capture":
        capture_session(args.out, args.width, args.height, args.fps,
                        args.emitter == "on", args)
        shots = sorted(args.out.glob("shot_*"))
        write_session_csv(shots, args.out / "comparison_summary.csv")
    else:
        for shot in args.shot_dirs:
            process_shot(shot, args)
        parent = args.shot_dirs[0].parent
        write_session_csv(sorted(parent.glob("shot_*")), parent / "comparison_summary.csv")


if __name__ == "__main__":
    main()
