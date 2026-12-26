"""本番の撮影フォルダで「深度だけ FFS に替えた」認識結果を計算し，本番（RealSense）と比べる．

本番の撮影（get_book_points_no_mask_merge_no_side_filter.capture_rgbd_once_...）は
2026-12-02 から左右赤外線画像と stereo_calibration.json も保存する．このスクリプトは
そのフォルダについて，本番と **同じマスク**（selected_mask_refined.png）を使い，深度だけを
次の 3 通りに替えて，本番と同じ「深度→点群→RANSAC→PCA→目標点・幅・roll」を再計算する．

  rs_filtered   : 本番と同じ深度（after_init_depth.npy）．本番結果を再現できるかの確認用
  rs_unfiltered : RealSense 深度の本番フィルタ前（after_init_depth_unfiltered.npy）
  ffs           : 左右赤外線画像から FFS で求めた深度

ロボットの動作には一切関与しない（撮影後に別途実行する）．SAM3 / OCR も再実行しない．

使い方（リポジトリ直下から）:
  python ffs_replay_recognition.py                 # captures/retrieval と captures_strage の未処理分を全部
  python ffs_replay_recognition.py captures/retrieval/20261203_*   # 指定フォルダのみ
  python ffs_replay_recognition.py --redo ...      # 処理済みもやり直す

出力:
  <shot>/ffs_compare/ffs_compare_result.json  ショットごとの詳細
  <shot>/ffs_compare/ffs_compare.png          RGB+目標点 / 3 通りの深度（マスク内）
  ../FFS比較/本番撮影_FFS比較.csv             全ショットの一覧（1 行 1 ショット，毎回作り直す）
"""

from __future__ import annotations

import argparse
import csv
import json
import traceback
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs

from compare_rs_vs_ffs_depth import compute_ffs_depth_rgb
from detection.pro_handbook.sam_py_demo import (
    get_book_points_sam3_refined_median_depth as median_depth,
)
from detection.pro_handbook.sam_py_demo.get_book_points_sam3_refined_sam2_width import (
    _read_ply_xyz,
)
from detection.pro_handbook.sam_py_demo.modules.sam2_compatible_geometry import (
    DEFAULT_MASK_PCA_WIDTH_MODE,
    estimate_sam2_compatible_geometry,
)

REPO = Path(__file__).resolve().parent
DEFAULT_ROOTS = (REPO / "captures" / "retrieval", REPO / "captures_strage")
SUMMARY_CSV = REPO.parent / "FFS比較" / "本番撮影_FFS比較.csv"
VARIANTS = ("rs_filtered", "rs_unfiltered", "ffs")
VALID_MIN_M, VALID_MAX_M = 0.10, 1.50
DEPTH_MERGE_TOLERANCE_RAW = 30  # 本番 run_capture_and_pca_offline_sam3_refined_sam2_width の既定値


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=_json_default) + "\n",
                    encoding="utf-8")


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))


def _rs_intrinsics(params: dict[str, Any]):
    intr = rs.intrinsics()
    intr.width = int(params["width"])
    intr.height = int(params["height"])
    intr.fx = float(params["fx"])
    intr.fy = float(params["fy"])
    intr.ppx = float(params["ppx"])
    intr.ppy = float(params["ppy"])
    return intr


def _mask_depth_stats(depth_u16: np.ndarray, mask: np.ndarray, scale: float) -> dict[str, Any]:
    values = depth_u16[mask].astype(np.float64) * scale
    n = max(values.size, 1)
    valid = (values >= VALID_MIN_M) & (values <= VALID_MAX_M)
    return {
        "mask_pixels": int(values.size),
        "valid_ratio": float(valid.sum() / n),
        "missing_ratio": float((values <= 0).sum() / n),
        "over_1p5m_ratio": float((values > VALID_MAX_M).sum() / n),
        "saturated_65m_pixels": int((depth_u16[mask] == 65535).sum()),
        "median_valid_depth_mm": float(np.median(values[valid]) * 1000) if valid.any() else None,
    }


def replay_recognition(vdir: Path, color: np.ndarray, depth_u16: np.ndarray,
                       raw_mask: np.ndarray, used_mask: np.ndarray, intr, depth_scale: float,
                       camera_params: dict[str, Any], ocr_axis) -> dict[str, Any]:
    """本番 refine_only 経路の「マスク決定後」を同じ関数で再実行する．"""
    vdir.mkdir(parents=True, exist_ok=True)
    # 本番（selected_mask_override 無し）と同じく，アンカーは SAM3 生マスクの最大連結成分
    labels_count, labels = cv2.connectedComponents(raw_mask.astype(np.uint8), connectivity=8)
    areas = [int(np.count_nonzero(labels == i)) for i in range(1, labels_count)]
    anchor_mask = labels == (int(np.argmax(areas) + 1) if areas else 0)
    compute = median_depth._depth_and_pca(
        mode="refine_only",
        shot_dir=vdir,
        color_np=color,
        depth_raw=depth_u16,
        raw_mask=raw_mask,
        used_mask=used_mask,
        anchor_mask=anchor_mask,
        ocr_polygon=None,  # refine_only では使われない
        intr=intr,
        depth_scale=float(depth_scale),
        depth_merge_tolerance_raw=DEPTH_MERGE_TOLERANCE_RAW,
    )
    points = _read_ply_xyz(vdir / "pointcloud_sent_to_pca.ply")
    depth_masked = np.load(vdir / "refine_only_median_depth_filter_depth_masked.npy")
    current = {
        "roll_rad": float(compute["roll_rad"]),
        "width_mm": float(compute["pred_book_width_mm"]),
        "target_point_m": list(compute["point_3d"]),
        "target_pixel": list(compute["target_uv"]),
    }
    geometry = estimate_sam2_compatible_geometry(
        used_mask, color, depth_masked, points, camera_params,
        selected_axis=None,
        use_mask_pca_axis=True,
        diagnostic_ocr_axis=ocr_axis,
        mask_width_mode=DEFAULT_MASK_PCA_WIDTH_MODE,
        current_geometry=current,
        geometry_mode="sam2_width_only",
        debug_dir=vdir / "sam2_width_debug",
    )
    return {
        "point_3d_mm": [float(v) * 1000 for v in compute["point_3d"]],
        "roll_deg": float(np.degrees(compute["roll_rad"])),
        "width_mm": float(geometry["width"]["width_mm"]),
        "target_uv": list(compute["target_uv"]),
        "pca_points": int(points.shape[0]),
    }


def _colorize(depth_u16: np.ndarray, mask: np.ndarray, scale: float, vmin: float, vmax: float):
    d = depth_u16.astype(np.float32) * scale
    norm = np.clip((d - vmin) / max(vmax - vmin, 1e-6), 0, 1)
    img = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img[d <= 0] = (0, 0, 0)
    img[d > VALID_MAX_M] = (255, 0, 255)
    dim = (img * 0.25).astype(np.uint8)
    dim[mask] = img[mask]
    return dim


def _label(img: np.ndarray, text: str) -> np.ndarray:
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 50), (0, 0, 0), -1)
    cv2.putText(out, text, (10, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def _save_panel(path: Path, color, used_mask, depths, results, scale):
    marks = {"rs_filtered": (0, 0, 255), "rs_unfiltered": (0, 165, 255), "ffs": (255, 255, 0)}
    rgb = color.copy()
    green = color.copy()
    green[used_mask] = (0, 255, 0)
    rgb = cv2.addWeighted(rgb, 0.7, green, 0.3, 0)
    for name, res in results.items():
        if "target_uv" in res:
            cv2.circle(rgb, tuple(int(v) for v in res["target_uv"]), 12, marks[name], 3)
    ref = np.concatenate([d[used_mask].astype(np.float32) * scale for d in depths.values()])
    ref = ref[(ref >= VALID_MIN_M) & (ref <= VALID_MAX_M)]
    vmin, vmax = (np.percentile(ref, 2) - 0.02, np.percentile(ref, 98) + 0.02) if ref.size else (0.2, 0.6)
    tiles = [_label(rgb, "RGB+mask  target: red=RS(prod) orange=RS unfilt cyan=FFS")]
    titles = {"rs_filtered": "RealSense (production)", "rs_unfiltered": "RealSense unfiltered",
              "ffs": "FFS"}
    for name, depth in depths.items():
        tiles.append(_label(_colorize(depth, used_mask, scale, vmin, vmax), titles[name]))
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[0:2]), np.hstack(tiles[2:4])])
    footer = np.zeros((50, grid.shape[1], 3), np.uint8)
    cv2.putText(footer, f"depth color {vmin:.3f}-{vmax:.3f} m (inside mask) / black=missing / "
                f"magenta=>1.5 m", (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
                cv2.LINE_AA)
    cv2.imwrite(str(path), cv2.resize(np.vstack([grid, footer]), None, fx=0.6, fy=0.6))


def process_shot(shot: Path, ffs_scale: float, valid_iters: int) -> dict[str, Any]:
    out = shot / "ffs_compare"
    out.mkdir(exist_ok=True)  # やり直し時は同名ファイルを上書きする（撮影データは触らない）
    color = cv2.imread(str(shot / "after_init_rgb.png"), cv2.IMREAD_COLOR)
    raw_mask = cv2.imread(str(shot / "original_prediction_mask.png"), cv2.IMREAD_GRAYSCALE) > 0
    used_mask = cv2.imread(str(shot / "selected_mask_refined.png"), cv2.IMREAD_GRAYSCALE) > 0
    camera_params = _load_json(shot / "camera_params.json")
    depth_scale = float(camera_params["depth_scale"])
    intr = _rs_intrinsics(camera_params)
    refinement = _load_json(shot / "mask_refinement_result.json")
    production = _load_json(shot / "offline_recognition_result.json")
    calibration = _load_json(shot / "stereo_calibration.json")

    ir_left = cv2.imread(str(shot / "infrared_left.png"), cv2.IMREAD_GRAYSCALE)
    ir_right = cv2.imread(str(shot / "infrared_right.png"), cv2.IMREAD_GRAYSCALE)
    ffs_m, ffs_sec, _ = compute_ffs_depth_rgb(
        ir_left, ir_right, calibration, out, ffs_scale=ffs_scale, valid_iters=valid_iters)
    ffs_u16 = np.where(np.isfinite(ffs_m), np.rint(ffs_m / depth_scale), 0)
    ffs_u16 = np.clip(ffs_u16, 0, 65535).astype(np.uint16)
    np.save(out / "depth_ffs_u16.npy", ffs_u16)

    depths = {"rs_filtered": np.load(shot / "after_init_depth.npy")}
    if (shot / "after_init_depth_unfiltered.npy").is_file():
        depths["rs_unfiltered"] = np.load(shot / "after_init_depth_unfiltered.npy")
    depths["ffs"] = ffs_u16

    results: dict[str, Any] = {}
    for name, depth in depths.items():
        stats = _mask_depth_stats(depth, used_mask, depth_scale)
        try:
            rec = replay_recognition(out / name, color, depth, raw_mask, used_mask, intr,
                                     depth_scale, camera_params, refinement.get("axis_uv"))
            results[name] = {"ok": True, **rec, "mask_depth": stats}
        except Exception as exc:
            results[name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}",
                             "mask_depth": stats}
            (out / f"{name}_error.txt").write_text(traceback.format_exc(), encoding="utf-8")

    prod = {
        "point_3d_mm": [float(v) * 1000 for v in production["point_3d"]],
        "roll_deg": float(np.degrees(production["roll_rad"])),
        "width_mm": float(production["pred_book_width_mm"]),
    }
    replay_ok = results.get("rs_filtered", {}).get("ok")
    reproduced = bool(replay_ok) and bool(np.allclose(
        results["rs_filtered"]["point_3d_mm"], prod["point_3d_mm"], atol=0.01))
    summary = {
        "shot": str(shot),
        "query": production.get("query"),
        "production": prod,
        "replay_reproduces_production": reproduced,
        "variants": results,
        "ffs_inference_sec": ffs_sec,
        "ffs_params": {"scale": ffs_scale, "valid_iters": valid_iters},
        # 画像全体（マスク外の棚板・仕切り板も含む）での異常値の数
        "frame_depth": {
            name: {
                "saturated_65m_pixels": int((depth == 65535).sum()),
                "over_1p5m_ratio": float((depth.astype(np.float64) * depth_scale > VALID_MAX_M).mean()),
            }
            for name, depth in depths.items()
        },
    }
    if results.get("ffs", {}).get("ok"):
        diff = np.subtract(results["ffs"]["point_3d_mm"], prod["point_3d_mm"])
        summary["ffs_minus_production"] = {
            "dx_mm": float(diff[0]), "dy_mm": float(diff[1]), "dz_mm": float(diff[2]),
            "dist_mm": float(np.linalg.norm(diff)),
            "width_mm": results["ffs"]["width_mm"] - prod["width_mm"],
            "roll_deg": results["ffs"]["roll_deg"] - prod["roll_deg"],
        }
    _write_json(out / "ffs_compare_result.json", summary)
    _save_panel(out / "ffs_compare.png", color, used_mask, depths, results, depth_scale)
    return summary


def _csv_row(summary: dict[str, Any]) -> dict[str, Any]:
    row = {"shot": Path(summary["shot"]).name, "folder": Path(summary["shot"]).parent.name,
           "query": summary.get("query"),
           "replay_ok": summary["replay_reproduces_production"]}
    for name, fd in (summary.get("frame_depth") or {}).items():
        row[f"{name}_frame_65m_px"] = fd["saturated_65m_pixels"]
        row[f"{name}_frame_over1.5m_%"] = round(fd["over_1p5m_ratio"] * 100, 2)
    p = summary["production"]
    row.update({"prod_x_mm": p["point_3d_mm"][0], "prod_y_mm": p["point_3d_mm"][1],
                "prod_z_mm": p["point_3d_mm"][2], "prod_width_mm": p["width_mm"],
                "prod_roll_deg": p["roll_deg"]})
    for name in VARIANTS:
        v = summary["variants"].get(name)
        if v is None:
            continue
        md = v["mask_depth"]
        row[f"{name}_mask_valid_%"] = round(md["valid_ratio"] * 100, 2)
        row[f"{name}_mask_missing_%"] = round(md["missing_ratio"] * 100, 2)
        row[f"{name}_mask_over1.5m_%"] = round(md["over_1p5m_ratio"] * 100, 2)
        row[f"{name}_mask_65m_px"] = md["saturated_65m_pixels"]
        if name != "rs_filtered":
            if v["ok"]:
                row.update({f"{name}_x_mm": v["point_3d_mm"][0], f"{name}_y_mm": v["point_3d_mm"][1],
                            f"{name}_z_mm": v["point_3d_mm"][2], f"{name}_width_mm": v["width_mm"],
                            f"{name}_roll_deg": v["roll_deg"]})
            else:
                row[f"{name}_error"] = v["error"]
    d = summary.get("ffs_minus_production")
    if d:
        row.update({"ffs-prod_dist_mm": d["dist_mm"], "ffs-prod_dz_mm": d["dz_mm"],
                    "ffs-prod_width_mm": d["width_mm"], "ffs-prod_roll_deg": d["roll_deg"]})
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()}


def _find_shots(paths: list[str]) -> list[Path]:
    if paths:
        candidates = [Path(p).resolve() for p in paths]
    else:
        candidates = [d for root in DEFAULT_ROOTS if root.is_dir() for d in sorted(root.iterdir())]
    return [d for d in candidates
            if (d / "infrared_left.png").is_file() and (d / "stereo_calibration.json").is_file()
            and (d / "offline_recognition_result.json").is_file()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("shots", nargs="*", help="撮影フォルダ（省略時は captures 以下を全探索）")
    parser.add_argument("--redo", action="store_true", help="処理済みのフォルダもやり直す")
    parser.add_argument("--ffs-scale", type=float, default=0.5)
    parser.add_argument("--valid-iters", type=int, default=8)
    args = parser.parse_args()

    shots = _find_shots(args.shots)
    todo = [s for s in shots if args.redo or not (s / "ffs_compare" / "ffs_compare_result.json").is_file()]
    print(f"赤外線画像のある撮影: {len(shots)} 件 / 今回処理: {len(todo)} 件")
    for i, shot in enumerate(todo, 1):
        print(f"[{i}/{len(todo)}] {shot}")
        try:
            s = process_shot(shot, args.ffs_scale, args.valid_iters)
            d = s.get("ffs_minus_production")
            v = s["variants"]
            print(f"   マスク内 正常深度: RS本番 {v['rs_filtered']['mask_depth']['valid_ratio']*100:.1f}% "
                  f"/ FFS {v['ffs']['mask_depth']['valid_ratio']*100:.1f}%  "
                  f"再現確認 {'OK' if s['replay_reproduces_production'] else 'NG'}")
            if d:
                print(f"   FFS-本番: 目標点のずれ {d['dist_mm']:.1f} mm (Z {d['dz_mm']:+.1f}), "
                      f"幅 {d['width_mm']:+.1f} mm, roll {d['roll_deg']:+.2f} deg")
            else:
                print(f"   FFS 認識失敗: {v['ffs'].get('error')}")
        except Exception as exc:
            print(f"   失敗: {type(exc).__name__}: {exc}")

    rows = []
    for shot in _find_shots([]):  # 一覧は引数に関係なく captures 以下の全件で作り直す
        path = shot / "ffs_compare" / "ffs_compare_result.json"
        if path.is_file():
            rows.append(_csv_row(_load_json(path)))
    if rows:
        SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
        fields = list(dict.fromkeys(k for r in rows for k in r))
        with SUMMARY_CSV.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        print(f"一覧: {SUMMARY_CSV}（{len(rows)} 件）")


if __name__ == "__main__":
    main()
