"""撮影だけの認識試験: 同じ RGB 画像を RealSense 深度と FFS 深度の両方で本番どおりに認識し比べる．

capture_recognition_shots.py で撮った試験フォルダを入力に，各撮影について
  深度 2 通り（rs = 本番の RealSense 深度（フィルタ後） / ffs = 左右赤外線から FFS）
  × マスタ全品目
で本番と同じ認識関数（run_capture_and_pca_offline_sam3_refined_sam2_width:
SAM3 → OCR → 品目照合 → マスク手直し → 点群 → 目標点・幅・roll）を実行する．
深度は SAM3 マスク統合・マスク手直し・点群に使われるので，選ばれる箱が変わり得る．

成功の判断は「その品目の箱を正しく選べたか」．正解データが無いので（2026-12-03 時点），
画像集約フォルダと目視レビュー用 Excel（T/F 列）を作る．

使い方（リポジトリ直下から）:
  python ffs_full_recognition_test.py captures/recognition_shots/<フォルダ>
  python ffs_full_recognition_test.py captures/recognition_shots/<フォルダ> --items target   # 指定品目だけ（速い）
  python ffs_full_recognition_test.py captures/recognition_shots/<フォルダ> --report-only    # Excel だけ作り直す

所要時間の目安: 認識 1 回約 5〜6 秒 × 品目数 × 2（深度）．33 品目なら 1 撮影あたり約 6 分．
途中で止めても，再実行すれば済んだ分は飛ばして続きから処理する．

出力（試験フォルダの中）:
  shot_XXX/ffs_depth/            FFS 深度など
  shot_XXX/recognition/<rs|ffs>/<番号>_<book_name>/   各認識の結果（json・画像）
  report_<実行日時>/             結果 CSV・目視レビュー Excel・画像集約フォルダ
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import tempfile
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pyrealsense2 as rs

from capture_recognition_shots import load_master
from compare_rs_vs_ffs_depth import compute_ffs_depth_rgb

DEPTHS = ("rs", "ffs")
DEPTH_LABEL = {"rs": "RealSense", "ffs": "FFS"}
WIDTH_OK_MM = 2.0
# 認識 1 回ごとに残すファイル（他は一時フォルダごと捨てる）
# sam3_service_masks.npz は SAM3 の全マスク（masks[k-1] が multikey_match_debug.json の mask_k）．
# 2026-12-17 追加: 正解アノテーションとの IoU で，選ばなかった品目の割り当てまで自動判定するため
# （evaluate_annotation_match.py が読む）．
KEEP_FILES = ("offline_recognition_result.json", "selected_mask_refined.png",
              "original_prediction_mask.png", "multikey_match_debug.json",
              "mask_refinement_result.json", "sam3_service_masks.npz")


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8")


# --master で指定したマスタ（2026-12-11 追加，漫画など本番以外のマスタで試験するため）．
# None のときは従来どおり本番マスタ（Retrieval_integration.yaml）．
MASTER_OVERRIDE: Path | None = None


def _session_master(session: Path, info: dict) -> Path:
    """現在の本番マスタ（Retrieval_integration.yaml の books.master_file）を使う．

    2026-12-03 変更: 以前は撮影時の写し master_snapshot.json を使っていたが，
    照合器（multikey_matcher.DEFAULT_MASTER_JSON）は本番マスタで照合するため，
    品目一覧と照合候補が食い違わないよう本番マスタに揃えた．写しは記録として残る．
    """
    if MASTER_OVERRIDE is not None:
        return MASTER_OVERRIDE
    path, _ = load_master()
    return path


def _load_target(shot: Path) -> dict:
    """指定品目（旧形式の撮影のみ test_target.json がある）．無ければ空．"""
    path = shot / "test_target.json"
    return _load_json(path) if path.is_file() else {}


def _safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in str(name))


def _intrinsics(shot: Path):
    params = _load_json(shot / "camera_intrinsics.json")
    intr = rs.intrinsics()
    intr.width, intr.height = int(params["width"]), int(params["height"])
    intr.fx, intr.fy = float(params["fx"]), float(params["fy"])
    intr.ppx, intr.ppy = float(params["ppx"]), float(params["ppy"])
    return intr, float(params["depth_scale"])


def ffs_depth_u16(shot: Path, depth_scale: float) -> np.ndarray:
    out = shot / "ffs_depth"
    path = out / "depth_ffs_u16.npy"
    if path.is_file():
        return np.load(path)
    out.mkdir(exist_ok=True)
    ir_left = cv2.imread(str(shot / "infrared_left.png"), cv2.IMREAD_GRAYSCALE)
    ir_right = cv2.imread(str(shot / "infrared_right.png"), cv2.IMREAD_GRAYSCALE)
    calibration = _load_json(shot / "stereo_calibration.json")
    ffs_m, sec, _ = compute_ffs_depth_rgb(ir_left, ir_right, calibration, out)
    depth = np.clip(np.where(np.isfinite(ffs_m), np.rint(ffs_m / depth_scale), 0), 0, 65535)
    depth = depth.astype(np.uint16)
    np.save(path, depth)
    _write_json(out / "ffs_timing.json", {"ffs_depth_seconds": float(sec)})
    print(f"   FFS 深度を計算 ({sec:.1f} s)")
    return depth


def recognize_once(recognizer, rgb_path: Path, depth: np.ndarray, query: str, intr,
                   depth_scale: float, keep_dir: Path, keep_extra: bool,
                   query_expiration: str | None = None,
                   query_spec_2: str | None = None) -> dict[str, Any]:
    """一時フォルダで本番の認識関数を 1 回実行し，必要なファイルだけ keep_dir に残す．"""
    keep_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="ffs_reco_") as tmp:
        work = Path(tmp)
        shutil.copy2(rgb_path, work / "after_init_rgb.png")
        np.save(work / "after_init_depth.npy", depth)
        try:
            # 2026-12-04: 同じ型番の行がマスタに複数あっても、有効期限で探す行を特定する（本番と同じ）
            result = recognizer(query, work, sam_device="gpu", intr=intr, depth_scale=depth_scale,
                                query_expiration=query_expiration,
                                query_spec_2=query_spec_2)
            status, error = "ok", None
        except Exception as exc:
            result = None
            status = "not_found" if "TargetMaskSelectionError" in type(exc).__name__ else "error"
            error = f"{type(exc).__name__}: {exc}"
            (keep_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        for name in KEEP_FILES:
            if (work / name).is_file():
                shutil.copy2(work / name, keep_dir / name)
        if (work / "final.png").is_file():
            img = cv2.imread(str(work / "final.png"))
            cv2.imwrite(str(keep_dir / "final.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if keep_extra:
            for name in ("ocr_overlay_perkey_top1.png", "selected_mask_refined_overlay.png",
                         "sam3_all_masks_overlay.png"):
                if (work / name).is_file():
                    shutil.copy2(work / name, keep_dir / name)
    record = {"status": status, "error": error,
              "seconds": time.perf_counter() - started}
    if result is not None:
        record.update({
            "selected_mask_index": result.get("selected_mask_index"),
            "selected_mask_score": result.get("selected_mask_score"),
            "selected_ocr_text": result.get("selected_ocr_text"),
            "selected_ocr_confidence": result.get("selected_ocr_confidence"),
            "width_mm": float(result["pred_book_width_mm"]),
            "point_3d_mm": [float(v) * 1000 for v in result["point_3d"]],
            "roll_deg": float(np.degrees(result["roll_rad"])),
            "target_uv": result.get("target_uv"),
        })
    _write_json(keep_dir / "record.json", record)
    return record


def mask_iou(a: Path, b: Path) -> float | None:
    if not (a.is_file() and b.is_file()):
        return None
    ma = cv2.imread(str(a), cv2.IMREAD_GRAYSCALE) > 0
    mb = cv2.imread(str(b), cv2.IMREAD_GRAYSCALE) > 0
    union = np.logical_or(ma, mb).sum()
    return float(np.logical_and(ma, mb).sum() / union) if union else None


def process_session(session: Path, items_mode: str) -> None:
    from detection.pro_handbook.sam3_runtime.integration_service_manager import Sam3ServiceSession
    from detection.pro_handbook.sam_py_demo.get_book_points_sam3_refined_sam2_width import (
        run_capture_and_pca_offline_sam3_refined_sam2_width as recognizer,
    )

    info = _load_json(session / "session.json")
    _, items = load_master(_session_master(session, info))
    shots = [s for s in sorted(session.glob("shot_*"))
             if (s / "after_init_rgb.png").is_file()]
    print(f"撮影 {len(shots)} 件 / マスタ {len(items)} 品目 / 対象: {items_mode}")
    with Sam3ServiceSession():
        for si, shot in enumerate(shots, 1):
            target = _load_target(shot)
            print(f"[{si}/{len(shots)}] {shot.name}"
                  + (f"  指定品目: {target.get('display_name')}" if target else ""))
            if items_mode == "target" and not target:
                print("   指定品目が記録されていないので飛ばします（--items all で全品目を認識）")
                continue
            intr, depth_scale = _intrinsics(shot)
            depths = {"rs": np.load(shot / "after_init_depth.npy")}
            if (shot / "infrared_left.png").is_file():
                try:
                    depths["ffs"] = ffs_depth_u16(shot, depth_scale)
                except Exception as exc:
                    print(f"   FFS 深度の計算に失敗（RealSense のみ認識）: {exc}")
            else:
                print("   赤外線画像が無いので FFS は飛ばします")
            run_items = [(i, it) for i, it in enumerate(items, 1)
                         if items_mode == "all" or it["book_name"] == target.get("book_name")]
            for depth_name, depth in depths.items():
                done = 0
                for idx, item in run_items:
                    keep = shot / "recognition" / depth_name / f"{idx:02d}_{_safe(item['book_name'])}"
                    if (keep / "record.json").is_file():
                        continue
                    rec = recognize_once(recognizer, shot / "after_init_rgb.png", depth,
                                         item["book_name"], intr, depth_scale, keep,
                                         keep_extra=True,
                                         query_expiration=item.get("expiration date"),
                                         query_spec_2=item.get("SPEC_2"))
                    done += 1
                    if item["book_name"] == target.get("book_name"):
                        print(f"   {DEPTH_LABEL[depth_name]:9s} 指定品目: {rec['status']}"
                              + (f"  幅 {rec['width_mm']:.1f} mm" if rec["status"] == "ok" else ""))
                print(f"   {DEPTH_LABEL[depth_name]}: {done} 品目を認識")


# ---------------------------------------------------------------------------
# 集計・レポート
# ---------------------------------------------------------------------------

def _f(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _recognition_seconds(rec_dir: Path) -> float | None:
    """認識時間 = 本番認識関数の processing_seconds．

    区間: RGB・深度の読み込み開始 → SAM3 マスク生成（深度によるマスク統合を含む）と
    OCR（並列）→ 照合（multikey_matcher）→ マスク手直し → 点群・PCA・幅・目標点 →
    デバッグ画像の保存，まで．撮影・アーム移動・FFS 深度計算・SAM3 サービスの起動は含まない．
    """
    p = rec_dir / "offline_recognition_result.json"
    return _f(_load_json(p).get("processing_seconds")) if p.is_file() else None


def collect_rows(session: Path) -> list[dict[str, Any]]:
    info = _load_json(session / "session.json")
    _, items = load_master(_session_master(session, info))
    rows = []
    for shot in sorted(session.glob("shot_*")):
        if not (shot / "recognition").is_dir():
            continue
        target = _load_target(shot)
        for idx, item in enumerate(items, 1):
            name = f"{idx:02d}_{_safe(item['book_name'])}"
            recs = {d: shot / "recognition" / d / name for d in DEPTHS}
            if not any((p / "record.json").is_file() for p in recs.values()):
                continue
            master_w = _f(item.get("book_width"))
            ffs_timing = shot / "ffs_depth" / "ffs_timing.json"
            row = {
                "shot": shot.name,
                # "_" で始まる列は内部用（画像名・旧形式データの判定）で，Excel/CSV には出さない
                "_指定品目": target.get("display_name"),
                "_品目番号": idx,
                "品目": item.get("display_name"),
                "book_name": item["book_name"],
                "SPEC_1": item.get("SPEC_1"),
                "SPEC_2": item.get("SPEC_2"),
                "有効期限": item.get("expiration date"),
                "_指定品目か": item["book_name"] == target.get("book_name"),
                "マスタ幅mm": master_w,
            }
            for d in DEPTHS:
                p = recs[d] / "record.json"
                r = _load_json(p) if p.is_file() else {"status": "未実行"}
                w = r.get("width_mm")
                err = (w - master_w) if (w is not None and master_w is not None) else None
                row.update({
                    f"{d}_結果": r["status"],
                    f"{d}_選択マスク": r.get("selected_mask_index"),
                    f"{d}_OCR文字列": r.get("selected_ocr_text"),
                    f"{d}_OCR確信度": r.get("selected_ocr_confidence"),
                    f"{d}_SAMスコア": r.get("selected_mask_score"),
                    f"{d}_幅mm": w,
                    f"{d}_幅誤差mm": err,
                    f"{d}_幅2mm以内": (abs(err) <= WIDTH_OK_MM) if err is not None else None,
                    f"{d}_roll度": r.get("roll_deg"),
                    f"{d}_Z_mm": (r.get("point_3d_mm") or [None] * 3)[2],
                    f"{d}_エラー": r.get("error"),
                    f"{d}_認識時間s": _recognition_seconds(recs[d]),
                    f"{d}_呼び出し全体s": r.get("seconds"),
                })
            row["FFS深度計算s(撮影ごと)"] = (_load_json(ffs_timing).get("ffs_depth_seconds")
                                       if ffs_timing.is_file() else None)
            iou = mask_iou(recs["rs"] / "selected_mask_refined.png",
                           recs["ffs"] / "selected_mask_refined.png")
            row["RSとFFSのマスクIoU"] = iou
            # IoU 0.5 未満 = 別の箱（または大きく違う範囲）を選んだとみなす
            row["選んだ箱が同じ"] = (iou >= 0.5) if iou is not None else (
                row["rs_結果"] == row["ffs_結果"] == "not_found")
            prs = _load_json(recs["rs"] / "record.json") if (recs["rs"] / "record.json").is_file() else {}
            pff = _load_json(recs["ffs"] / "record.json") if (recs["ffs"] / "record.json").is_file() else {}
            if prs.get("point_3d_mm") and pff.get("point_3d_mm"):
                row["目標点のずれmm"] = float(np.linalg.norm(
                    np.subtract(pff["point_3d_mm"], prs["point_3d_mm"])))
            rows.append(row)
    return rows


def _masks_differ(row: dict[str, Any]) -> bool:
    """RS と FFS で選んだマスクが（少しでも）違うか．マスクが無い行は違うとみなす．"""
    iou = row.get("RSとFFSのマスクIoU")
    return iou is None or iou < 0.9999


_JP_FONT_PATH = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")


def _put_text(img: np.ndarray, text: str, org: tuple[int, int], size: int) -> None:
    """日本語も描ける putText（org は文字の左下）．フォントが無ければ OpenCV で描く．"""
    if not _JP_FONT_PATH.is_file():
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, size / 32, (255, 255, 255), 3)
        return
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.truetype(str(_JP_FONT_PATH), size)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ImageDraw.Draw(pil).text(org, text, font=font, fill=(255, 255, 255), anchor="ls")
    img[:] = cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _side_by_side(shot: Path, name: str, title: str,
                  depths: tuple[str, ...] = DEPTHS) -> np.ndarray | None:
    """目視レビュー用画像．カメラの向きに合わせて各画像を 180 度回転して並べる．

    2026-12-03: マスクは RGB から作られ，RS と FFS で同じになることが多いので，
    同じ行は RealSense の 1 枚だけにする（depths=("rs",)）．違う行だけ 2 枚並べる．
    """
    tiles = []
    for d in depths:
        p = shot / "recognition" / d / name / "final.jpg"
        img = cv2.imread(str(p)) if p.is_file() else None
        if img is None:
            img = np.zeros((720, 1280, 3), np.uint8)
            rec_p = shot / "recognition" / d / name / "record.json"
            status = _load_json(rec_p)["status"] if rec_p.is_file() else "未実行"
            img = cv2.rotate(img, cv2.ROTATE_180)   # 文字が逆さにならないよう，先に回してから書く
            _put_text(img, f"{DEPTH_LABEL[d]}: {status}", (40, 360), 64)
            img = cv2.rotate(img, cv2.ROTATE_180)
        img = cv2.rotate(img, cv2.ROTATE_180)
        cv2.rectangle(img, (0, 0), (img.shape[1], 60), (0, 0, 0), -1)
        cv2.putText(img, DEPTH_LABEL[d], (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.5,
                    (255, 255, 255), 3)
        tiles.append(cv2.resize(img, (1280, 720)))
    grid = np.hstack(tiles)
    head = np.zeros((70, grid.shape[1], 3), np.uint8)
    _put_text(head, title, (15, 52), 42)
    return np.vstack([head, grid])


def build_report(session: Path) -> Path:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation

    rows = collect_rows(session)
    if not rows:
        raise SystemExit("認識結果がありません．先に認識を実行してください．")
    report = session / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    images = report / "認識結果"
    images.mkdir(parents=True)

    with (report / "全結果.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = [k for k in rows[0] if not k.startswith("_")]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    target_rows = [r for r in rows if r["_指定品目か"]]
    # 目視 T/F 用に，どちらかで認識が完了した組の画像を全部作る（見つからなかった品目は作らない）
    for r in rows:
        if r["rs_結果"] != "ok" and r["ffs_結果"] != "ok":
            continue
        name = f"{r['_品目番号']:02d}_{_safe(r['book_name'])}"
        differ = _masks_differ(r)
        r["RSとFFSでマスクが違う"] = differ
        # 2026-12-11: マスクが同じでも片方だけ error（RS の幅計測失敗など）なら，
        # RS だけ描くと黒画面になり選んだ箱が見えないので，両方並べる
        status_differ = r["rs_結果"] != r["ffs_結果"]
        note = ("  [RS / FFS マスク違い]" if differ
                else f"  [RS: {r['rs_結果']} / FFS: {r['ffs_結果']}]" if status_differ else "")
        img = _side_by_side(session / r["shot"], name,
                            f"{r['shot']}  query: {r['品目']} {r['SPEC_1'] or ''} {r['SPEC_2'] or ''}"
                            f" ({r['book_name']})" + note,
                            DEPTHS if (differ or status_differ) else ("rs",))
        fname = f"{r['shot']}__{r['_品目番号']:02d}_{_safe(r['品目'])}.jpg"
        cv2.imwrite(str(images / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        r["画像"] = f"{images.name}/{fname}"

    red = PatternFill("solid", fgColor="F8CBAD")
    yellow = PatternFill("solid", fgColor="FFE699")
    head_fill = PatternFill("solid", fgColor="1F4E78")
    wb = Workbook()

    def write_sheet(ws, data: list[dict[str, Any]], tf_columns: list[str]):
        base = [k for k in data[0] if not k.startswith("_")]
        # 品目・book_name・SPEC_1・SPEC_2・有効期限 の次に正誤と mask 列を置き，残りの記入列は末尾
        last = "有効期限" if "有効期限" in base else "SPEC_2"
        cut = base.index(last) + 1 if last in base else len(base)
        columns = base[:cut] + tf_columns[:2] + base[cut:] + tf_columns[2:]
        for c, name in enumerate(columns, 1):
            cell = ws.cell(row=1, column=c, value=name)
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = head_fill
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        for r_i, row in enumerate(data, 2):
            for c, name in enumerate(columns, 1):
                value = row.get(name)
                if isinstance(value, float):
                    value = round(value, 2)
                if isinstance(value, (list, dict)):
                    value = json.dumps(value, ensure_ascii=False)
                cell = ws.cell(row=r_i, column=c, value=value)
                if name.endswith("幅誤差mm") and isinstance(value, (int, float)) \
                        and abs(value) > WIDTH_OK_MM:
                    cell.fill = red
                if name == "選んだ箱が同じ" and value is False:
                    cell.fill = yellow
                if name.endswith("_結果") and value not in ("ok", None):
                    cell.fill = yellow
        if tf_columns:
            dv = DataValidation(type="list", formula1='"T,F"', allow_blank=True)
            ws.add_data_validation(dv)
            for name in [n for n in tf_columns if "正誤" in n]:  # T/F 選択は正誤列だけ
                col = get_column_letter(columns.index(name) + 1)
                dv.add(f"{col}2:{col}{len(data) + 1}")
        ws.auto_filter.ref = f"A1:{get_column_letter(len(columns))}{len(data) + 1}"
        ws.freeze_panes = "B2"
        for c in range(1, len(columns) + 1):
            ws.column_dimensions[get_column_letter(c)].width = 14

    # マスクが RS と FFS で同じ行は 1 つの T/F で両方を表す．違う行だけ FFS 側を別に記入する．
    # mask 列: マスク形状がおかしい（飛び地など）ものに "mask" と記入（2026-12-03 追加）
    tf = ["正誤(T/F)", "mask", "FFS正誤(マスクが違う行のみ)", "メモ"]
    ws = wb.active
    ws.title = "全品目"
    write_sheet(ws, rows, tf)
    if target_rows:  # 旧形式（撮影時に指定品目を入力した）データのみ
        write_sheet(wb.create_sheet("指定品目"), target_rows, tf)

    # 集計シート
    summ = wb.create_sheet("集計", 0)
    lines = summarize(rows)
    for i, (k, v) in enumerate(lines, 1):
        summ.cell(row=i, column=1, value=k).font = Font(bold=(v is None))
        summ.cell(row=i, column=2, value=v)
    summ.column_dimensions["A"].width = 60
    summ.column_dimensions["B"].width = 30
    summ.cell(row=len(lines) + 2, column=1,
              value="※ 正しい箱を選べたかは「全品目」シートの T/F 列に，画像フォルダを見ながら目視で記入．"
                    "RS と FFS でマスクが同じ行は「正誤(T/F)」だけでよい（画像も 1 枚）．"
                    "同じ型番の別の箱を選んだ場合は T（2026-09-14 方針）．")
    xlsx = report / f"FFS認識試験_{session.name}_{report.name[len('report_'):]}.xlsx"
    wb.save(xlsx)
    (report / "集計.txt").write_text("\n".join(f"{k}: {v}" if v is not None else f"\n■ {k}"
                                             for k, v in lines) + "\n", encoding="utf-8")
    return xlsx


def summarize(rows: list[dict[str, Any]]) -> list[tuple[str, Any]]:
    def rate(rs_, key, d):
        vals = [r[f"{d}_{key}"] for r in rs_ if r.get(f"{d}_{key}") is not None]
        return f"{sum(bool(v) for v in vals)}/{len(vals)}" if vals else "-"

    target = [r for r in rows if r["_指定品目か"]]
    out: list[tuple[str, Any]] = []
    if target:
        out += [("指定品目（旧形式データのみ）", None), ("撮影数", len(target))]
        for d in DEPTHS:
            ok = sum(r[f"{d}_結果"] == "ok" for r in target)
            out.append((f"{DEPTH_LABEL[d]}: 認識が完了した数（品目照合で見つかった）", f"{ok}/{len(target)}"))
            out.append((f"{DEPTH_LABEL[d]}: 幅誤差 2mm 以内", rate(target, "幅2mm以内", d)))
            errs = [abs(r[f"{d}_幅誤差mm"]) for r in target if r.get(f"{d}_幅誤差mm") is not None]
            if errs:
                out.append((f"{DEPTH_LABEL[d]}: 幅誤差の絶対値 中央値 mm", round(float(np.median(errs)), 2)))
        same = [r["選んだ箱が同じ"] for r in target]
        out.append(("RS と FFS で選んだ箱が同じ", f"{sum(bool(v) for v in same)}/{len(same)}"))
    out.append(("認識時間（秒）", None))
    for d in DEPTHS:
        secs = [r[f"{d}_認識時間s"] for r in rows if r.get(f"{d}_認識時間s") is not None]
        if secs:
            out.append((f"{DEPTH_LABEL[d]}: 認識時間 平均 / 中央値 / 最大",
                        f"{np.mean(secs):.2f} / {np.median(secs):.2f} / {np.max(secs):.2f}（{len(secs)}回）"))
    ffs_secs = {r["shot"]: r["FFS深度計算s(撮影ごと)"] for r in rows
                if r.get("FFS深度計算s(撮影ごと)") is not None}
    if ffs_secs:
        v = list(ffs_secs.values())
        out.append(("FFS 深度計算（撮影ごと1回） 平均 / 中央値 / 最大",
                    f"{np.mean(v):.2f} / {np.median(v):.2f} / {np.max(v):.2f}（{len(v)}枚）"))
    out.append(("全品目（識別への影響）", None))
    out.append(("認識した組（撮影×品目）", len(rows)))
    both_ok = [r for r in rows if r["rs_結果"] == "ok" and r["ffs_結果"] == "ok"]
    out.append(("両方で認識完了", len(both_ok)))
    out.append(("両方完了のうち選んだ箱が違う（IoU<0.5）",
                sum(not r["選んだ箱が同じ"] for r in both_ok)))
    out.append(("RS だけ完了", sum(r["rs_結果"] == "ok" and r["ffs_結果"] != "ok" for r in rows)))
    out.append(("FFS だけ完了", sum(r["ffs_結果"] == "ok" and r["rs_結果"] != "ok" for r in rows)))
    for d in DEPTHS:
        out.append((f"{DEPTH_LABEL[d]}: 幅誤差 2mm 以内（認識完了分）", rate(rows, "幅2mm以内", d)))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path, help="capture_recognition_shots.py の試験フォルダ")
    parser.add_argument("--items", choices=("all", "target"), default="all",
                        help="all=マスタ全品目（既定） / target=指定品目だけ")
    parser.add_argument("--report-only", action="store_true", help="認識せずレポートだけ作り直す")
    parser.add_argument("--master", type=Path, default=None,
                        help="照合・品目一覧に使うマスタ JSON（省略時は本番マスタ）")
    args = parser.parse_args()
    session = args.session.resolve()
    if args.master is not None:
        global MASTER_OVERRIDE
        MASTER_OVERRIDE = args.master.resolve()
        # 照合器は引数でマスタを受け取らず既定値を読むので，このプロセス内だけ差し替える
        import catheter.multikey_matcher as mm
        mm.DEFAULT_MASTER_JSON = MASTER_OVERRIDE
        print(f"マスタ: {MASTER_OVERRIDE}")
    if not args.report_only:
        process_session(session, args.items)
    xlsx = build_report(session)
    print(f"\nレポート: {xlsx}")
    print((xlsx.parent / "集計.txt").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
