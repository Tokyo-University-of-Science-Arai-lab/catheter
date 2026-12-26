"""背表紙ごとの正立 OCR（2026-12-11 追加）。

本番の OCR は画像全体を90°回して1回で読むため、縦書きの文字が横に寝た状態で読まれる。
漫画の丸数字の巻数などはこの向きだと読めない（本気: 12冊中3冊）。
SAM3 のマスクごとに背表紙を最小外接矩形でまっすぐにし、長辺を縦にして切り出して読むと
読めるようになった（本気: 12冊すべて。検証は 実験データ/巻数読み取り検証_20261211/）。

流れ（MULTIKEY_PER_MASK_OCR が replace / union / best / best_union のときだけ）:
  1. OCR サブプロセス（OCR/paddle_ocr_test.py）は画像全体を読んだあと、
     shot_dir/mask_crops/ に _ready.json か _skip ができるまで待つ（モデルを読み直さないため）
  2. 本体は SAM3 のマスクができたら wait_ocr_subprocess(..., masks=masks) の中で
     prepare_crops() を呼び、切り出し画像と _ready.json を書く。masks を渡さない呼び出し元では
     write_skip() で _skip を書くので、OCR サブプロセスが待ち続けることはない
  3. OCR サブプロセスは切り出しを 0°/180° の両方で読み、信頼度の高い向きを採って
     shot_dir/ocr_per_mask_raw.json に書いて終わる
  4. 本体は finalize() でマスク番号に対応づけ、shot_dir/ocr_per_mask.json に書く。
     照合器（multikey_matcher）はこのファイルをマスクごとの文字列として使う

SAM3 のマスクができてから読むので、この分は SAM3 と並行には走らない。
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

PER_MASK_OCR_JSON = "ocr_per_mask.json"
RAW_JSON = "ocr_per_mask_raw.json"
CROP_DIR = "mask_crops"
READY_FILE = "_ready.json"
SKIP_FILE = "_skip"


def enabled() -> bool:
    from catheter import multikey_matcher as mk
    return mk.PER_MASK_OCR_MODE in ("replace", "union", "best", "best_union")


def straighten_mask_crop(bgr: np.ndarray, mask01) -> np.ndarray | None:
    """マスクの最小外接矩形で切り出し、長辺が縦になるように回した画像を返す。

    上下（0°/180°）は決めない。OCR 側が両方読んで信頼度の高い方を採る。
    """
    m = (np.asarray(mask01) > 0).astype(np.uint8)
    if m.ndim > 2:
        m = np.squeeze(m)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < 50:
        return None
    (cx, cy), (w, h), ang = cv2.minAreaRect(c)
    if w > h:  # 長辺を縦に
        w, h, ang = h, w, ang + 90
    M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
    rot = cv2.warpAffine(bgr, M, (bgr.shape[1], bgr.shape[0]),
                         flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255))
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    crop = rot[max(0, y0):max(0, y0) + int(round(h)), max(0, x0):max(0, x0) + int(round(w))]
    return crop if crop.size else None


def _reset(shot_dir: Path) -> Path:
    crop_dir = Path(shot_dir) / CROP_DIR
    crop_dir.mkdir(exist_ok=True)
    for name in (READY_FILE, SKIP_FILE):
        (crop_dir / name).unlink(missing_ok=True)
    (Path(shot_dir) / RAW_JSON).unlink(missing_ok=True)
    (Path(shot_dir) / PER_MASK_OCR_JSON).unlink(missing_ok=True)
    return crop_dir


def prepare_for_ocr(shot_dir: Path) -> None:
    """OCR サブプロセスを起動する前に、前回の印や結果を片づける。"""
    if enabled():
        _reset(shot_dir)


def prepare_crops(shot_dir: Path, masks) -> None:
    """切り出し画像を書き、最後に _ready.json を置いて OCR サブプロセスに知らせる。"""
    shot_dir = Path(shot_dir)
    crop_dir = shot_dir / CROP_DIR
    crop_dir.mkdir(exist_ok=True)
    bgr = cv2.imread(str(shot_dir / "after_init_rgb.png"), cv2.IMREAD_COLOR)
    crops, index_of = [], []
    if bgr is not None:
        for i, m in enumerate(masks):
            crop = straighten_mask_crop(bgr, m)
            if crop is None:
                continue
            p = crop_dir / f"mask_{i + 1:02d}.png"
            cv2.imwrite(str(p), crop)
            crops.append(str(p.resolve()))
            index_of.append(i)
    tmp = crop_dir / (READY_FILE + ".tmp")
    tmp.write_text(json.dumps({"n_masks": len(masks), "crops": crops, "mask_index": index_of},
                              ensure_ascii=False), encoding="utf-8")
    tmp.replace(crop_dir / READY_FILE)  # 書き終わってから見えるように


def write_skip(shot_dir: Path) -> None:
    crop_dir = Path(shot_dir) / CROP_DIR
    crop_dir.mkdir(exist_ok=True)
    (crop_dir / SKIP_FILE).write_text("", encoding="utf-8")


def finalize(shot_dir: Path) -> Path | None:
    """OCR サブプロセスの結果をマスク番号に対応づけて ocr_per_mask.json に書く。"""
    shot_dir = Path(shot_dir)
    ready_p = shot_dir / CROP_DIR / READY_FILE
    raw_p = shot_dir / RAW_JSON
    if not (ready_p.is_file() and raw_p.is_file()):
        return None
    ready = json.loads(ready_p.read_text(encoding="utf-8"))
    raw = json.loads(raw_p.read_text(encoding="utf-8"))
    per_mask = [None] * int(ready["n_masks"])
    for i, item in zip(ready["mask_index"], raw.get("items", [])):
        per_mask[i] = item
    out = shot_dir / PER_MASK_OCR_JSON
    out.write_text(json.dumps({
        "n_masks": len(per_mask),
        "masks": [{"mask": f"mask_{i + 1}",
                   **(item or {"rot": None, "rec_texts": [], "rec_scores": []})}
                  for i, item in enumerate(per_mask)],
        "ocr_seconds": raw.get("seconds"),
        "wait_seconds": raw.get("wait_seconds"),
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    return out
