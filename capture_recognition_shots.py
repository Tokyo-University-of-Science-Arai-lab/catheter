"""認識検証用データ（captures/recognition_shots/）を撮るスクリプト．

ここで撮ったデータは FFS（深度）に限らず，OCR・SAM3・品目照合のスコア計算式など，
認識にかかわるもろもろの比較・検証に使い回す前提（2026-12-03 方針）．
撮影は Enter だけ．正解（写っている品目・並び順・正解マスクなど）は必要になってから
画像を見て後付けする（2026-12-03 方針: 今は撮影を軽くしてデータを貯めることを優先）．

アームは動かさない．撮影姿勢への移動は事前に自分で行う
（例: python3 -m xarm7.control.xarm_init_to_capture）．

撮影は本番と同じ関数（capture_rgbd_once_no_mask_merge_no_side_filter）で行う．

試験フォルダの中身:
  session.json                      作成日時・ラベル・品目照合が読むマスタのパス
  master_snapshot.json              撮影時点の照合用マスタの写し（後でマスタが変わっても追える）
  shot_XXX/after_init_rgb.png       RGB（本番と同じ 1280x720）
  shot_XXX/after_init_depth.npy     RealSense 深度（本番フィルタ後）
  shot_XXX/after_init_depth_unfiltered.npy   フィルタ前
  shot_XXX/infrared_left.png / infrared_right.png / stereo_calibration.json   FFS 等のステレオ用
  shot_XXX/camera_intrinsics.json / realsense_capture_metadata.json
  shot_XXX/memo.txt                 撮影時にメモを入力した場合のみ

使い方（リポジトリ直下から）:
  python capture_recognition_shots.py                 # 新しい試験フォルダを作って撮影
  python capture_recognition_shots.py --label 2段目    # フォルダ名にラベルを付ける
  python capture_recognition_shots.py --resume captures/recognition_shots/<フォルダ>   # 続きを撮る

FFS と RealSense を比べる場合は撮影後に:
  python ffs_full_recognition_test.py captures/recognition_shots/<フォルダ>
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parent
TEST_ROOT = REPO / "captures" / "recognition_shots"
CONFIG_PATH = REPO / "Retrieval_integration.yaml"


def load_master(path: Path | None = None) -> tuple[Path, list[dict]]:
    """マスタ JSON を読む（ffs_full_recognition_test.py などの評価側が使う）．"""
    if path is None:
        config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
        path = Path(config["books"]["master_file"])
    items = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(items, list):
        raise ValueError(f"マスタは品目のリストである必要があります: {path}")
    return Path(path), items


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--label", default="", help="試験フォルダ名に付けるラベル")
    parser.add_argument("--resume", type=Path, default=None, help="既存の試験フォルダに追加で撮る")
    args = parser.parse_args()

    # 本番と同じ撮影関数（赤外線保存付き）
    from detection.pro_handbook.sam_py_demo.get_book_points_no_mask_merge_no_side_filter import (
        capture_rgbd_once_no_mask_merge_no_side_filter,
    )

    if args.resume:
        session = args.resume.resolve()
        if not (session / "session.json").is_file():
            raise SystemExit(f"試験フォルダではありません（session.json が無い）: {session}")
    else:
        from catheter.multikey_matcher import DEFAULT_MASTER_JSON as matcher_master
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        session = TEST_ROOT / (f"{stamp}_{args.label}" if args.label else stamp)
        session.mkdir(parents=True, exist_ok=False)
        (session / "session.json").write_text(json.dumps({
            "created": datetime.now().isoformat(timespec="seconds"),
            "label": args.label,
            "purpose": "認識検証用データ（FFS・OCR・SAM3・スコア計算式などの比較・検証）",
            # 認識の品目照合（catheter/multikey_matcher.py）が実際に読むマスタ
            "master_file": str(matcher_master),
            "master_snapshot": "master_snapshot.json",
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        shutil.copy2(matcher_master, session / "master_snapshot.json")
    print(f"試験フォルダ: {session}")

    shot_index = len(sorted(session.glob("shot_*")))
    while True:
        text = input(f"\n[shot_{shot_index:03d}] Enter で撮影（メモを書くなら入力してから Enter）"
                     " / q で終了: ").strip()
        if text.lower() == "q":
            break
        shot_dir = session / f"shot_{shot_index:03d}"
        shot_dir.mkdir(parents=False, exist_ok=False)
        if text:
            (shot_dir / "memo.txt").write_text(text + "\n", encoding="utf-8")
        try:
            _, _, _, _, metadata = capture_rgbd_once_no_mask_merge_no_side_filter(shot_dir)
        except Exception as exc:
            print(f"  撮影失敗: {type(exc).__name__}: {exc}")
            print(f"  （{shot_dir} は撮影失敗のフォルダです．処理スクリプトは自動で飛ばします）")
            shot_index += 1
            continue
        ir_ok = metadata.get("ffs_stereo_inputs_saved")
        print(f"  保存: {shot_dir}  赤外線: {'OK' if ir_ok else '保存されていません（FFS比較不可）'}")
        shot_index += 1

    try:
        shown = session.relative_to(REPO)
    except ValueError:
        shown = session
    print(f"\n撮影終了: {shown}\n"
          f"FFS と RealSense を比べる場合: python ffs_full_recognition_test.py {shown}")


if __name__ == "__main__":
    main()
