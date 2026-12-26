"""品目を紐づけた正解マスクと認識結果を IoU で突き合わせ，T/F を目視なしで自動判定する．

2026-12-17 作成（ユーザー要望: anno_editor で正解マスクに商品マスタの品目を紐づけ，
「指定した商品を選べたか」と「把持対象にしなかった品目の割り当ても合っているか」を自動で知りたい）．

入力:
  - 正解: <試験フォルダ>/annotations/instances_default.json（anno_editor で作る）
      各領域の attributes に product_index（-1 = マスタ外）・book_name・expiration．
      品目が 1 つも付いていない画像は「まだアノテーションしていない」とみなして判定から外す．
      一部だけ未設定の画像は警告し，未設定の領域は判定では「マスタ外」と同じに扱う．
  - 認識: ffs_full_recognition_test.py の出力 shot_XXX/recognition/<rs|ffs>/<番号>_<book_name>/
      record.json（成否）・multikey_match_debug.json（全品目のマスク割り当て）・
      sam3_service_masks.npz（SAM3 全マスク．masks[k-1] が mask_k）・original_prediction_mask.png
      ※ sam3_service_masks.npz は 2026-12-17 以降の実行でだけ残る．無ければ指定品目の判定だけ行う．

判定（1 回の認識 = 指定品目 1 つ．その中で全品目の割り当てを判定する）:
  1. 認識マスクと IoU が最大の正解領域を対応先とする（IoU が --iou 未満なら「対応なし」）．
  2. 対応先の型番(book_name)が品目と同じなら T．同型番の別の箱も T（同型番はどれを選んでも正解の方針）．
     型番と有効期限まで一致したかは「期限まで一致」列に別途出す．
  3. マスクを割り当てなかった品目（照合スコアが足切り未満など）は，その型番が画像に写っていなければ T
     （該当なしが正解），写っていれば F（見逃し）．
  4. 判定不可の印（attributes.unreadable，anno_editor の X キー）が付いた箱は，人が見ても品目を読めない箱．
     その箱の品目を割り当てた・割り当てなかったは「対象外」とし，成功率の分母に入れない．
     別の品目を割り当てたときだけ F（実際の出庫で違う箱を取り出すことになるため）．2026-12-20 ユーザー決定．
  照合マスタと正解のマスタは行番号ではなく型番で突き合わせる（試験は本番マスタで照合することがあるため）．

使い方（リポジトリ直下から）:
  python evaluate_annotation_match.py "captures/recognition_shots/<フォルダ>"
  python evaluate_annotation_match.py "captures/recognition_shots/<フォルダ>" --depth rs --iou 0.5

出力: <試験フォルダ>/annotation_eval_<日時>/
  判定_指定品目.csv   … 認識 1 回ごとの指定品目の T/F
  判定_全割り当て.csv … 認識 1 回ごとの全品目の割り当ての T/F（指定品目の行も含む）
  集計.txt
  F画像/              … 指定品目が F になった回の確認画像（緑 = 正解の対応先，赤 = 認識マスク）
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEPTHS = ("rs", "ffs")
OUT_OF_MASTER = -1
SKIP = "対象外"                              # 判定不可の箱．成功率に数えない


# ---------------------------------------------------------------- 正解

def _rle_decode(seg: dict) -> np.ndarray:
    """非圧縮 RLE（CVAT の COCO 出力形式，列優先）をマスクにする．"""
    h, w = seg["size"]
    counts = seg["counts"]
    if isinstance(counts, str):
        raise ValueError("圧縮RLE(counts文字列)は未対応")
    flat = np.zeros(h * w, dtype=bool)
    pos, val = 0, 0
    for n in counts:
        if val:
            flat[pos:pos + n] = True
        pos += n
        val ^= 1
    return np.ascontiguousarray(flat.reshape((w, h)).T)


def _ann_mask(ann: dict, h: int, w: int) -> np.ndarray:
    seg = ann.get("segmentation")
    if isinstance(seg, dict):
        return _rle_decode(seg)
    mask = np.zeros((h, w), np.uint8)
    for poly in seg or []:
        if len(poly) >= 6:
            pts = np.round(np.asarray(poly, float).reshape(-1, 2)).astype(np.int32)
            cv2.fillPoly(mask, [pts], 1)
    return mask.astype(bool)


def load_ground_truth(path: Path) -> dict[str, list[dict]]:
    """shot 名（file_name の拡張子なし）→ 正解領域のリスト．"""
    data = json.loads(path.read_text(encoding="utf-8"))
    anns_by_image = defaultdict(list)
    for a in data.get("annotations", []):
        anns_by_image[a["image_id"]].append(a)
    out = {}
    for im in data.get("images", []):
        h, w = int(im["height"]), int(im["width"])
        regions = []
        # 番号は anno_editor の一覧と同じく画面の左から右の順(マスク重心の x)で振る
        masks = [(_ann_mask(a, h, w), a) for a in anns_by_image[im["id"]]]
        masks.sort(key=lambda ma: float(np.nonzero(ma[0])[1].mean()) if ma[0].any() else 0.0)
        for k, (mask, a) in enumerate(masks, 1):
            at = a.get("attributes") or {}
            pi = at.get("product_index")
            labeled = pi not in (None, "")
            pi = int(pi) if labeled else None
            regions.append({
                "no": k,
                "mask": mask,
                "labeled": labeled,
                "unreadable": bool(at.get("unreadable")),
                "product_index": pi,
                "book_name": str(at.get("book_name", "")) if labeled and pi != OUT_OF_MASTER else "",
                "expiration": str(at.get("expiration", "")) if labeled and pi != OUT_OF_MASTER else "",
                "display_name": str(at.get("display_name", "")) if labeled and pi != OUT_OF_MASTER else "",
            })
        out[Path(im["file_name"]).stem] = regions
    return out


def region_label(r: dict | None) -> str:
    if r is None:
        return "（対応なし）"
    if not r["labeled"]:
        return f"#{r['no']} 未設定"
    if r["product_index"] == OUT_OF_MASTER:
        return f"#{r['no']} マスタ外"
    return f"#{r['no']} {r['display_name']} {r['book_name']}" + ("（判定不可）" if r["unreadable"] else "")


# ---------------------------------------------------------------- 認識

def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 0.0


def best_region(mask: np.ndarray, regions: list[dict], thr: float) -> tuple[dict | None, float]:
    best, best_iou = None, 0.0
    for r in regions:
        v = iou(mask, r["mask"])
        if v > best_iou:
            best, best_iou = r, v
    return (best if best_iou >= thr else None), best_iou


def judge(book_name: str, expiration: str | None, region: dict | None,
          present: bool) -> tuple[str, str, bool | None]:
    """(T/F, 理由, 期限まで一致)．region=None はマスク無し or 対応なし．"""
    if region is None:
        return "F", "正解の領域と対応しない", None
    if not region["labeled"] or region["product_index"] == OUT_OF_MASTER:
        return "F", "マスタ外/未設定の箱を選んだ", False
    if region["book_name"] != book_name:
        return "F", f"別品目を選んだ（{region['display_name']} {region['book_name']}）", False
    if region["unreadable"]:
        return SKIP, "判定不可の箱に正しい品目を割り当てた", None
    exact = (expiration is None) or (region["expiration"] == str(expiration))
    return "T", "" if exact else "同型番の別の箱", exact


def judge_none(present: list[dict], n_assigned: int, why_f: str) -> tuple[str, str, None]:
    """マスクを選ばなかった品目の判定．present = 同じ型番の正解領域，n_assigned = 同じ型番で割り当て済みの行数．"""
    if not present:
        return "T", "該当なしが正解", None
    n_read = sum(not r["unreadable"] for r in present)
    if n_read < len(present) and n_assigned >= n_read:
        return SKIP, "判定不可の箱なので数えない", None
    return "F", why_f, None


def load_npz_masks(run: Path) -> np.ndarray | None:
    p = run / "sam3_service_masks.npz"
    if not p.is_file():
        return None
    return np.load(p, allow_pickle=False)["masks"].astype(bool)


def mask_by_name(masks: np.ndarray | None, name: str | None) -> np.ndarray | None:
    if masks is None or not name or not str(name).startswith("mask_"):
        return None
    k = int(str(name).split("_", 1)[1])
    return masks[k - 1] if 1 <= k <= len(masks) else None


def save_f_image(rgb: np.ndarray, pred: np.ndarray | None, gt: dict | None, wanted: list[dict],
                 title: str, path: Path) -> None:
    img = rgb.copy()
    def outline(mask, color, thick):
        cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cs, -1, color, thick, cv2.LINE_AA)
    for r in wanted:                         # 本来選ぶべき箱（黄）
        outline(r["mask"], (0, 220, 255), 2)
    if gt is not None:                       # 選んだマスクの対応先（緑）
        outline(gt["mask"], (0, 200, 0), 2)
    if pred is not None:                     # 認識マスク（赤，半透明）
        red = img.copy()
        red[pred] = (0, 0, 255)
        img = cv2.addWeighted(img, 0.65, red, 0.35, 0)
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, title, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])


# ---------------------------------------------------------------- 本体

def evaluate(session: Path, ann_path: Path, depths: list[str], thr: float) -> Path:
    gt_all = load_ground_truth(ann_path)
    out_dir = session / f"annotation_eval_{datetime.now():%Y%m%d_%H%M%S}"
    target_rows: list[dict[str, Any]] = []
    assign_rows: list[dict[str, Any]] = []
    warnings: list[str] = []
    no_npz_runs = 0

    for shot_name, regions in sorted(gt_all.items()):
        shot = session / shot_name
        unl = [r["no"] for r in regions if not r["labeled"]]
        if regions and len(unl) == len(regions):
            warnings.append(f"{shot_name}: 品目が1つも付いていないので判定から外しました（未アノテーション）")
            continue
        if unl:
            warnings.append(f"{shot_name}: 商品未設定の領域 #{unl}（マスタ外として判定）")
        unr = [r for r in regions if r["unreadable"]]
        if unr:
            warnings.append(f"{shot_name}: 判定不可 {len(unr)} 箱（" + "、".join(f"#{r['no']} {r['display_name']}" for r in unr) + "）")
        rgb = cv2.imread(str(shot / "after_init_rgb.png"))
        for depth in depths:
            base = shot / "recognition" / depth
            if not base.is_dir():
                continue
            for run in sorted(p for p in base.iterdir() if p.is_dir()):
                rec_p, dbg_p = run / "record.json", run / "multikey_match_debug.json"
                if not rec_p.is_file():
                    continue
                rec = json.loads(rec_p.read_text(encoding="utf-8"))
                dbg = json.loads(dbg_p.read_text(encoding="utf-8")) if dbg_p.is_file() else {}
                row = dbg.get("master_row") or {}
                q_book = str(row.get("book_name") or dbg.get("query") or run.name.split("_", 1)[1])
                q_exp = row.get("expiration date")
                q_disp = str(row.get("display_name", ""))
                wanted = [r for r in regions if r["labeled"] and r["book_name"] == q_book]
                masks = load_npz_masks(run)
                if masks is None:
                    no_npz_runs += 1

                # ---- 指定品目
                pred = None
                if rec.get("status") == "ok":
                    pm = run / "original_prediction_mask.png"
                    if pm.is_file():
                        pred = cv2.imread(str(pm), cv2.IMREAD_GRAYSCALE) > 0
                    else:
                        pred = mask_by_name(masks, dbg.get("selected_mask"))
                if pred is None:
                    region, best = None, 0.0
                    others = sum(1 for a in dbg.get("all_assignments", [])
                                 if str(a.get("book_name", "")) == q_book and a.get("assigned_mask") and not a.get("is_query"))
                    tf, why, exact = judge_none(wanted, others, f"選べなかった（{rec.get('status')}）")
                else:
                    region, best = best_region(pred, regions, thr)
                    tf, why, exact = judge(q_book, q_exp, region, bool(wanted))
                target_rows.append({
                    "shot": shot_name, "深度": depth, "指定品目": q_disp, "book_name": q_book,
                    "有効期限": q_exp or "", "認識状態": rec.get("status"),
                    "選択マスク": dbg.get("selected_mask", ""), "対応した正解": region_label(region),
                    "IoU": round(best, 3) if pred is not None else "", "結果": tf,
                    "期限まで一致": "" if exact is None else exact, "理由": why,
                    "正解に写っている数": len(wanted),
                })
                if tf == "F" and rgb is not None:
                    save_f_image(rgb, pred, region, wanted,
                                 f"{shot_name} {depth} {q_disp} {q_book}: {why}",
                                 out_dir / "F画像" / f"{shot_name}__{depth}__{run.name}.jpg")

                # ---- 全品目の割り当て（npz がある回だけ）
                if masks is None:
                    continue
                for a in dbg.get("all_assignments", []):
                    b = str(a.get("book_name", ""))
                    present = [r for r in regions if r["labeled"] and r["book_name"] == b]
                    m = mask_by_name(masks, a.get("assigned_mask"))
                    if m is None:
                        region, best = None, 0.0
                        others = sum(1 for x in dbg.get("all_assignments", [])
                                     if str(x.get("book_name", "")) == b and x.get("assigned_mask"))
                        tf, why, exact = judge_none(present, others, "写っているのに割り当てなし（見逃し）")
                    else:
                        region, best = best_region(m, regions, thr)
                        # 割り当て側には有効期限が無いので，期限の一致は見ない
                        tf, why, exact = judge(b, None, region, bool(present))
                    assign_rows.append({
                        "shot": shot_name, "深度": depth, "認識フォルダ": run.name, "この回の指定品目": q_book,
                        "指定品目の行": bool(a.get("is_query")),
                        "品目": str(a.get("display_name", "")), "book_name": b,
                        "割り当てマスク": a.get("assigned_mask") or "", "照合スコア": a.get("score"),
                        "決め手キー": a.get("winning_key") or "", "対応した正解": region_label(region),
                        "IoU": round(best, 3) if m is not None else "", "結果": tf, "理由": why,
                    })

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(out_dir / "判定_指定品目.csv", target_rows)
    _write_csv(out_dir / "判定_全割り当て.csv", assign_rows)
    summary = _summary(session, ann_path, thr, target_rows, assign_rows, warnings, no_npz_runs)
    (out_dir / "集計.txt").write_text(summary, encoding="utf-8")
    print(summary)
    return out_dir


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("（該当なし）\n", encoding="utf-8-sig")
        return
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _rate(rows: list[dict]) -> str:
    n = sum(r["結果"] != SKIP for r in rows)
    t = sum(r["結果"] == "T" for r in rows)
    skip = f"（ほかに判定不可で対象外 {len(rows) - n} 件）" if n < len(rows) else ""
    return (f"{t}/{n} ({100 * t / n:.1f}%)" if n else "0/0") + skip


def _summary(session, ann_path, thr, target_rows, assign_rows, warnings, no_npz_runs) -> str:
    L = [f"試験フォルダ: {session}", f"正解: {ann_path}", f"IoU しきい値: {thr}", ""]
    if warnings:
        L += ["【警告・確認】"] + [f"  {w}" for w in warnings] + [""]
    for depth in DEPTHS:
        tr = [r for r in target_rows if r["深度"] == depth]
        if not tr:
            continue
        L.append(f"== {depth} ==")
        L.append(f"指定品目を選べた: {_rate(tr)}")
        ex = [r for r in tr if r["結果"] == "T" and r["期限まで一致"] is False]
        if ex:
            L.append(f"  うち同型番の別の箱（期限が違う）を選んだ: {len(ex)} 件（T 扱い）")
        ar = [r for r in assign_rows if r["深度"] == depth]
        if ar:
            non_q = [r for r in ar if not r["指定品目の行"]]
            L.append(f"全品目の割り当て（指定品目以外）: {_rate(non_q)}")
            runs = defaultdict(list)
            for r in non_q:
                runs[(r["shot"], r["認識フォルダ"])].append(r["結果"] != "F")   # 同型番2行も別の回として数える
            perfect = sum(all(v) for v in runs.values())
            L.append(f"  全品目が正しく割り当てられた回: {perfect}/{len(runs)}")
        fs = [r for r in tr if r["結果"] == "F"]
        for r in fs:
            L.append(f"  F {r['shot']} {r['指定品目']} {r['book_name']}: {r['理由']}"
                     f"（対応: {r['対応した正解']} IoU {r['IoU']}）")
        L.append("")
    if no_npz_runs:
        L.append(f"※ sam3_service_masks.npz が無い認識 {no_npz_runs} 回は、全品目の割り当てを判定していません"
                 "（2026-12-17 より前の実行。認識を再実行すると残ります）。")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path, help="capture_recognition_shots.py の試験フォルダ")
    ap.add_argument("--annotations", type=Path, default=None,
                    help="正解 JSON（省略時は <試験フォルダ>/annotations/instances_default.json）")
    ap.add_argument("--depth", choices=("rs", "ffs", "both"), default="both")
    ap.add_argument("--iou", type=float, default=0.5, help="正解の領域と対応したとみなす IoU の下限")
    args = ap.parse_args()
    session = args.session.resolve()
    ann = (args.annotations or session / "annotations" / "instances_default.json").resolve()
    if not ann.is_file():
        raise SystemExit(f"正解 JSON がありません: {ann}")
    depths = list(DEPTHS) if args.depth == "both" else [args.depth]
    out = evaluate(session, ann, depths, args.iou)
    print(f"出力: {out}")


if __name__ == "__main__":
    main()
