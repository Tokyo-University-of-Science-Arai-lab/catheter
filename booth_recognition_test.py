"""ブース前提の認識試験: 写真 1 枚につき認識を 1 回だけ行い，全商品の割り当てを正解データと照合する．

2026-12-20 作成（実験方法チャット）．capture_booth_test.py で撮り，anno_editor で正解を付けた試験フォルダが対象．
照合（multikey_matcher）は 1 回で「全マスク × マスタ全商品」の一対一対応付けを解くので，商品ごとに認識を
繰り返さなくても全商品の結果が得られる．マスタは 3 ブース分（master_snapshot.json，45 行）をまとめて渡す．

判定（マスタの 1 行 = 1 箱．有効期限だけが違う箱も別の箱として扱う）
  T      : 割り当てたマスクが，その箱の正解領域と IoU がしきい値以上で重なる
           （しきい値以上で重なる領域が複数あれば IoU が最大の領域と対応させる）
  T(なし): 写っていない箱に，マスクを割り当てなかった
  F      : 別の箱のマスクを割り当てた / 写っているのに割り当てなかった / どの正解領域とも重ならない
  対象外 : 正解データで「判定不可」の箱について，正しく割り当てた，または割り当てなかった（数えない）

画像の成否: F が 1 つも無ければ成功．「全 3 ブース」と「1-1-1-2 の商品だけ」の 2 通りを出す．

使い方（リポジトリ直下から）:
  python booth_recognition_test.py captures/recognition_shots/<フォルダ> --shots 0-4
  python booth_recognition_test.py captures/recognition_shots/<フォルダ> --shots 0-4 --eval-only

出力:
  shot_XXX/recognition_booth/   認識の生データ（済んでいれば使い回す．--redo でやり直し，前の分は名前を変えて残す）
  booth_eval_<日時>/            集計.txt，判定.csv，確認画像（shot_XXX.jpg）
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

CENTER = "1-1-1-2"


def parse_shots(s: str) -> list[int]:
    out = []
    for p in s.split(","):
        a, _, b = p.partition("-")
        out += range(int(a), int(b or a) + 1)
    return out


def recognize(session: Path, shots: list[int], master_path: Path, redo: bool) -> None:
    import catheter.multikey_matcher as mm
    mm.DEFAULT_MASTER_JSON = master_path          # 照合器はマスタを引数で受け取らないので，この実行の中だけ差し替える
    from detection.pro_handbook.sam3_runtime.integration_service_manager import Sam3ServiceSession
    from detection.pro_handbook.sam_py_demo.get_book_points_sam3_refined_sam2_width import (
        run_capture_and_pca_offline_sam3_refined_sam2_width as recognizer,
    )
    from ffs_full_recognition_test import _intrinsics, recognize_once

    master = json.loads(master_path.read_text(encoding="utf-8"))
    with Sam3ServiceSession():
        for n in shots:
            shot = session / f"shot_{n:03d}"
            keep = shot / "recognition_booth"
            if (keep / "sam3_service_masks.npz").is_file() and not redo:
                print(f"{shot.name}: 認識済み")
                continue
            if keep.exists():
                keep.rename(shot / f"recognition_booth_old_{datetime.now():%Y%m%d_%H%M%S}")
            # 指定品目は全商品の割り当てに影響しない．必ず写っている 1-1-1-2 の先頭の商品にする
            order = json.loads((shot / "shot_info.json").read_text(encoding="utf-8"))["並び"]
            c = [o for o in order if o["ブース"] == CENTER][10]
            q = next(m for m in master if (m["book_name"], m["expiration date"]) == (c["型番"], c["有効期限"]))
            intr, scale = _intrinsics(shot)
            rec = recognize_once(recognizer, shot / "after_init_rgb.png", np.load(shot / "after_init_depth.npy"),
                                 q["book_name"], intr, scale, keep, keep_extra=True,
                                 query_expiration=q["expiration date"], query_spec_2=q.get("SPEC_2"))
            print(f"{shot.name}: {rec['status']} {rec['seconds']:.1f} 秒 {rec.get('error') or ''}")


def short(m: dict) -> str:
    return f"{m['display_name']} {m['book_name']} {m['expiration date']}"


def why_wrong(p: dict, g: dict) -> str:
    if p["book_name"] == g["book_name"]:
        return "期限だけ違う箱"
    return "型番が違う類似商品" if p["display_name"] == g["display_name"] else "別の商品"


def evaluate(session: Path, shots: list[int], ann: Path, master: list[dict], thr: float, out: Path | None = None) -> Path:
    from evaluate_annotation_match import iou, load_ground_truth
    gt_all = load_ground_truth(ann)
    out = out or session / f"booth_eval_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir()
    rows, per_image, lines = [], [], []
    for n in shots:
        name = f"shot_{n:03d}"
        shot, regions = session / name, gt_all[name]
        info = json.loads((shot / "shot_info.json").read_text(encoding="utf-8"))
        assert all(r["labeled"] for r in regions), f"{name}: 商品が未設定の領域があります"
        rd = shot / "recognition_booth"
        dbg = json.loads((rd / "multikey_match_debug.json").read_text(encoding="utf-8"))
        asg = dbg["all_assignments"]                                # マスタと同じ並び
        assert [a["book_name"] for a in asg] == [m["book_name"] for m in master], "照合に使ったマスタが違います"
        masks = np.load(rd / "sam3_service_masks.npz", allow_pickle=False)["masks"].astype(bool)
        text = {a["mask"]: a["text"] for a in dbg["per_mask"]}
        by_prod = {r["product_index"]: r for r in regions}
        res, owner, ious = {}, {}, {}
        for j, (m, a) in enumerate(zip(master, asg)):
            g, am = by_prod.get(j), a["assigned_mask"]
            hit, v = None, 0.0
            if am:
                mk = masks[int(am.split("_")[1]) - 1]
                vs = [iou(mk, r["mask"]) for r in regions]
                k = int(np.argmax(vs))
                v = vs[k]
                hit = regions[k] if v >= thr else None
                if hit is g and g is not None:
                    tf, why = ("対象外", "判定不可の箱（正しく割り当て）") if g["unreadable"] else ("T", "")
                elif hit is None:
                    tf, why = "F", f"正解の箱と重ならない（最大 IoU {v:.2f}、{regions[k]['display_name']}）"
                else:
                    tf, why = "F", f"{why_wrong(m, master[hit['product_index']])}を選んだ"
                    if g is None:
                        why += "（写っていない商品）"
            elif g is None:
                tf, why = "T(なし)", ""
            elif g["unreadable"]:
                tf, why = "対象外", "判定不可の箱（割り当てなし）"
            else:
                tf, why = "F", "写っているのに割り当てなし"
            res[j] = tf
            if am:
                owner[am] = (j, tf, g is None)
            rows.append({"shot": name, "配置": info["配置"], "撮影位置": info["撮影位置"], "ブース": m["bookshelf_ID"],
                         "商品名": m["display_name"], "型番": m["book_name"], "有効期限": m["expiration date"],
                         "写っているか": "判定不可" if g and g["unreadable"] else "写っている" if g else "写っていない",
                         "割り当てマスク": am or "", "IoU": round(v, 3) if am else "",
                         "選んだ箱": short(master[hit["product_index"]]) if hit else "", "結果": tf, "理由": why,
                         "合計点": round(sum(x or 0 for x in a["by_key"].values()), 1) if am else "",
                         "OCR": text.get(am, "") if am else ""})
        f_all = [j for j, t in res.items() if t == "F"]
        f_c = [j for j in f_all if master[j]["bookshelf_ID"] == CENTER]
        sec = None
        p = rd / "offline_recognition_result.json"
        if p.is_file():
            sec = json.loads(p.read_text(encoding="utf-8")).get("processing_seconds")
        per_image.append({"name": name, "pos": info["撮影位置"], "masks": len(masks), "gt": len(regions),
                          "f_all": len(f_all), "f_c": len(f_c), "sec": sec})
        draw(shot, masks, regions, owner, master, out / f"{name}.jpg", name)

    def rate(rs):
        c = Counter(r["結果"] for r in rs)
        seen = [r for r in rs if r["写っているか"] == "写っている"]
        t = sum(r["結果"] == "T" for r in seen)
        return (f"写っている箱 {t}/{len(seen)} ({100 * t / max(1, len(seen)):.1f}%)、"
                f"写っていない箱 {c['T(なし)']}/{sum(r['写っているか'] == '写っていない' for r in rs)}、対象外 {c['対象外']}")

    L = [f"試験フォルダ: {session.name}", f"IoU のしきい値: {thr}", "",
         "【画像ごと】 F の数（全 3 ブース / 1-1-1-2 の商品だけ）"]
    for p in per_image:
        L.append(f"  {p['name']} {p['pos']:2s} マスク {p['masks']} / 正解 {p['gt']}  F {p['f_all']} / {p['f_c']}"
                 f"  {'成功' if not p['f_all'] else '失敗'} / {'成功' if not p['f_c'] else '失敗'}"
                 + (f"  {p['sec']:.1f} 秒" if p["sec"] else ""))
    L += ["", f"成功した画像: 全 3 ブース {sum(not p['f_all'] for p in per_image)}/{len(per_image)}、"
              f"1-1-1-2 の商品だけ {sum(not p['f_c'] for p in per_image)}/{len(per_image)}", "",
          "【箱ごと】", f"  全 3 ブース: {rate(rows)}", f"  1-1-1-2 だけ: {rate([r for r in rows if r['ブース'] == CENTER])}",
          "", "【F の一覧】"]
    for r in rows:
        if r["結果"] == "F":
            L.append(f"  {r['shot']} [{r['ブース']}] {r['商品名']} {r['型番']} {r['有効期限']}（{r['写っているか']}）: {r['理由']}"
                     + (f" → {r['選んだ箱']}" if r["選んだ箱"] else "") + (f"  IoU {r['IoU']}" if r["IoU"] != "" else ""))
    text = "\n".join(L) + "\n"
    (out / "集計.txt").write_text(text, encoding="utf-8")
    with (out / "判定.csv").open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(text)
    return out


def draw(shot, masks, regions, owner, master, path, title) -> None:
    """緑 = T，赤 = F，紫 = 対象外（認識マスクの輪郭と，割り当てた商品名）．
    画像に写っていない商品を割り当てたときは，商品名の文字だけ青にする（輪郭は赤のまま）．白の細線 = 正解の輪郭．"""
    from PIL import Image, ImageDraw, ImageFont
    S = 2
    img = cv2.resize(cv2.imread(str(shot / "after_init_rgb.png")), None, fx=S, fy=S, interpolation=cv2.INTER_CUBIC)
    def cont(m):
        return cv2.findContours(cv2.resize(m.astype(np.uint8), None, fx=S, fy=S, interpolation=0), 0, 2)[0]
    for r in regions:
        cv2.drawContours(img, cont(r["mask"]), -1, (255, 255, 255), 1, cv2.LINE_AA)
    col = {"T": (0, 200, 0), "F": (0, 0, 255), "対象外": (200, 80, 160)}
    canvas = np.full((img.shape[0] + 560, img.shape[1], 3), 255, np.uint8)
    for am, (j, tf, _) in owner.items():
        cv2.drawContours(img, cont(masks[int(am.split("_")[1]) - 1]), -1, col[tf], 4 if tf == "F" else 2, cv2.LINE_AA)
    canvas[:img.shape[0]] = img
    pil = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    font = ImageFont.truetype("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", 24)
    last = -99
    items = sorted((float(np.nonzero(masks[int(am.split('_')[1]) - 1])[1].mean()) * S, am, j, tf, absent) for am, (j, tf, absent) in owner.items())
    for x, am, j, tf, absent in items:
        m = master[j]
        t = Image.new("RGB", (550, 66), "white")
        d = ImageDraw.Draw(t)
        c = (0, 70, 255) if absent else tuple(reversed(col[tf]))
        d.text((4, 0), f"{'× ' if tf == 'F' else ''}{m['display_name'][:30]}", font=font, fill=c)
        d.text((4, 30), f"{m['book_name']}  {m['expiration date']}  [{m['bookshelf_ID'][-1]}]", font=font, fill=c)
        x = max(int(x) - 33, last + 66)
        last = x
        pil.paste(t.rotate(90, expand=True), (min(x, canvas.shape[1] - 66), img.shape[0] + 5))
    ImageDraw.Draw(pil).text((10, 5), title, font=font, fill=(255, 255, 0))
    pil.save(path, quality=88)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--shots", required=True, help="対象の写真（例: 0-4 や 0,2,5-7）")
    ap.add_argument("--iou", type=float, default=0.6, help="正解とみなす IoU の下限（既定 0.6．決定事項の仮の値）")
    ap.add_argument("--eval-only", action="store_true", help="認識せず評価だけやり直す")
    ap.add_argument("--redo", action="store_true", help="認識済みでもやり直す")
    a = ap.parse_args()
    session, shots = a.session.resolve(), parse_shots(a.shots)
    master_path = session / "master_snapshot.json"
    if not a.eval_only:
        recognize(session, shots, master_path, a.redo)
    out = evaluate(session, shots, session / "annotations" / "instances_default.json",
                   json.loads(master_path.read_text(encoding="utf-8")), a.iou)
    print(f"出力: {out}")


if __name__ == "__main__":
    main()
