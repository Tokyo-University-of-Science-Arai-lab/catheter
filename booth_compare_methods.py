"""booth_recognition_test.py の認識結果から，提案手法・without MFS・without OOM・先行研究の 4 方式を比べる．

2026-12-20 作成（実験方法チャット）．マスクと OCR は 4 方式で共通にし，保存済みの点数表（full_score_matrix）から
割り当てだけを計算し直す（実験データ/照合方式比較_20261205/ablation.py と同じやり方．足切り 40 点も同じ）．
  MFS なし = 型番の点数だけを使う / OOM なし = 商品ごとに点数が最大のマスクを選択する（重複を許す）
1 商品 = マスタの 1 行．割り当てたマスクが，その箱の正解領域と IoU しきい値以上で重なれば T．

  --fallback: 一対一対応付けで割り当てが無かった商品に，点数が最大のマスクを割り当てる（旧評価の条件）．
              付けないと割り当てなしのまま（写っていない商品には対応付けない，という決定に合わせた条件）．
使い方: python booth_compare_methods.py captures/recognition_shots/<フォルダ> --shots 0-4
出力:   <フォルダ>/booth_compare_<日時>/ 比較.txt，比較.csv，IoU.csv
"""
import argparse, csv, json
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from booth_recognition_test import CENTER, parse_shots
from evaluate_annotation_match import iou, load_ground_truth

KEYS = ["ref", "display_name", "date", "spec_1", "spec_2"]
METHODS = {"提案手法": (KEYS, True), "without MFS": (["ref"], True),
           "without OOM": (KEYS, False), "先行研究": (["ref"], False)}
TH = 40.0


def assign(P, keys, one_to_one, fallback):
    S = P[:, :, [KEYS.index(k) for k in keys]].sum(axis=2)
    if not one_to_one:
        return {j: int(S[:, j].argmax()) for j in range(S.shape[1]) if S[:, j].max() >= TH}
    r, c = linear_sum_assignment(-S)
    pre = {int(j): int(i) for i, j in zip(r, c)}
    out = {j: i for j, i in pre.items() if S[i, j] >= TH}
    if fallback:
        out.update({j: int(S[:, j].argmax()) for j in range(S.shape[1]) if j not in pre and S[:, j].max() >= TH})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session", type=Path)
    ap.add_argument("--shots", required=True)
    ap.add_argument("--iou", type=float, default=0.6)
    ap.add_argument("--fallback", action="store_true")
    a = ap.parse_args()
    ses = a.session.resolve()
    master = json.loads((ses / "master_snapshot.json").read_text(encoding="utf-8"))
    gt = load_ground_truth(ses / "annotations" / "instances_default.json")
    rows, ious = [], []
    for n in parse_shots(a.shots):
        name = f"shot_{n:03d}"
        rd = ses / name / "recognition_booth"
        d = json.loads((rd / "multikey_match_debug.json").read_text(encoding="utf-8"))
        pos = json.loads((ses / name / "shot_info.json").read_text(encoding="utf-8"))["撮影位置"]
        fsm = d["full_score_matrix"]
        assert [e["book_name"] for e in fsm] == [m["book_name"] for m in master]
        mn = [f"mask_{i + 1}" for i in range(len(d["per_mask"]))]
        P = np.array([[[e["by_mask"][m]["by_key"][k] or 0.0 for k in KEYS] for e in fsm] for m in mn])
        # 再現確認: 提案手法の割り当てが，認識プログラム自身の結果と一致すること
        mine = {j: mn[i] for j, i in assign(P, KEYS, True, False).items()}
        prod = {j: x["assigned_mask"] for j, x in enumerate(d["all_assignments"]) if x["assigned_mask"]}
        same = mine == prod
        print(f"{name}: 認識プログラムの割り当てと{'一致' if same else '不一致 ' + str([(j, mine.get(j), prod.get(j)) for j in set(mine) | set(prod) if mine.get(j) != prod.get(j)])}")
        masks = np.load(rd / "sam3_service_masks.npz")["masks"].astype(bool)
        regs = gt[name]
        V = np.array([[iou(m, r["mask"]) for r in regs] for m in masks])
        for g, r in enumerate(regs):
            o = np.delete(V[int(V[:, g].argmax())], g)
            ious.append({"shot": name, "撮影位置": pos, "ブース": master[r["product_index"]]["bookshelf_ID"],
                         "商品名": r["display_name"], "型番": master[r["product_index"]]["book_name"],
                         "有効期限": master[r["product_index"]]["expiration date"], "判定不可": r["unreadable"],
                         "正解の箱との IoU": round(float(V[:, g].max()), 3), "ほかの箱との最大 IoU": round(float(o.max()), 3)})
        by = {r["product_index"]: g for g, r in enumerate(regs)}
        for meth, (keys, oom) in METHODS.items():
            A = assign(P, keys, oom, a.fallback)
            for j, m in enumerate(master):
                g, i = by.get(j), A.get(j)
                ok = i is not None and g is not None and int(V[i].argmax()) == g and V[i, g] >= a.iou
                if g is None:
                    res = "T(なし)" if i is None else "F(写っていない)"
                elif regs[g]["unreadable"]:
                    res = "対象外" if ok or i is None else "F"
                else:
                    res = "T" if ok else "F"
                rows.append({"方式": meth, "shot": name, "撮影位置": pos, "ブース": m["bookshelf_ID"], "商品名": m["display_name"],
                             "型番": m["book_name"], "有効期限": m["expiration date"], "割り当てマスク": mn[i] if i is not None else "", "結果": res})
    out = ses / f"booth_compare_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir()
    shots = sorted({r["shot"] for r in rows})
    L = [f"{ses.name}  {shots[0]}〜{shots[-1]}  IoU {a.iou}  割り当てなしの補充: {'あり' if a.fallback else 'なし'}"]
    for title, f in (("1-1-1-2 の商品", lambda r: r["ブース"] == CENTER), ("全 3 ブースの商品", lambda r: True)):
        L += ["", f"【{title}】"]
        for meth in METHODS:
            R = [r for r in rows if r["方式"] == meth and f(r)]
            per = [f"{sum(r['結果'] == 'T' for r in R if r['shot'] == s)}/{sum(r['結果'] in 'TF' for r in R if r['shot'] == s)}" for s in shots]
            t, c = sum(r["結果"] == "T" for r in R), sum(r["結果"] in "TF" for r in R)
            bad = {r["shot"] for r in R if r["結果"].startswith("F")}
            no = sum(r["結果"] == "F(写っていない)" for r in R)
            nt = no + sum(r["結果"] == "T(なし)" for r in R)
            L.append(f"  {meth:12s} 写っている箱 {t}/{c} ({100 * t / c:.1f}%)  各画像 {' '.join(per)}  写っていない商品に割り当て {no}/{nt}  成功した画像 {len(shots) - len(bad)}/{len(shots)}")
    L += ["", "【マスクと正解の箱の IoU】（判定不可も含む）"]
    for title, f in (("1-1-1-2・全画像", lambda r: r["ブース"] == CENTER), ("1-1-1-2・中央の画像", lambda r: r["ブース"] == CENTER and r["撮影位置"] == "中央"), ("全 3 ブース", lambda r: True)):
        R = [r for r in ious if f(r)]
        v, o = np.array([r["正解の箱との IoU"] for r in R]), np.array([r["ほかの箱との最大 IoU"] for r in R])
        w = R[int(v.argmin())]
        L.append(f"  {title}: {len(v)} 箱  平均 {v.mean():.3f}  中央値 {np.median(v):.3f}  最小 {v.min():.3f}（{w['shot']} {w['商品名']} {w['型番']}）"
                 f"  最大 {v.max():.3f}  0.7/0.8/0.9 以上 {(v >= .7).sum()}/{(v >= .8).sum()}/{(v >= .9).sum()}  ほかの箱との最大 {o.max():.3f}")
    for s in shots:
        v = np.array([r["正解の箱との IoU"] for r in ious if r["shot"] == s and r["ブース"] == CENTER])
        L.append(f"    {s} 1-1-1-2: 平均 {v.mean():.3f}  最小 {v.min():.3f}  最大 {v.max():.3f}")
    (out / "比較.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
    for nm, R in (("比較.csv", rows), ("IoU.csv", ious)):
        with (out / nm).open("w", newline="", encoding="utf-8-sig") as fp:
            w = csv.DictWriter(fp, fieldnames=list(R[0])); w.writeheader(); w.writerows(R)
    print("\n".join(L)); print("出力:", out)


if __name__ == "__main__":
    main()
