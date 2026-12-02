#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
キーを「番号+型タグ」で管理する設計(2026-10-29、先生の指示を受けてユーザーと合意、
カテーテル/書籍のmultikey統一に向けた将来方針)の試作スクリプト。

現状はまだ「とりあえず動かしてみる」段階の試作で、本番の
catheter/multikey_matcher.py は一切変更していない(安全のため別ファイルとして分離)。
スコア計算の中身(_key_score・_score_keys・_collect_mask_texts等)は本番の実装を
そのまま再利用し、「キーをどう定義するか」の層だけをこの新方式に差し替えている。

## 新しいキースキーマ

旧(カテーテル本番、決め打ち5キー):
    {"book_name": "INC-11814-146", "display_name": "AXS Vecta 46",
     "expiration date": "2028-09-22", "SPEC_1": "0.046 in", "SPEC_2": "146 cm", ...}

新(番号+型タグ、本スクリプトの方式):
    {
      "keys": [
        {"type": 0, "value": "INC-11814-146", "label": "REF"},
        {"type": 0, "value": "AXS Vecta 46",   "label": "display_name"},
        {"type": 2, "value": "2028-09-22",     "label": "expiration_date"},
        {"type": 1, "value": "0.046 in",       "label": "spec_1"},
        {"type": 1, "value": "146 cm",         "label": "spec_2"}
      ],
      "meta": {"LOT": "不明", "ISBN_number": "9784798068299",
               "bookshelf_ID": "1-1-1-1", "book_width": "22.2"}
    }

型タグ(ハイパーパラメータとして扱う。2026-10-29合意分は0・1、2は今回の試作で
カテーテルの使用期限キーを動かすために追加した拡張):
    0 = 文字列fuzzy評価   (fuzz.partial_ratio、REF・display_name・著者・版型など)
    1 = 数値評価          (値±単位の許容誤差比較。規格値・巻数など)
    2 = 日付評価          (date専用の数字抽出比較。使用期限など)

キー名(label)はスクリプトの照合ロジックには一切使わず、人間が結果を読むための
タグに過ぎない(合意事項どおり)。型は実行時の自動判定ではなく、JSON作成時に
人が明示的に設定する。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import catheter.multikey_matcher as mm  # noqa: E402

TYPE_STRING = 0
TYPE_NUMERIC = 1
TYPE_DATE = 2


# ===== 新スキーマの読み取り =====

def _keys_of_numbered(entry: dict) -> list[tuple[str, str, bool, bool]]:
    """新スキーマ(entry["keys"] = [{"type","value","label"}, ...])を、
    本番の_score_keysがそのまま使える (label, value, is_date, is_numeric) の
    タプル列へ変換する。_score_keysは長さ固定を前提にしていないので、
    本番コードを一切変更せずに流用できる。"""
    out: list[tuple[str, str, bool, bool]] = []
    for i, k in enumerate(entry.get("keys", [])):
        label = k.get("label") or f"key{i}"
        value = (k.get("value") or "").strip()
        type_tag = k.get("type", TYPE_STRING)
        is_date = type_tag == TYPE_DATE
        is_numeric = type_tag == TYPE_NUMERIC
        out.append((label, value, is_date, is_numeric))
    return out


# ===== 旧(カテーテル本番5キー)→新スキーマへの変換 =====

def convert_named_entry_to_numbered(entry: dict) -> dict:
    """master_catheter_0911.json等、現行の決め打ち5キー形式の1エントリを
    新スキーマへ変換する。一括テスト・移行例示用。"""
    keys = [
        {"type": TYPE_STRING, "value": entry.get("book_name", "") or "", "label": "REF"},
        {"type": TYPE_STRING, "value": entry.get("display_name", "") or "", "label": "display_name"},
        {"type": TYPE_DATE, "value": entry.get("expiration date", "") or "", "label": "expiration_date"},
        {"type": TYPE_NUMERIC, "value": entry.get("SPEC_1", "") or "", "label": "spec_1"},
        {"type": TYPE_NUMERIC, "value": entry.get("SPEC_2", "") or "", "label": "spec_2"},
    ]
    meta = {
        k: entry.get(k, "")
        for k in ("LOT", "ISBN_number", "bookshelf_ID", "book_width")
        if k in entry
    }
    return {"keys": keys, "meta": meta}


def convert_master_file(src_path: Path, dst_path: Path) -> list[dict]:
    src = json.loads(src_path.read_text(encoding="utf-8"))
    converted = [convert_named_entry_to_numbered(e) for e in src]
    dst_path.write_text(json.dumps(converted, ensure_ascii=False, indent=2), encoding="utf-8")
    return converted


# ===== 新スキーマでの照合(本番match_text_to_mask_mainの核を、キー数固定を外して再現) =====

def match_numbered(
    query_value: str,
    combined_texts: list[str],
    master_numbered: list[dict],
    *,
    threshold: float = 40.0,
) -> dict[str, Any]:
    """combined_texts(マスクごとの結合OCRテキスト、本番と同じ_collect_mask_textsの
    出力をそのまま渡す想定)と、新スキーマのmaster_numberedから、query_valueに
    対応するエントリがどのマスクに対応付くかを計算する。

    本番のmatch_text_to_mask_main を単純化したもの(今回の試作では
    save_all_assignments・しきい値足切り・confident判定等は省略し、
    「番号+型タグのキー定義でも本番と同じ素点計算・ハンガリー法割当が
    動くこと」の確認に絞っている)。
    """
    n_mask = len(combined_texts)
    n_master = len(master_numbered)
    keys_per_entry = [_keys_of_numbered(e) for e in master_numbered]
    max_keys = max((len(k) for k in keys_per_entry), default=0)

    per_key = np.zeros((n_mask, n_master, max_keys), dtype=np.float64)
    for i, combined in enumerate(combined_texts):
        for j, keys_of_entry in enumerate(keys_per_entry):
            scores = mm._score_keys(keys_of_entry, combined)
            per_key[i, j, : len(scores)] = scores

    S = per_key.sum(axis=2)  # raw_sum(現行の既定SCORE_COMBINE_METHODと同じ合算方式)

    if mm._HAS_SCIPY and n_mask and n_master:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(-S)
        assign = {int(j): int(i) for i, j in zip(rows, cols)}
    else:
        assign = {}

    target_j = next(
        (j for j, e in enumerate(master_numbered)
         if keys_per_entry[j] and mm._normalize(keys_per_entry[j][0][1]) == mm._normalize(query_value)),
        None,
    )
    result: dict[str, Any] = {"query": query_value, "target_j": target_j}
    if target_j is None:
        result["error"] = "query がmasterに見つかりません"
        return result

    sel_i = assign.get(target_j)
    if sel_i is None:
        result["assigned_mask"] = None
        return result

    labels = [k[0] for k in keys_per_entry[target_j]]
    raw_scores = per_key[sel_i, target_j, : len(labels)]
    result.update({
        "assigned_mask": sel_i + 1,
        "total_score": float(S[sel_i, target_j]),
        "by_key": dict(zip(labels, (float(s) for s in raw_scores))),
        "below_threshold": bool(S[sel_i, target_j] < threshold),
    })
    return result


# ===== 動作確認用デモ =====

def main() -> None:
    master_src = REPO_ROOT / "master_json" / "master_catheter_0911.json"
    master_dst = REPO_ROOT / "master_json" / "master_catheter_0911_numbered.json"
    converted = convert_master_file(master_src, master_dst)
    print(f"[1] 変換: {master_src.name} ({len(converted)}件) -> {master_dst.relative_to(REPO_ROOT)}")

    # 実撮影データで動作確認(reco/0911、これまでの検証と同じWallaby Avenir Coil System実例)。
    shot_dir = REPO_ROOT / "reco" / "0911" / "reco_result_20260911_172744_しきい値200判定" / \
        "work" / "9-1-Wallaby_Avenir_Coil_System-10CSW01515"
    ocr_json = shot_dir / "ocr_result.json"
    npz = shot_dir / "sam3_service_masks.npz"
    rgb = shot_dir / "after_init_rgb.png"
    if not (ocr_json.exists() and npz.exists() and rgb.exists()):
        print(f"[2] 実データが見つかりません({shot_dir})。スキップします。")
        return

    masks = np.load(npz)["masks"]
    combined, _boxes, _debug = mm._collect_mask_texts(ocr_json, masks, rgb)
    print(f"[2] 実データ読み込み: {shot_dir.name}  (マスク数={len(masks)})")

    query = "10CSW01515"
    result = match_numbered(query, combined, converted)
    print(f"[3] 新スキーマでの照合結果 (query={query!r}):")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
