"""認識試験（ブース前提）の 10 通りのマスタと、撮影 300 枚分の配置表を作る（12/26 版）。

作成: 2026-12-26（撮影配置案の確認チャット）。12/20 版（master_json/認識試験_ブース_20261220/）をもとにした。
      12/20 版は撮影済みの写真に対応するので、変えずに残す。set01〜10 の中身は 12/20 版とは別物。
元データ: ../master_catheter_all.json（1 行 = 1 箱）

方針（ユーザー指定）
- 箱そのものが傷んでいる TransForm・Target XL は使わない（倉庫では文字が読めないほど箱が傷つくことは考えにくいため）。
  Surpass Evolve は、文字がはがれた箇所を油性ペンで塗ってあり、ほかの箱と条件が違うため使わない。Coyote ES は REF が書かれていないため使わない → 43 箱
- 文字が小さく潰れて読めないだけの箱（CHIKAI・OPTIMA・Axium Prime）は外さない。
- 期限だけが違う箱も別の箱として扱う（期限まで当てられなければ誤り）。
- 中央のブース 1-1-1-2 に類似商品（同じ商品名の箱が 2 箱以上あるもの）をなるべく多く置く。
- 類似商品は現場と同じく必ずまとめて並べる。まとまりはブースの境目をまたいでよい。
  名前が違っても同じ系統の商品は 1 つのまとまりにする（FAMILY。CHIKAI と CHIKAI 10、Excelsior の 3 種など）。
- まとまりの中の並びは型番 → 有効期限の順に左から。この並びはどの配置でも変えない。
- マスタ 10 通り × 配置 10 回 = 100 配置。

この台本で決めたこと（Claude の案。変えるなら下の定数を直して再実行）
- 棚全体を「商品名のまとまり」の列とみなし、その中の連続した 20 箱を 1-1-1-2 にする。
  1-1-1-2 は 20 箱すべて類似商品。両端の 2 つのまとまりは、左右のブースへはみ出す（境目をまたぐ）。
  それ以外のまとまりは丸ごと 1 つのブースに入る。
- 1-1-1-1（左）と 1-1-1-3（右）には残りの 23 箱を 12 箱と 11 箱に分ける。はみ出した箱は中央との境目側に置く。
  まとまりの並びは固定なので、左へはみ出すのはまとまりの左側の箱、右へはみ出すのは右側の箱になる。
- 撮影ごとに、まとまりを並べる順番だけをくじ引きで変える（まとまりの中の並びは変えない）。
  境目をまたぐまとまりは、境目の位置から動かさない。
- 100 配置すべてを、並べ替えずに続けて 中央 → 左 → 右 の順に 1 枚ずつ撮る（中央 100・左 100・右 100、合計 300 枚）。
  中央の写真は、隣のブースを塗りつぶした「映り込みなし」の条件にも使う。
- 乱数の種は固定（SEED）。同じ台本を流せば同じ表ができる。

出力
- master_set01.json 〜 master_set10.json : 3 ブース分 43 箱のマスタ（bookshelf_ID にブースを入れる）
- 配置表.xlsx : マスタごとのシート（行 = 左からの位置、列 = 配置 1〜10）と撮影一覧
- 配置表.csv  : 1 行 = 1 枚の写真の 1 箱（照合・評価の自動化用）。同じ配置番号の写真は箱の並びが同じ
"""
from __future__ import annotations

import collections
import csv
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "master_catheter_all.json"
SEED = 20261226
N_SETS = 10
N_SHOTS = 10
SIDE_ARR = set(range(1, N_SHOTS + 1))   # 左と右からも撮る配置（全配置）
CENTER_N = 20
LEFT_N = 12          # 左のブースの箱数（右は残り。43 - 20 - 12 = 11）
EXCLUDE = {"TransForm", "Target XL", "Surpass Evolve", "Coyote ES"}
# 名前が違うが同じ系統の商品（同じまとまりに入れる）。キー = 商品名、値 = まとまりの名前
FAMILY = {
    "CHIKAI 10": "CHIKAI",
    "Excelsior SL-10": "Excelsior",
    "Excelsior XT-17": "Excelsior",
    "Excelsior XT-27": "Excelsior",
    "AXS Vecta 46 DAC": "AXS Vecta 46",
}
BOOTHS = ("1-1-1-1", "1-1-1-2", "1-1-1-3")   # 左, 中央, 右


# 配置表のセルに収まるよう、長い商品名だけ短くする（マスタの中身は変えない）
SHORT = {
    "Pipeline Flex Embolization Device with Shield Technology": "Pipeline Flex",
    "Riptide Large Bore Aspiration Tubing": "Riptide",
    "Esperance Distal Access Catheter": "Esperance",
    "Wallaby Avenir Coil System": "Wallaby",
}


# 配置表の色（薄い色, 濃い色）。商品のまとまり（family）が変わるたびに薄い・濃いを切り替える。
# 類似商品は同じ濃さのまま。ブースの境目をまたぐまとまりも、濃さは変えない（色はブースの色になる）。
FILL = {BOOTHS[0]: ("FFFFFF", "D9D9D9"), BOOTHS[1]: ("FFF2CC", "FFD966"), BOOTHS[2]: ("DDEBF7", "9BC2E6")}
COLOR_NOTE = ("色: 白・灰色 = 1-1-1-1（左）、黄色 = 1-1-1-2（中央）、水色 = 1-1-1-3（右）。"
              "商品が変わるところで薄い・濃いを切り替える（類似商品は同じ濃さ）")


def shades(names: list[str]) -> list[int]:
    """左から順の商品名 → 0（薄い）/ 1（濃い）。"""
    out: list[int] = []
    for k, n in enumerate(names):
        same = k > 0 and FAMILY.get(n, n) == FAMILY.get(names[k - 1], names[k - 1])
        out.append(0 if k == 0 else out[-1] if same else 1 - out[-1])
    return out


def label(r: dict) -> str:
    return f'{r["display_name"]} / {r["book_name"]} / {r["expiration date"]}'


def family(r: dict) -> str:
    return FAMILY.get(r["display_name"], r["display_name"])


def fixed_key(r: dict):
    """まとまりの中の並び順: 型番 → 有効期限。"""
    return (r["book_name"], r["expiration date"])


def plan_one(similar: dict[str, list[int]], counts: collections.Counter, rng: random.Random):
    """1 通りのマスタの中央の作りを決める。

    返り値: (左端のまとまり名, 中央に入る左端の箱, 左へはみ出す箱,
             中央の内側に丸ごと入るまとまり名の一覧,
             右端のまとまり名, 中央に入る右端の箱, 右へはみ出す箱)
    """
    names = list(similar)
    for _ in range(1000):
        le, ri = rng.sample(names, 2)
        kl = rng.randint(1, len(similar[le]) - 1)
        kr = rng.randint(1, len(similar[ri]) - 1)
        need = CENTER_N - kl - kr
        rest = [n for n in names if n not in (le, ri)]
        rng.shuffle(rest)
        inner, tot = [], 0
        for n in rest:
            if tot + len(similar[n]) <= need:
                inner.append(n)
                tot += len(similar[n])
        if tot != need:
            continue
        # まとまりの中の並びは固定。左端のまとまりは右側 kl 箱が中央、左側が左ブースへはみ出す。
        # 右端のまとまりは左側 kr 箱が中央、右側が右ブースへはみ出す。
        g = similar[le]
        lo, lc = g[:len(g) - kl], g[len(g) - kl:]
        g = similar[ri]
        rc, ro = g[:kr], g[kr:]
        return le, lc, lo, inner, ri, rc, ro
    raise RuntimeError("中央 20 箱の組を作れなかった")


def side_split(units: list[list[int]], n_left: int, rng: random.Random):
    """まとまり（と 1 箱だけの商品）を左右に分ける。左が n_left 箱になる分け方をくじ引きで探す。"""
    for _ in range(5000):
        u = units[:]
        rng.shuffle(u)
        left, right, tot = [], [], 0
        for x in u:
            if tot + len(x) <= n_left and (rng.random() < 0.5 or tot + len(x) == n_left):
                left.append(x)
                tot += len(x)
            else:
                right.append(x)
        if tot == n_left:
            return left, right
    raise RuntimeError("左右のブースに分けられなかった")


def choose_plans(similar, singles, rng):
    """10 通りのマスタを作る。類似商品の各箱が中央に入る回数がなるべく揃う組を探す。"""
    boxes = [i for g in similar.values() for i in g]
    best, best_cost = None, None
    for _ in range(3000):
        counts = collections.Counter()
        plans = []
        for _s in range(N_SETS):
            p = plan_one(similar, counts, rng)
            le, lc, lo, inner, ri, rc, ro = p
            counts.update(lc + rc + [i for n in inner for i in similar[n]])
            plans.append(p)
        cost = (max(counts[i] for i in boxes) - min(counts[i] for i in boxes)) * 100
        cost += sum((counts[i] - CENTER_N * N_SETS / len(boxes)) ** 2 for i in boxes)
        # 境目をまたぐまとまりが同じ商品に偏らないように
        cost += sum(v * v for v in collections.Counter(n for p in plans for n in (p[0], p[4])).values())
        if best_cost is None or cost < best_cost:
            best, best_cost = plans, cost
    return best


def main() -> None:
    rng = random.Random(SEED)
    rows = [r for r in json.loads(SRC.read_text(encoding="utf-8")) if r["display_name"] not in EXCLUDE]
    assert len({label(r) for r in rows}) == len(rows), "同じ型番・期限の行が重複している"
    by_name = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by_name[family(r)].append(i)
    for v in by_name.values():
        v.sort(key=lambda i: fixed_key(rows[i]))
    similar = {k: v for k, v in by_name.items() if len(v) >= 2}
    singles = [i for k, v in by_name.items() if len(v) == 1 for i in v]
    right_n = len(rows) - CENTER_N - LEFT_N
    print(f"使う箱 {len(rows)}、類似商品 {len(similar)} 種 {sum(map(len, similar.values()))} 箱、1 箱だけの商品 {len(singles)} 箱")

    plans = choose_plans(similar, singles, rng)

    csv_rows, sheets, shot_list, centers = [], [], [], []
    shot_no = 0
    for s, (le, lc, lo, inner, ri, rc, ro) in enumerate(plans, start=1):
        # 左右のブース: はみ出した箱を除いた残りを、まとまりごとに左右へ分ける
        used = set(lc + lo + rc + ro + [i for n in inner for i in similar[n]])
        units = [similar[n] for n in similar if n not in inner and n not in (le, ri)] + [[i] for i in singles]
        assert sum(map(len, units)) + len(used) == len(rows)
        left_units, right_units = side_split(units, LEFT_N - len(lo), rng)
        assert sum(map(len, right_units)) + len(ro) == right_n

        center = lc + [i for n in inner for i in similar[n]] + rc
        centers.append(sorted(center))
        booth_of = {i: BOOTHS[1] for i in center}
        booth_of.update({i: BOOTHS[0] for i in lo + [i for u in left_units for i in u]})
        booth_of.update({i: BOOTHS[2] for i in ro + [i for u in right_units for i in u]})
        assert len(booth_of) == len(rows)

        master = []
        for b in BOOTHS:
            for i in sorted((i for i in booth_of if booth_of[i] == b), key=lambda i: label(rows[i])):
                master.append({**rows[i], "bookshelf_ID": b})
        (HERE / f"master_set{s:02d}.json").write_text(
            json.dumps(master, ensure_ascii=False, indent=4) + "\n", encoding="utf-8")

        # 撮影位置: どの配置も「中央」から撮る。SIDE_ARR の配置は続けて「左」「右」からも撮る。
        positions = [("中央", "左", "右") if k + 1 in SIDE_ARR else ("中央",) for k in range(N_SHOTS)]

        def shuffled(x):
            x = x[:]
            rng.shuffle(x)
            return x

        columns = []
        for k in range(N_SHOTS):
            # まとまりの順番だけくじ引き。まとまりの中は型番 → 期限の固定順のまま。
            # 左: [ほかのまとまり] + [左へはみ出した箱]（中央との境目側）
            left_order = [i for u in shuffled(left_units) for i in u] + lo
            # 中央: [左端のまとまりの残り] + [内側のまとまり] + [右端のまとまりの頭]
            center_order = lc + [i for n in shuffled(inner) for i in similar[n]] + rc
            # 右: [右へはみ出した箱]（中央との境目側） + [ほかのまとまり]
            right_order = ro + [i for u in shuffled(right_units) for i in u]
            order = ([(BOOTHS[0], i) for i in left_order] + [(BOOTHS[1], i) for i in center_order]
                     + [(BOOTHS[2], i) for i in right_order])
            assert [b for b, _ in order] == [BOOTHS[0]] * LEFT_N + [BOOTHS[1]] * CENTER_N + [BOOTHS[2]] * right_n
            columns.append(order)
            width_center = sum(float(rows[i]["book_width"]) for b, i in order if b == BOOTHS[1])
            arr_no = (s - 1) * N_SHOTS + k + 1          # 通しの配置番号 1〜100
            for where in positions[k]:
                shot_no += 1
                shot_list.append({"撮影番号": shot_no, "配置番号": arr_no, "マスタ": f"set{s:02d}", "配置": k + 1,
                                  "撮影位置": where, "中央ブースの幅_mm": round(width_center, 1)})
                for pos, (b, i) in enumerate(order, start=1):
                    r = rows[i]
                    csv_rows.append({"撮影番号": shot_no, "配置番号": arr_no, "マスタ": f"set{s:02d}", "配置": k + 1,
                                     "撮影位置": where, "左からの位置": pos, "ブース": b,
                                     "商品名": r["display_name"], "型番": r["book_name"],
                                     "有効期限": r["expiration date"], "類似商品": family(r) in similar})
        sheets.append((f"set{s:02d}", columns, positions))

    with (HERE / "配置表.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        w.writeheader()
        w.writerows(csv_rows)

    write_xlsx(rows, similar, sheets, shot_list, centers)
    report(rows, similar, centers, shot_list)


def write_xlsx(rows, similar, sheets, shot_list, centers) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
    from openpyxl.utils import get_column_letter

    thin = Side(style="thin", color="999999")
    wb = Workbook()
    ws = wb.active
    ws.title = "撮影一覧"
    head = list(shot_list[0])
    ws.append(head)
    for d in shot_list:
        ws.append([d[h] for h in head])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, wdt in zip("ABCDEF", (10, 10, 8, 6, 10, 18)):
        ws.column_dimensions[col].width = wdt

    for name, columns, positions in sheets:
        ws = wb.create_sheet(name)
        ws.append(["左からの位置", "ブース"] + [f"配置{k + 1}（{'・'.join(p)}）" for k, p in enumerate(positions)])
        n = len(columns[0])
        dark = [shades([rows[i]["display_name"] for _, i in order]) for order in columns]
        for pos in range(n):
            b = columns[0][pos][0]
            line = [pos + 1, b]
            for order in columns:
                bb, i = order[pos]
                assert bb == b
                r = rows[i]
                mark = "★" if family(r) in similar else ""
                line.append(f'{mark}{SHORT.get(r["display_name"], r["display_name"])}\n{r["book_name"]}  {r["expiration date"]}')
            ws.append(line)
            for c in ws[ws.max_row]:
                d = dark[c.column - 3][pos] if c.column >= 3 else 0
                c.fill = PatternFill("solid", fgColor=FILL[b][d])
                c.alignment = Alignment(wrap_text=True, vertical="center")
                c.border = Border(top=thin, bottom=thin, left=thin, right=thin)
                c.font = Font(size=9)
            ws.row_dimensions[ws.max_row].height = 26
        for c in ws[1]:
            c.font = Font(bold=True, size=9)
            c.alignment = Alignment(wrap_text=True)
        ws.column_dimensions["A"].width = 6
        ws.column_dimensions["B"].width = 9
        for k in range(len(columns)):
            ws.column_dimensions[get_column_letter(k + 3)].width = 24
        ws.freeze_panes = "C2"
        ws.page_setup.orientation = "landscape"
        ws.page_setup.fitToWidth = 1
        ws.sheet_properties.pageSetUpPr.fitToPage = True
        ws.page_setup.fitToHeight = 0

    # 箱ごとの中央ブース登場回数
    ws = wb.create_sheet("箱ごとの回数")
    ws.append(["商品名", "型番", "有効期限", "類似商品", "1-1-1-2 に入る回数（10 通り中）"])
    cnt = collections.Counter(i for c in centers for i in c)
    for i, r in sorted(enumerate(rows), key=lambda t: label(t[1])):
        ws.append([r["display_name"], r["book_name"], r["expiration date"],
                   "○" if family(r) in similar else "", cnt[i]])
    for col, wdt in zip("ABCDE", (34, 18, 12, 9, 28)):
        ws.column_dimensions[col].width = wdt

    ws = wb.create_sheet("説明")
    for line in (__doc__ or "").strip().splitlines():
        ws.append([line])
    ws.append([""])
    ws.append(["★ = 類似商品（同じまとまりの箱が 2 箱以上ある。まとまりの決め方は FAMILY）"])
    ws.append([COLOR_NOTE])
    ws.column_dimensions["A"].width = 110
    wb.save(HERE / "配置表.xlsx")


def report(rows, similar, centers, shot_list) -> None:
    cnt = collections.Counter(i for c in centers for i in c)
    sim_boxes = [i for g in similar.values() for i in g]
    print(f"中央ブースへの登場回数（類似商品 {len(sim_boxes)} 箱）:", dict(sorted(collections.Counter(cnt[i] for i in sim_boxes).items())), "回:箱数")
    for s, c in enumerate(centers, start=1):
        g = collections.Counter(family(rows[i]) for i in c)
        w = sum(float(rows[i]["book_width"]) for i in c)
        print(f"  set{s:02d}: 中央 {len(c)} 箱 幅 {w:.0f} mm  " + ", ".join(f"{k} {v}" for k, v in sorted(g.items())))
    print("撮影位置:", dict(collections.Counter(d["撮影位置"] for d in shot_list)))


if __name__ == "__main__":
    main()
