"""箱の GS1 バーコードをカメラで読み，中身（GTIN・有効期限・ロット等）を表示・保存する．

目的（2026-12-03）: カテーテル箱のバーコードからどこまで情報が取れるか，
また GTIN から公的データベースで規格（寸法・単位）まで引けるかを確かめる下調べ．

使い方（リポジトリ直下から）:
  python scan_gs1_barcode.py
  - カメラは USB ウェブカメラ（Logicool C920 等，ピント調節できる）があればそれを使い，
    無ければ RealSense（ピント固定）を使う．
  - ウィンドウに映像が出る．箱のバーコードをカメラにかざす．
  - 読めたコードは画面に枠と文字で表示され，端末にも GS1 の各項目を表示する．
  - 1 つの箱のコードは面ごとに分かれて印刷されていることが多いので，「箱」単位でまとめて保存する．
    読めた新しいコードは自動で，いまの箱に追加して保存し，「ピッ」と鳴らす（画像も保存）．
    ただし，前の箱で保存済みのコードは自動では追加しない（n を押した直後に前の箱の
    コードが映ったままでも混ざらないように）．同じロットの別の箱などで追加したいときは s．
    s キー: いま読めているコードを強制的に追加して保存．コードが読めていなければ画像だけ
            保存する（商品名の面の記録用）．
    箱の切り替え: いまの箱と違う GTIN のコードが読めたら自動で次の箱に切り替わる．
      GTIN を含まないコード（期限・ロットだけのバーコード等）は，いまの箱に追加する．
    n キー: 手動で次の箱へ（同じ GTIN の別の箱＝ロット違い等のときだけ使う）
  - [ / ] キー: ピントを近く / 遠くへ（手動ピントに切り替わる．ウェブカメラのみ）
  - a キー: オートフォーカスに戻す（ウェブカメラのみ）
  - q キー: 終了
  保存先: captures/gs1_scan/<日時>/scans.csv（1 箱 1 行の表．Excel で開ける．まずこれを見る），
          scans.json（全情報．プログラム用），
          box_<箱番号>_<連番>.png（s を押した瞬間の画像）

読めるコードの種類:
  - pyzbar: 1 次元バーコード（GS1-128 など）
  - zxingcpp（入っていれば）: GS1 DataMatrix などの 2 次元コードも読める
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import tempfile
import wave
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs
from pyzbar import pyzbar

try:
    import zxingcpp  # type: ignore
except ImportError:  # 2 次元コード（DataMatrix）は読めないが 1 次元は読める
    zxingcpp = None

GS = "\x1d"  # GS1 の区切り文字（可変長項目の終わり）
WINDOW = "GS1 scan"
WINDOW_INIT_SIZE = (800, 450)  # 起動時のウィンドウの大きさ（幅, 高さ）．マウスで変更できる
FOCUS_STEP = 5  # [ ] キー 1 回で変えるピントの量（C920 は 0〜250，大きいほど近く）
WEBCAM_NAME_KEYS = ("C920", "Webcam", "WebCam")  # ウェブカメラを名前で探す（RealSense は除く）

# よく使う GS1 アプリケーション識別子（AI）: (名前, 固定長 or None=可変長)
AI_TABLE = {
    "00": ("SSCC", 18),
    "01": ("GTIN（商品コード）", 14),
    "02": ("内容物の GTIN", 14),
    "10": ("ロット番号", None),
    "11": ("製造日 YYMMDD", 6),
    "17": ("有効期限 YYMMDD", 6),
    "21": ("シリアル番号", None),
    "30": ("数量", None),
    "240": ("追加の製品 ID", None),
}


def parse_gs1(text: str) -> list[tuple[str, str, str]]:
    """GS1 の連結文字列を (AI, 名前, 値) に分解する．分からない AI に当たったら残りをまとめて返す．"""
    s = text.strip()
    for prefix in ("]C1", "]d2", "]Q3", "]e0"):  # シンボル識別子が付く場合
        if s.startswith(prefix):
            s = s[len(prefix):]
    s = re.sub(r"\(\s*(\d{2,4})\s*\)", lambda m: GS + m.group(1), s).lstrip(GS)  # "(01)…" 表記にも対応
    out = []
    while s:
        if s.startswith(GS):
            s = s[1:]
            continue
        ai = next((a for a in sorted(AI_TABLE, key=len, reverse=True) if s.startswith(a)), None)
        if ai is None:
            out.append(("?", "解釈できない残り", s))
            break
        name, length = AI_TABLE[ai]
        s = s[len(ai):]
        if length is not None:
            value, s = s[:length], s[length:]
        else:
            end = s.find(GS)
            value, s = (s, "") if end < 0 else (s[:end], s[end + 1:])
        if ai in ("11", "17") and len(value) == 6 and value.isdigit():
            value = f"20{value[:2]}-{value[2:4]}-{value[4:]}" + ("（日=00 は月末）" if value[4:] == "00" else "")
        out.append((ai, name, value))
    return out


def decode(gray: np.ndarray) -> list[dict]:
    found: dict[str, dict] = {}
    for r in pyzbar.decode(gray):
        text = r.data.decode("latin-1")
        x, y, w, h = r.rect
        found[text] = {"type": r.type, "text": text, "box": [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]}
    if zxingcpp is not None:
        for r in zxingcpp.read_barcodes(gray):
            p = r.position
            found[r.text] = {"type": str(r.format), "text": r.text,
                             "box": [[p.top_left.x, p.top_left.y], [p.top_right.x, p.top_right.y],
                                     [p.bottom_right.x, p.bottom_right.y], [p.bottom_left.x, p.bottom_left.y]]}
    return list(found.values())


def _find_webcam() -> str | None:
    """v4l2-ctl の一覧から，RealSense 以外のウェブカメラの最初の /dev/video を返す．"""
    try:
        listing = subprocess.run(["v4l2-ctl", "--list-devices"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        return None
    name = None
    for line in listing.splitlines():
        if line and not line.startswith(("\t", " ")):
            name = line
        elif name and "RealSense" not in name and any(k in name for k in WEBCAM_NAME_KEYS):
            dev = line.strip()
            if dev.startswith("/dev/video") and _v4l2(dev, "--list-ctrls"):  # 映像を出すノードだけ
                return dev
    return None


def _v4l2(dev: str, *args: str) -> str:
    return subprocess.run(["v4l2-ctl", "-d", dev, *args], capture_output=True, text=True).stdout


class WebCam:
    """ピント調節できる USB ウェブカメラ（V4L2）．ピントは v4l2-ctl で操作する．"""

    def __init__(self, dev: str):
        self.dev = dev
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        if not self.cap.isOpened():
            raise RuntimeError(f"ウェブカメラを開けません: {dev}")
        self.focus = 0
        self.auto = True
        self.set_auto()

    def read(self):
        ok, img = self.cap.read()
        return img if ok else None

    def set_auto(self):
        _v4l2(self.dev, "-c", "focus_automatic_continuous=1")
        self.auto = True

    def step_focus(self, delta: int):
        if self.auto:  # 手動に切り替えるときは，いまのピント位置から始める
            out = _v4l2(self.dev, "-C", "focus_absolute")
            m = re.search(r"(\d+)", out)
            self.focus = int(m.group(1)) if m else self.focus
            _v4l2(self.dev, "-c", "focus_automatic_continuous=0")
            self.auto = False
        self.focus = int(np.clip(self.focus + delta, 0, 250))
        _v4l2(self.dev, "-c", f"focus_absolute={self.focus}")

    def status(self) -> str:
        return "focus: auto" if self.auto else f"focus: {self.focus} (manual)"

    def close(self):
        self.cap.release()


class RealSenseCam:
    """RealSense のカラーカメラ（ピント固定）．"""

    def __init__(self):
        self.pipeline = rs.pipeline()
        config = rs.config()
        config.enable_stream(rs.stream.color, 1920, 1080, rs.format.bgr8, 30)
        self.pipeline.start(config)

    def read(self):
        frame = self.pipeline.wait_for_frames().get_color_frame()
        return np.asanyarray(frame.get_data()) if frame else None

    def set_auto(self):
        pass

    def step_focus(self, delta: int):
        print("（RealSense はピント固定なので調節できません）")

    def status(self) -> str:
        return "focus: fixed (RealSense)"

    def close(self):
        self.pipeline.stop()


TABLE_COLUMNS = ["箱", "GTIN(01)", "有効期限(17)", "製造日(11)", "ロット(10)", "シリアル(21)",
                 "その他のGS1項目", "GS1以外のコード", "画像"]


def export_table(boxes: list[dict], out_dir: Path) -> Path:
    """scans.json を人が読みやすい 1 箱 1 行の表（scans.csv，Excel で開ける）にする．"""
    rows = []
    for b in boxes:
        row = {k: "" for k in TABLE_COLUMNS}
        row["箱"] = b["box"]
        other, non_gs1 = [], []
        for c in b["codes"]:
            items = c["gs1"]
            if not items or items[0]["ai"] == "?":
                non_gs1.append(f"{c['type']}: {c['text']}")
                continue
            for it in items:
                col = {"01": "GTIN(01)", "17": "有効期限(17)", "11": "製造日(11)",
                       "10": "ロット(10)", "21": "シリアル(21)"}.get(it["ai"])
                if col:
                    if row[col] and row[col] != it["value"]:  # 同じ箱で値が食い違う場合は併記
                        row[col] += f" / {it['value']}"
                    elif not row[col]:
                        row[col] = it["value"]
                else:
                    other.append(f"({it['ai']}){it['name']}: {it['value']}")
        row["その他のGS1項目"] = "; ".join(other)
        row["GS1以外のコード"] = "; ".join(non_gs1)
        row["画像"] = " ".join(b["images"])
        rows.append(row)
    path = out_dir / "scans.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=TABLE_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return path


def _gtins(codes: list[dict]) -> set[str]:
    """コード一覧に含まれる GTIN（AI 01）の集合．GTIN を含まないコード（期限・ロットだけ等）は無視．"""
    out = set()
    for c in codes:
        for ai, _, value in parse_gs1(c["text"]):
            if ai == "01":
                out.add(value)
    return out


def _make_beep() -> Path:
    """短い電子音（2kHz・0.08 秒）の wav を一時ファイルに作る．"""
    rate, sec, freq = 44100, 0.08, 2000
    t = np.arange(int(rate * sec)) / rate
    tone = (np.sin(2 * np.pi * freq * t) * np.minimum(1, (sec - t) / 0.01) * 0.5 * 32767).astype(np.int16)
    path = Path(tempfile.gettempdir()) / "scan_gs1_beep.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(tone.tobytes())
    return path


def beep(path: Path) -> None:
    """鳴らす（待たない）．paplay → pw-play → aplay の順に試し，無ければ端末のベル．"""
    for player in ("paplay", "pw-play", "aplay"):
        try:
            subprocess.Popen([player, str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
        except FileNotFoundError:
            continue
    print("\a", end="", flush=True)


def main() -> None:
    out_dir = Path("captures/gs1_scan") / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"保存先: {out_dir}")
    print("2 次元コード（DataMatrix）: " + ("読める（zxingcpp あり）" if zxingcpp else "読めない（zxingcpp 未導入，1 次元のみ）"))

    webcam = _find_webcam()
    cam = WebCam(webcam) if webcam else RealSenseCam()
    print(f"カメラ: {'ウェブカメラ ' + webcam if webcam else 'RealSense（ピント固定）'}")
    boxes: list[dict] = [{"box": 1, "images": [], "codes": []}]
    beep_wav = _make_beep()

    def save_json():
        (out_dir / "scans.json").write_text(json.dumps(boxes, ensure_ascii=False, indent=2), encoding="utf-8")
        export_table(boxes, out_dir)

    def add_to_box(box: dict, new_codes: list[dict], img: np.ndarray) -> str:
        name = f"box_{box['box']:02d}_{len(box['images']) + 1}.png"
        cv2.imwrite(str(out_dir / name), img)
        box["images"].append(name)
        for c in new_codes:
            box["codes"].append({"type": c["type"], "text": c["text"], "image": name,
                                 "gs1": [{"ai": a, "name": n, "value": v} for a, n, v in parse_gs1(c["text"])]})
        save_json()
        return name

    print("\n=== 箱 1 ===")
    last_printed: set[str] = set()
    last_warned: set[str] = set()
    # ウィンドウはマウスで大きさを変えられる（WINDOW_NORMAL）．初期サイズは小さめ
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(WINDOW, *WINDOW_INIT_SIZE)
    try:
        while True:
            img = cam.read()
            if img is None:
                continue
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            codes = decode(gray)
            view = img.copy()
            for c in codes:
                pts = np.array(c["box"], np.int32)
                cv2.polylines(view, [pts], True, (0, 0, 255), 3)
                cv2.putText(view, f"{c['type']}: {c['text'][:40]}", tuple(pts[0]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
            now = {c["text"] for c in codes}
            for c in codes:
                if c["text"] not in last_printed:
                    print(f"\n[{c['type']}] {c['text']!r}")
                    for ai, name, value in parse_gs1(c["text"]):
                        print(f"   ({ai}) {name}: {value}")
            last_printed = now
            cur = boxes[-1]
            cv2.putText(view, f"BOX {cur['box']}: {len(cur['codes'])} codes, {len(cur['images'])} images"
                              f"   {cam.status()}", (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 255, 0), 3)
            cv2.putText(view, "auto save   s: force add / photo   n: next box   [ ]: focus   a: auto focus   q: quit",
                        (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow(WINDOW, cv2.resize(view, (1280, 720)))  # 表示はウィンドウの大きさに合わせて伸縮
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("["):
                cam.step_focus(+FOCUS_STEP)  # C920 は値が大きいほど近くにピント
            if key == ord("]"):
                cam.step_focus(-FOCUS_STEP)
            if key == ord("a"):
                cam.set_auto()
            in_this_box = {c["text"] for c in cur["codes"]}
            in_other_boxes = {c["text"] for b in boxes[:-1] for c in b["codes"]}
            if key == ord("s"):  # 強制追加（コードが無ければ画像だけ）
                new = [c for c in codes if c["text"] not in in_this_box]
                name = add_to_box(cur, new, img)
                if codes:
                    print(f"--> [s] 箱 {cur['box']} に追加: {len(new)} 件（この箱の合計 {len(cur['codes'])} 件）  {name}")
                    if new:
                        beep(beep_wav)
                else:
                    print(f"--> コードは読めていないので，画像だけ保存しました: {name}")
            else:  # 自動追加: この箱にも前の箱にも無い新しいコード
                new = [c for c in codes if c["text"] not in in_this_box | in_other_boxes]
                # いまの箱と違う GTIN のコードが来たら，自動で次の箱に切り替える
                cur_gtins = _gtins(cur["codes"])
                new_gtins = _gtins(new)
                if new and cur_gtins and new_gtins and not (new_gtins & cur_gtins):
                    boxes.append({"box": cur["box"] + 1, "images": [], "codes": []})
                    cur = boxes[-1]
                    print(f"\n=== 箱 {cur['box']}（GTIN が変わったので自動で切り替え）===")
                if new:
                    name = add_to_box(cur, new, img)
                    beep(beep_wav)
                    print(f"--> 箱 {cur['box']} に自動保存: {len(new)} 件（この箱の合計 {len(cur['codes'])} 件）  {name}")
                for c in codes:
                    if c["text"] in in_other_boxes and c["text"] not in in_this_box and c["text"] not in last_warned:
                        print("   （前の箱と同じコードなので自動では追加しません．この箱に追加するなら s）")
                last_warned = {c["text"] for c in codes}
            if key == ord("n"):
                if not cur["codes"] and not cur["images"]:
                    print("（この箱にはまだ何も保存していません）")
                    continue
                boxes.append({"box": cur["box"] + 1, "images": [], "codes": []})
                save_json()
                print(f"\n=== 箱 {cur['box'] + 1} ===")
    finally:
        cam.close()
        cv2.destroyAllWindows()
    done = [b for b in boxes if b["codes"] or b["images"]]
    boxes[:] = done  # 最後に n を押しただけの空の箱は残さない
    save_json()
    print(f"\n{len(done)} 箱分を保存: {out_dir / 'scans.json'}")


if __name__ == "__main__":
    main()
