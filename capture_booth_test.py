"""ブース前提の認識試験の撮影プログラム（ブラウザで配置表とカメラ映像を見ながら撮る）．

作成: 2026-12-20（実験方法チャット）
配置表: master_json/認識試験_ブース_<版>/（make_sets.py で作成）。--plan で版を選ぶ（2026-12-26 追加）
  20261226（既定）: 1 配置 3 枚。中央 → 左 → 右（100 配置、300 枚、43 箱）
  20261220        : 1 配置 2 枚。中央 → 左か右（100 配置、200 枚、45 箱）
  set01〜10 の中身は版ごとに別物。--resume のときは、そのフォルダを撮り始めたときの版を使う。

流れ（撮る位置と順番は配置表の「撮影位置」のとおり）
  1. 配置表どおりに箱を並べる（画面に左から順の一覧が出る）
  2. Enter で「中央」を撮影 → 撮影後、アームが自動で左か右へ動く
  3. 箱は並べ替えずに、Enter で「左」「右」を撮影（20261226 版は左 → 右と続けて 2 枚）
  4. その配置の最後の 1 枚を撮ると、アームが自動で中央へ戻る → 次の配置へ（1 に戻る）

アームの動き
  - 動くのは撮影の直後だけ（Enter を押した直後）。箱を並べている間は動かない。
  - 動かすのはロボット座標の Y（棚に沿った方向）だけ。距離（X）・高さ（Z）・向きは変えない。
  - 「中央」は起動後に画面の［いまの位置を中央に登録］で決める。撮影姿勢への移動は事前に行うこと
    （例: python3 -m xarm7.control.xarm_init_to_capture）。
  - カメラは上下逆さに付いていて写真が 180 度回っているので、棚の右 = 画像の左として動かす
    （2026-12-26 修正。それまでは左右が逆で --flip が必要だった。いまは付けなくてよい）。
  - どちらが +Y かは、ハンドアイ（T_cam_tcp）と登録時の手先姿勢から計算して画面に出す。
    最初の 1 回は必ず映像で、「左」で左のブース（1-1-1-1）が多く写ることを確かめる。
  - 速度は既定 100 mm/s（2026-12-26 に 50 から変更。--speed で変えられる）。画面の［停止］で非常停止（xArm の emergency_stop）。

保存先: captures/recognition_shots/<日時>_booth_setXX/
  session.json, master_snapshot.json（master_setXX.json の写し）
  shot_XXX/ … 本番と同じ撮影関数の出力 + shot_info.json（配置番号・撮影位置・並び・手先姿勢）
  撮り直した場合、前の写真は shot_XXX_retake1/ などに名前を変えて残す（消さない）。

ターミナル版（既定。2026-12-20 ブラウザが途中で真っ白になるため、こちらを既定にした）
  配置はCSV（配置表.csv）で確かめる。ターミナルで Enter を押すまで待つ。
  カメラ映像は起動中ずっと別ウィンドウに出る（2026-12-26 追加）。撮影の間だけ止まり、自動で再開する。
  映像が出せなくても撮影は続けられる。
  コマンド: Enter=撮影 / v=映像を出し直す / +N, -N=中央を Y に N mm 動かす /
            b=1 枚戻って撮り直す / q=終了。Ctrl+C でアームを非常停止して終了。
  ブラウザ版は --browser を付けると使える。
  最後の 1 枚を撮ったあとと、q で終えるときは、アームを自動で中央に戻す（2026-12-20 追加）。

使い方（リポジトリ直下から）:
  python capture_booth_test.py --set 1 --from 1 --to 10        # 12/26 版 set01 の配置 1〜10（30 枚）
  python capture_booth_test.py --plan 20261220 --set 1         # 12/20 版の配置表を使う
  python capture_booth_test.py --resume captures/recognition_shots/<フォルダ>   # 続きから
  python capture_booth_test.py --set 1 --no-arm --no-camera    # 画面の確認だけ（機器なし）
  python capture_booth_test.py --center                         # 最新の撮影フォルダの中央へアームを戻すだけ
  ブラウザ版（--browser）は起動したら http://127.0.0.1:8090 を開く。
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request

REPO = Path(__file__).resolve().parent
PLAN_ROOT = REPO / "master_json"
PLAN_PREFIX = "認識試験_ブース_"
DEFAULT_PLAN = "20261226"   # --plan を省略したときの配置表の版
TEST_ROOT = REPO / "captures" / "recognition_shots"
XARM_HOST = "192.168.2.221"  # Retrieval_integration.yaml の robot.xarm.host と同じ
HANDEYE_JSON = REPO / "xarm7" / "handeye_pairs" / "handeye_T_tcp_cam_20260717_223007 copy.json"
BOOTHS = ("1-1-1-1", "1-1-1-2", "1-1-1-3")


# ---------------------------------------------------------------- 配置表

def plan_versions() -> list[str]:
    """master_json/ にある配置表の版（認識試験_ブース_ の後ろの日付）の一覧．"""
    return sorted(d.name[len(PLAN_PREFIX):] for d in PLAN_ROOT.glob(f"{PLAN_PREFIX}*")
                  if (d / "配置表.csv").is_file())


def load_plan(plan_csv: Path, set_no: int, first: int, last: int) -> list[dict]:
    """配置表.csv から、指定マスタの配置 first〜last の撮影手順（1 枚 = 1 手順、撮影番号の順）を作る．"""
    with plan_csv.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    name = f"set{set_no:02d}"
    shots: dict[int, dict] = {}
    for r in rows:
        if r["マスタ"] != name or not (first <= int(r["配置"]) <= last):
            continue
        s = shots.setdefault(int(r["撮影番号"]), {
            "撮影番号": int(r["撮影番号"]), "配置番号": int(r["配置番号"]), "マスタ": name,
            "配置": int(r["配置"]), "撮影位置": r["撮影位置"], "並び": []})
        s["並び"].append({"位置": int(r["左からの位置"]), "ブース": r["ブース"], "商品名": r["商品名"],
                         "型番": r["型番"], "有効期限": r["有効期限"], "類似商品": r["類似商品"] == "True"})
    steps = [shots[k] for k in sorted(shots)]
    for s in steps:
        s["並び"].sort(key=lambda x: x["位置"])
    if not steps:
        raise SystemExit(f"配置表に {name} の配置 {first}〜{last} がありません")
    return steps


# ---------------------------------------------------------------- カメラ

class Camera:
    """ブラウザ用の映像を流す．撮影時は映像を止めて本番の撮影関数に RealSense を渡す．"""

    def __init__(self, enabled: bool):
        self.enabled = enabled
        self.lock = threading.Lock()
        self.jpeg: bytes | None = None
        self.paused = threading.Event()
        self.stop = threading.Event()
        self.idle = threading.Event()
        self.error = ""
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _placeholder(self, text: str) -> bytes:
        img = np.full((360, 640, 3), 60, np.uint8)
        cv2.putText(img, text, (20, 180), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        return cv2.imencode(".jpg", img)[1].tobytes()

    def _encode(self, bgr: np.ndarray) -> bytes:
        small = cv2.resize(bgr, (960, 540))
        h, w = small.shape[:2]
        cv2.line(small, (w // 2, 0), (w // 2, h), (0, 0, 255), 1)   # 中央合わせの目安
        return cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()

    def _run(self) -> None:
        if not self.enabled:
            self.idle.set()
            with self.lock:
                self.jpeg = self._placeholder("camera disabled (--no-camera)")
            return
        import pyrealsense2 as rs
        while not self.stop.is_set():
            if self.paused.is_set():
                self.idle.set()
                time.sleep(0.05)
                continue
            self.idle.clear()
            pipe = rs.pipeline()
            cfg = rs.config()
            cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
            try:
                pipe.start(cfg)
                self.error = ""
                while not self.paused.is_set() and not self.stop.is_set():
                    frames = pipe.wait_for_frames(2000)
                    c = frames.get_color_frame()
                    if c:
                        with self.lock:
                            self.jpeg = self._encode(np.asanyarray(c.get_data()))
            except Exception as exc:  # カメラ未接続など
                self.error = f"{type(exc).__name__}: {exc}"
                with self.lock:
                    self.jpeg = self._placeholder("camera error: see page")
                time.sleep(1.0)
            finally:
                try:
                    pipe.stop()
                except Exception:
                    pass

    def pause(self) -> None:
        self.paused.set()
        self.idle.wait(timeout=5.0)
        time.sleep(0.3)   # USB の解放待ち

    def resume(self) -> None:
        self.paused.clear()


# ---------------------------------------------------------------- アーム

def capture_right_from_source() -> list[float]:
    """本番の撮影姿勢 CAPTURE_RIGHT（xarm7/control/xarm7.py）を読み取って表示用に返す（ROS 不要）．"""
    text = (REPO / "xarm7" / "control" / "xarm7.py").read_text(encoding="utf-8")
    m = re.search(r"^CAPTURE_RIGHT\s*=\s*\[(.*?)\]", text, re.S | re.M)
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", m.group(1))] if m else []


def lateral_sign(tcp_pose_rad: list[float]) -> tuple[float, list[float]]:
    """画像の右方向（カメラ x 軸）がロボット座標 Y の + か − かを返す．"""
    from scipy.spatial.transform import Rotation
    T = np.array(json.loads(HANDEYE_JSON.read_text(encoding="utf-8"))["T_cam_tcp"], float)
    R_tcp_cam = T[:3, :3]                     # PoseChain と同じく TCP→カメラとして使う
    R_base_tcp = Rotation.from_euler("xyz", tcp_pose_rad[3:6]).as_matrix()
    x_cam = R_base_tcp @ R_tcp_cam[:, 0]
    return (1.0 if x_cam[1] >= 0 else -1.0), [round(float(v), 3) for v in x_cam]


class Arm:
    def __init__(self, enabled: bool, speed: float, flip: bool = False):
        self.enabled = enabled
        self.speed = speed
        self.flip = flip                          # True なら左右の向きを反対にする（--flip）
        self.api = None
        self.center: list[float] | None = None    # [x, y, z, roll, pitch, yaw]（mm, deg）
        self.sign = 1.0                           # 棚の右 = ロボット Y の sign 方向
        self.x_cam: list[float] = []
        if enabled:
            from xarm.wrapper import XArmAPI
            self.api = XArmAPI(XARM_HOST, is_radian=False)

    def pose(self) -> list[float]:
        if not self.enabled:
            return self.center or [0.0] * 6
        code, p = self.api.get_position(is_radian=False)
        if code != 0:
            raise RuntimeError(f"手先位置を取得できません (code={code})")
        return [float(v) for v in p[:6]]

    def status(self) -> dict:
        if not self.enabled:
            return {"connected": False}
        return {"connected": True, "error": self.api.error_code, "warn": self.api.warn_code,
                "state": self.api.state}

    def _ready(self) -> None:
        if self.api.error_code != 0:
            raise RuntimeError(f"xArm がエラー状態です (error={self.api.error_code})。原因を確かめてから"
                               "［エラー解除］を押してください")
        self.api.motion_enable(enable=True)
        self.api.set_mode(0)
        self.api.set_state(0)

    def register_center(self) -> dict:
        p = self.pose()
        self.center = p
        if self.enabled:
            sign, x_cam = lateral_sign([p[0], p[1], p[2]] + [np.radians(v) for v in p[3:6]])
            self.sign, self.x_cam = -sign, x_cam   # カメラが上下逆さなので、棚の右 = 画像の左
        if self.flip:
            self.sign = -self.sign
        return {"center": p, "sign": self.sign, "x_cam": self.x_cam}

    def target(self, where: str, shift_mm: float) -> list[float]:
        if self.center is None:
            raise RuntimeError("中央が登録されていません")
        d = {"中央": 0.0, "右": shift_mm, "左": -shift_mm}[where] * self.sign
        t = list(self.center)
        t[1] += d
        return t

    def move_to(self, target: list[float]) -> None:
        if not self.enabled:
            time.sleep(0.5)
            return
        self._ready()
        x, y, z, r, p, yw = target
        code = self.api.set_position(x=x, y=y, z=z, roll=r, pitch=p, yaw=yw, speed=self.speed,
                                     mvacc=200, wait=True, is_radian=False, relative=False)
        if code != 0:
            raise RuntimeError(f"アームの移動に失敗しました (code={code})")
        time.sleep(0.8)   # 揺れが収まるのを待つ

    def jog_center(self, dy: float) -> None:
        if self.center is None:
            raise RuntimeError("中央が登録されていません")
        self.center[1] += dy
        self.move_to(self.center)

    def emergency_stop(self) -> None:
        if self.enabled:
            self.api.emergency_stop()

    def clear_error(self) -> None:
        if self.enabled:
            self.api.clean_error()
            self.api.clean_warn()
            self._ready()


# ---------------------------------------------------------------- 撮影の進行

class Session:
    def __init__(self, folder: Path, steps: list[dict], arm: Arm, cam: Camera, shift_mm: float,
                 camera_enabled: bool, sync: bool = False):
        self.folder, self.steps, self.arm, self.cam = folder, steps, arm, cam
        self.sync = sync          # True: ターミナル版。処理をその場で実行し、失敗は例外で返す
        self.shift_mm = shift_mm
        self.camera_enabled = camera_enabled
        self.lock = threading.Lock()
        self.status = "中央を登録してください"
        self.busy = False
        self.error = ""
        self.last_shot = ""
        self.at = ""      # アームがいま居る撮影位置
        done = {json.loads((d / "shot_info.json").read_text(encoding="utf-8"))["撮影番号"]
                for d in folder.glob("shot_[0-9][0-9][0-9]") if (d / "shot_info.json").is_file()}
        self.idx = next((i for i, s in enumerate(steps) if s["撮影番号"] not in done), len(steps))

    def state(self) -> dict:
        cur = self.steps[self.idx] if self.idx < len(self.steps) else None
        nxt = self.steps[self.idx + 1] if self.idx + 1 < len(self.steps) else None
        try:
            shown = str(self.folder.relative_to(REPO))
        except ValueError:
            shown = str(self.folder)
        return {"folder": shown, "idx": self.idx, "total": len(self.steps),
                "current": cur, "next": nxt, "status": self.status, "busy": self.busy, "error": self.error,
                "camera_error": self.cam.error, "arm": self.arm.status(), "at": self.at,
                "center": self.arm.center, "sign": self.arm.sign, "x_cam": self.arm.x_cam,
                "shift_mm": self.shift_mm, "last_shot": self.last_shot,
                "shots_done": [s["撮影番号"] for s in self.steps[:self.idx]]}

    def _run(self, fn, label: str) -> None:
        if self.sync:
            fn()
            return

        def work():
            try:
                fn()
                self.error = ""
            except Exception as exc:
                self.error = f"{label}: {type(exc).__name__}: {exc}"
                traceback.print_exc()
            finally:
                self.busy = False
        with self.lock:
            if self.busy:
                raise RuntimeError("処理中です")
            self.busy = True
        threading.Thread(target=work, daemon=True).start()

    def register_center(self) -> None:
        def f():
            self.arm.register_center()
            self.at = "中央"
            self.status = "中央を登録しました。映像で中央を確かめてから Enter で撮影"
        self._run(f, "中央の登録")

    def jog(self, dy: float) -> None:
        def f():
            self.arm.jog_center(dy)
            self.at = "中央"
            self.status = f"中央を Y に {dy:+.0f} mm 動かしました"
        self._run(f, "中央の微調整")

    def _shot_dir(self, step: dict) -> Path:
        d = self.folder / f"shot_{step['撮影番号'] - 1:03d}"   # shot_000 = 撮影番号 1
        if d.exists():
            k = 1
            while (self.folder / f"{d.name}_retake{k}").exists():
                k += 1
            d.rename(self.folder / f"{d.name}_retake{k}")
        d.mkdir()
        return d

    def capture(self) -> None:
        if self.idx >= len(self.steps):
            raise RuntimeError("この範囲の撮影はすべて終わっています")
        if self.arm.center is None:
            raise RuntimeError("先に中央を登録してください")

        def f():
            step = self.steps[self.idx]
            if self.at != step["撮影位置"]:          # 念のため（通常は前の撮影後に移動済み）
                self.status = f"{step['撮影位置']}へ移動中"
                self.arm.move_to(self.arm.target(step["撮影位置"], self.shift_mm))
                self.at = step["撮影位置"]
            self.status = "撮影中"
            d = self._shot_dir(step)
            pose = self.arm.pose()
            if self.camera_enabled:
                from detection.pro_handbook.sam_py_demo.get_book_points_no_mask_merge_no_side_filter import (
                    capture_rgbd_once_no_mask_merge_no_side_filter,
                )
                self.cam.pause()
                try:
                    capture_rgbd_once_no_mask_merge_no_side_filter(d)
                finally:
                    self.cam.resume()
            (d / "shot_info.json").write_text(json.dumps({
                **{k: step[k] for k in ("撮影番号", "配置番号", "マスタ", "配置", "撮影位置")},
                "ずらす量_mm": 0.0 if step["撮影位置"] == "中央" else self.shift_mm,
                "撮影日時": datetime.now().isoformat(timespec="seconds"),
                "手先姿勢_mm_deg": pose, "中央の手先姿勢_mm_deg": self.arm.center,
                "棚の右_ロボットY符号": self.arm.sign, "並び": step["並び"],
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            self.last_shot = d.name
            self.idx += 1
            if self.idx < len(self.steps):
                nxt = self.steps[self.idx]
                if nxt["撮影位置"] != self.at:
                    self.status = f"保存しました（{d.name}）。{nxt['撮影位置']}へ移動中"
                    self.arm.move_to(self.arm.target(nxt["撮影位置"], self.shift_mm))
                    self.at = nxt["撮影位置"]
                if nxt["撮影位置"] == "中央":
                    self.status = f"保存しました（{d.name}）。次の配置に並べ替えてから Enter"
                else:
                    self.status = f"保存しました（{d.name}）。箱はそのまま。{nxt['撮影位置']}に移動済み。Enter で撮影"
            else:
                if self.at != "中央":
                    self.status = f"保存しました（{d.name}）。中央へ戻しています"
                    self.arm.move_to(self.arm.target("中央", self.shift_mm))
                    self.at = "中央"
                self.status = f"保存しました（{d.name}）。この範囲の撮影は終わりです。アームは中央に戻しました"
        self._run(f, "撮影")

    def return_center(self) -> None:
        """終了時に中央へ戻す（中央が登録済みで、中央以外にいるときだけ）．"""
        if self.arm.center is None or self.at in (None, "中央"):
            return
        print("  アームを中央に戻しています…")
        self.arm.move_to(self.arm.target("中央", self.shift_mm))
        self.at = "中央"
        print("  中央に戻しました")

    def back(self) -> None:
        """1 枚戻る（撮り直し用）．前の写真は撮影時に _retakeN に名前を変えて残す．"""
        if self.idx == 0:
            raise RuntimeError("最初の撮影です")

        def f():
            self.idx -= 1
            step = self.steps[self.idx]
            if self.at != step["撮影位置"]:
                self.status = f"{step['撮影位置']}へ移動中"
                self.arm.move_to(self.arm.target(step["撮影位置"], self.shift_mm))
                self.at = step["撮影位置"]
            self.status = f"撮影番号 {step['撮影番号']} を撮り直します。Enter で撮影"
        self._run(f, "撮り直し")


# ---------------------------------------------------------------- 画面

PAGE = r"""<!doctype html><html lang="ja"><head><meta charset="utf-8"><title>ブース認識試験の撮影</title>
<style>
body{font-family:"Noto Sans CJK JP",sans-serif;margin:10px;background:#f4f4f4}
#top{display:flex;gap:12px;align-items:flex-start}
#video{width:960px;border:1px solid #888}
#panel{flex:1;min-width:330px}
.big{font-size:26px;font-weight:bold}
.box{background:#fff;border:1px solid #ccc;padding:8px;margin-bottom:8px}
#err{color:#c00;font-weight:bold;white-space:pre-wrap}
button{font-size:15px;margin:2px;padding:4px 10px}
#stop{background:#c00;color:#fff;font-weight:bold}
table{border-collapse:collapse;font-size:12px}
td,th{border:1px solid #999;padding:2px 4px;vertical-align:top}
.b1{background:#ffffff}.b2{background:#fff2cc}.b3{background:#ddebf7}
#plan{display:flex;gap:6px;margin-top:8px}
.pos{color:#666;width:22px;text-align:right}
.sim{font-weight:bold}
</style></head><body>
<div id="top">
 <div><img id="video" src="/video"></div>
 <div id="panel">
  <div class="box"><div id="prog"></div><div class="big" id="where"></div><div id="status"></div><div id="err"></div></div>
  <div class="box">
   <button id="shoot" onclick="post('/api/capture')">撮影（Enter）</button>
   <button onclick="post('/api/back')">1 枚戻って撮り直す</button><br>
   <button onclick="if(confirm('いまの手先位置を中央として登録します'))post('/api/center')">いまの位置を中央に登録</button>
   中央の微調整 Y: <button onclick="jog(-10)">−10</button><button onclick="jog(-2)">−2</button><button onclick="jog(2)">+2</button><button onclick="jog(10)">+10</button> mm<br>
   <button id="stop" onclick="post('/api/stop')">停止</button>
   <button onclick="if(confirm('xArm のエラーを解除します。原因を確かめましたか？'))post('/api/clear')">エラー解除</button>
  </div>
  <div class="box" id="info"></div>
 </div>
</div>
<div class="box"><b id="plantitle"></b>（左から順。★ = 類似商品。色: 白 1-1-1-1 / 薄い黄色 1-1-1-2 / 薄い水色 1-1-1-3）<div id="plan"></div></div>
<script>
let st=null;
async function post(u,body){const r=await fetch(u,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body||{})});const j=await r.json();if(j.error)alert(j.error);refresh();}
function jog(d){post('/api/jog',{dy:d});}
document.addEventListener('keydown',e=>{if(e.key==='Enter'&&!e.repeat){e.preventDefault();if(st&&!st.busy)post('/api/capture');}});
function planTable(s){
  const cls={'1-1-1-1':'b1','1-1-1-2':'b2','1-1-1-3':'b3'};let html='';
  for(const b of ['1-1-1-1','1-1-1-2','1-1-1-3']){
    html+='<table><tr><th colspan=3 class="'+cls[b]+'">'+b+'</th></tr>';
    for(const x of s['並び'].filter(x=>x['ブース']==b)){
      html+='<tr class="'+cls[b]+'"><td class="pos">'+x['位置']+'</td><td class="'+(x['類似商品']?'sim':'')+'">'+(x['類似商品']?'★':'')+x['商品名']+'</td><td>'+x['型番']+'<br>'+x['有効期限']+'</td></tr>';
    }
    html+='</table>';
  }
  return html;
}
async function refresh(){
  const r=await fetch('/api/state');st=await r.json();
  const c=st.current;
  document.getElementById('prog').textContent=st.folder+'　'+st.idx+' / '+st.total+' 枚撮影済み';
  document.getElementById('where').textContent=c?('撮影番号 '+c['撮影番号']+'　'+c['マスタ']+' 配置 '+c['配置']+'　【'+c['撮影位置']+'】'):'撮影完了';
  document.getElementById('status').textContent=(st.busy?'⏳ ':'')+st.status;
  document.getElementById('err').textContent=(st.error||'')+(st.camera_error?'\nカメラ: '+st.camera_error:'');
  document.getElementById('shoot').disabled=st.busy||!c;
  const a=st.arm;
  document.getElementById('info').innerHTML='アーム: '+(a.connected?('接続 error='+a.error+' warn='+a.warn+' state='+a.state):'未接続（--no-arm）')+
   '<br>いまの位置: '+(st.at||'未登録')+'　ずらす量 '+st.shift_mm+' mm'+
   '<br>中央: '+(st.center?st.center.map(v=>v.toFixed(1)).join(', '):'未登録')+
   '<br>棚の右 = ロボット Y の '+(st.sign>0?'+':'−')+' 方向（カメラ x 軸 '+JSON.stringify(st.x_cam)+'）'+
   '<br>最後に保存: '+(st.last_shot||'-');
  if(c){document.getElementById('plantitle').textContent=c['マスタ']+' 配置 '+c['配置']+' の並び';document.getElementById('plan').innerHTML=planTable(c);}
}
setInterval(refresh,700);refresh();
</script></body></html>"""


def make_app(sess: Session, cam: Camera, arm: Arm) -> Flask:
    app = Flask(__name__)

    def api(fn):
        try:
            fn()
            return jsonify({"ok": True})
        except Exception as exc:
            return jsonify({"error": f"{type(exc).__name__}: {exc}"})

    @app.get("/")
    def index():
        return PAGE

    @app.get("/api/state")
    def state():
        return jsonify(sess.state())

    @app.get("/video")
    def video():
        def gen():
            while True:
                with cam.lock:
                    jpg = cam.jpeg
                if jpg:
                    yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.07)
        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=f")

    routes = {
        "capture": lambda: api(sess.capture),
        "back": lambda: api(sess.back),
        "center": lambda: api(sess.register_center),
        "jog": lambda: api(lambda: sess.jog(float(request.get_json()["dy"]))),
        "stop": lambda: api(arm.emergency_stop),
        "clear": lambda: api(arm.clear_error),
    }
    for name, fn in routes.items():
        app.add_url_rule(f"/api/{name}", endpoint=name, view_func=fn, methods=["POST"])
    return app


# ---------------------------------------------------------------- ターミナル版

class NoPreview:
    """映像なし（--no-camera のとき）．"""
    error = ""

    def start(self) -> None:
        print("  --no-camera のため映像はありません")

    def close(self) -> None:
        pass

    def pause(self) -> None:
        pass

    def resume(self) -> None:
        pass


class PreviewWindow:
    """ターミナル版の映像．別プロセス（preview_child）がカメラを開いてウィンドウに出し続ける．

    別プロセスにしているのは、画面やカメラの不具合で映像が落ちても、撮影とアームの操作を続けられるように
    するため。撮影の前に pause でカメラを手放させる。返事がなければ映像のプロセスを終わらせて手放させる。
    """
    PAUSE_TIMEOUT = 8.0

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.error = ""
        self.proc: subprocess.Popen | None = None
        self.released = threading.Event()   # 映像側がカメラを手放している
        self.start()

    def _alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def start(self) -> None:
        """映像を出す（出ていれば出し直す）．失敗しても例外は出さない．"""
        self.close()
        self.error = ""
        self.released = threading.Event()
        try:
            with self.log_path.open("a", encoding="utf-8") as log:
                self.proc = subprocess.Popen(
                    [sys.executable, str(Path(__file__).resolve()), "--preview-child"], cwd=REPO,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1)
        except OSError as exc:
            self.proc = None
            self.error = f"{type(exc).__name__}: {exc}"
            return
        threading.Thread(target=self._read, args=(self.proc, self.released), daemon=True).start()

    def _read(self, proc: subprocess.Popen, released: threading.Event) -> None:
        for line in proc.stdout:
            kind, _, text = line.rstrip("\n").partition(" ")
            if kind == "@paused":
                released.set()
            elif kind == "@running" and proc is self.proc:
                self.error = ""
            elif kind == "@error" and proc is self.proc:
                self.error = text
        proc.wait()
        released.set()                      # プロセスが終わればカメラは手放されている
        if proc is self.proc:
            self.error = f"映像のプロセスが終了しました（v で出し直し。記録: {self.log_path.name}）"

    def _send(self, cmd: str) -> bool:
        if not self._alive():
            return False
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
            return True
        except OSError:
            return False

    def pause(self) -> None:
        self.released.clear()
        if self._send("pause") and not self.released.wait(self.PAUSE_TIMEOUT):
            self._kill()
            self.error = "映像がカメラを手放さなかったので、映像を終了しました（v で出し直し）"
        time.sleep(0.3)   # USB の解放待ち

    def resume(self) -> None:
        self._send("resume")

    def _kill(self) -> None:
        proc, self.proc = self.proc, None
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()

    def close(self) -> None:
        if self._send("quit"):
            try:
                self.proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        self._kill()


def preview_child() -> None:
    """映像のプロセス．標準入力の pause / resume / quit に従う．親が終わると（入力が閉じると）終わる．"""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl+C は親（アームの非常停止）が処理する
    import pyrealsense2 as rs
    paused, stop = threading.Event(), threading.Event()

    def listen() -> None:
        for line in sys.stdin:
            cmd = line.strip()
            if cmd == "pause":
                paused.set()
            elif cmd == "resume":
                paused.clear()
            elif cmd == "quit":
                break
        stop.set()
    threading.Thread(target=listen, daemon=True).start()

    def say(text: str) -> None:
        try:
            print(text, flush=True)
        except OSError:
            stop.set()

    title = "camera"
    blank = np.full((540, 960, 3), 60, np.uint8)
    last = blank

    def show(img: np.ndarray, text: str = "") -> None:
        if text:
            img = img.copy()
            cv2.putText(img, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow(title, img)
        cv2.waitKey(30)

    show(blank, "STARTING")
    while not stop.is_set():
        if paused.is_set():
            say("@paused")
            while paused.is_set() and not stop.is_set():
                show(last, "CAPTURING")
            continue
        pipe = rs.pipeline()
        cfg = rs.config()
        cfg.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 15)
        started = False
        try:
            pipe.start(cfg)
            started = True
            first = True
            while not paused.is_set() and not stop.is_set():
                c = pipe.wait_for_frames(2000).get_color_frame()
                if not c:
                    continue
                last = cv2.resize(np.asanyarray(c.get_data()), (960, 540))
                cv2.line(last, (480, 0), (480, 540), (0, 0, 255), 1)   # 中央合わせの目安
                show(last)
                if first:
                    say("@running")
                    first = False
        except Exception as exc:   # カメラ未接続など。1 秒おきに開き直す
            say("@error " + f"{type(exc).__name__}: {exc}".replace("\n", " "))
            until = time.monotonic() + 1.0
            while time.monotonic() < until and not paused.is_set() and not stop.is_set():
                show(blank, "CAMERA ERROR (retrying)")
        finally:
            if started:
                try:
                    pipe.stop()
                except Exception:
                    pass
            del pipe
    cv2.destroyAllWindows()


def run_terminal(sess: "Session", arm: Arm) -> None:
    def header() -> str:
        if sess.idx >= len(sess.steps):
            return "この範囲の撮影はすべて終わりました"
        s = sess.steps[sess.idx]
        return (f"[{sess.idx + 1}/{len(sess.steps)}] 撮影番号 {s['撮影番号']}  {s['マスタ']} 配置 {s['配置']}"
                f"  【{s['撮影位置']}】  （アームの位置: {sess.at or '未登録'}）")

    def common(cmd: str) -> bool:
        """v と ±N を処理する。処理したら True．"""
        if cmd == "v":
            sess.cam.start()
            return True
        if re.fullmatch(r"[+-]\d+(\.\d+)?", cmd):
            dy = float(cmd)
            if abs(dy) > 30:
                print("  1 回の微調整は 30 mm までです")
            else:
                sess.jog(dy)
                print(f"  {sess.status}")
            return True
        return False

    warned = ""

    def warn_preview() -> None:
        """映像の不具合を 1 回だけ知らせる（撮影は続けられる）．"""
        nonlocal warned
        if sess.cam.error and sess.cam.error != warned:
            print(f"  映像: {sess.cam.error}\n  （映像がなくても撮影は続けられます）")
        warned = sess.cam.error

    try:
        # 1. 中央の登録
        print("\nアームを撮影姿勢に置いてから始めてください。")
        print("映像のウィンドウを見て 1-1-1-2 の真ん中を合わせ、Enter で「いまの位置を中央」として登録します。")
        while arm.center is None:
            warn_preview()
            cmd = input("中央の登録: Enter=登録 / v=映像を出し直す / q=終了 > ").strip()
            if cmd == "q":
                return
            if cmd == "v":
                common(cmd)
                continue
            if cmd == "":
                sess.register_center()
                c = arm.center
                print(f"  中央: X={c[0]:.1f} Y={c[1]:.1f} Z={c[2]:.1f} mm  roll={c[3]:.1f} pitch={c[4]:.1f} yaw={c[5]:.1f} deg")
                print(f"  「右」へずらす = ロボット Y の {'+' if arm.sign > 0 else '−'} 方向"
                      f"{'（--flip で反対にしています）' if arm.flip else ''}（カメラ x 軸 {arm.x_cam}）")
                print("  最初の「左」の写真で、左のブース（1-1-1-1）が多く写ることを必ず確かめてください。")
        print("中央の微調整は +N / -N（mm）で行えます。")

        # 2. 撮影
        while True:
            print("\n" + header())
            warn_preview()
            if sess.idx >= len(sess.steps):
                cmd = input("b=1 枚戻って撮り直す / q=終了 > ").strip()
            else:
                cmd = input("Enter=撮影 / v=映像を出し直す / +N,-N=中央の微調整 / b=1 枚戻る / q=終了 > ").strip()
            try:
                if cmd == "q":
                    break
                if common(cmd):
                    continue
                if cmd == "b":
                    sess.back()
                    print(f"  {sess.status}")
                    continue
                if cmd == "" and sess.idx < len(sess.steps):
                    print("  撮影中…")
                    sess.capture()
                    print(f"  {sess.status}")
                    continue
                print("  入力が分かりません")
            except Exception as exc:
                print(f"  失敗: {type(exc).__name__}: {exc}")
        try:
            sess.return_center()
        except Exception as exc:
            print(f"  中央に戻せませんでした: {type(exc).__name__}: {exc}")
    except KeyboardInterrupt:
        print("\nCtrl+C: アームを非常停止します")
        arm.emergency_stop()
    try:
        shown = sess.folder.relative_to(REPO)
    except ValueError:
        shown = sess.folder
    print(f"\n終了しました。撮影フォルダ: {shown}（続きは --resume {shown}）")


def go_center(folder_arg: str, speed: float) -> None:
    """撮影フォルダの最後の shot_info.json にある「中央の手先姿勢」へ、Y だけを動かして戻す．"""
    if folder_arg == "latest":
        cands = sorted(d for d in TEST_ROOT.glob("*_booth_set*") if not d.name.endswith("_dryrun")
                       and list(d.glob("shot_*/shot_info.json")))
        if not cands:
            raise SystemExit("中央の記録がある撮影フォルダが見つかりません")
        folder = cands[-1]
    else:
        folder = Path(folder_arg).resolve()
    infos = sorted(folder.glob("shot_*/shot_info.json"), key=lambda f: f.stat().st_mtime)
    if not infos:
        raise SystemExit(f"{folder} に shot_info.json がありません")
    c = json.loads(infos[-1].read_text(encoding="utf-8"))["中央の手先姿勢_mm_deg"]
    arm = Arm(True, speed)
    p = arm.pose()
    print(f"撮影フォルダ: {folder.name}")
    print(f"  今  : Y={p[1]:.1f} mm（X={p[0]:.1f} Z={p[2]:.1f}）")
    print(f"  中央: Y={c[1]:.1f} mm（X={c[0]:.1f} Z={c[2]:.1f}）")
    ang_ok = all(abs((p[i] - c[i] + 180) % 360 - 180) < 2 for i in (3, 4, 5))
    if not (abs(p[0] - c[0]) < 2 and abs(p[2] - c[2]) < 2 and ang_ok and abs(p[1] - c[1]) < 260):
        raise SystemExit("Y 以外もずれているか、Y が離れすぎているので動かしません（撮影の途中の位置ではないようです）")
    arm.move_to([p[0], c[1], p[2], p[3], p[4], p[5]])
    print(f"  中央に戻しました（Y={arm.pose()[1]:.1f} mm）")


def main() -> None:
    if sys.argv[1:] == ["--preview-child"]:   # PreviewWindow が内部で使う
        preview_child()
        return
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", choices=plan_versions(),
                    help=f"配置表の版（既定 {DEFAULT_PLAN}）。--resume のときは指定できない")
    ap.add_argument("--set", type=int, help="マスタの番号（1〜10）")
    ap.add_argument("--from", dest="first", type=int, default=1, help="最初の配置（1〜10）")
    ap.add_argument("--to", dest="last", type=int, default=10, help="最後の配置（1〜10）")
    ap.add_argument("--resume", type=Path, help="既存の撮影フォルダの続きを撮る")
    ap.add_argument("--shift", type=float, default=150.0, help="左右にずらす量 [mm]")
    ap.add_argument("--speed", type=float, default=100.0, help="アームの速度 [mm/s]")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--root", type=Path, default=TEST_ROOT, help="撮影フォルダを作る場所（既定 captures/recognition_shots）")
    ap.add_argument("--browser", action="store_true", help="ブラウザ版で動かす（既定はターミナル版）")
    ap.add_argument("--center", nargs="?", const="latest", type=str,
                    help="撮影はせず、撮影フォルダに記録した中央へアームを戻す（フォルダ省略時は最新）")
    ap.add_argument("--flip", action="store_true", help="左右にずらす向きを反対にする（ふだんは不要。カメラの付け方を変えたとき用）")
    ap.add_argument("--no-arm", action="store_true", help="アームを使わない（画面の確認用）")
    ap.add_argument("--no-camera", action="store_true", help="カメラを使わない（画面の確認用）")
    args = ap.parse_args()
    if args.center:
        go_center(args.center, args.speed)
        return
    if args.shift > 250:
        raise SystemExit("ずらす量が 250 mm を超えています（安全のため）")

    if args.resume:
        if args.plan:
            raise SystemExit("--resume では撮り始めたときの配置表を使うので、--plan は指定しないでください")
        folder = args.resume.resolve()
        info = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        set_no, first, last, shift = info["set"], info["from"], info["to"], info["shift_mm"]
        plan_csv = Path(info["plan"])
        if "棚の右" not in info:
            # 2026-12-26 の修正より前のフォルダ。当時の --flip の向きが、いまの既定の向きにあたる
            if args.flip:
                print("左右の向きは修正済みなので、--flip は無視します")
            args.flip = False
        elif args.flip != info["flip"]:
            print(f"撮り始めたときに合わせて、--flip {'あり' if info['flip'] else 'なし'}で続けます")
            args.flip = info["flip"]
    else:
        if args.set is None:
            raise SystemExit("--set を指定してください（例: --set 1）")
        set_no, first, last, shift = args.set, args.first, args.last, args.shift
        plan_dir = PLAN_ROOT / f"{PLAN_PREFIX}{args.plan or DEFAULT_PLAN}"
        plan_csv = plan_dir / "配置表.csv"
        steps = load_plan(plan_csv, set_no, first, last)   # 番号の間違いは、フォルダを作る前に止める
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        tag = "_dryrun" if (args.no_arm or args.no_camera) else ""
        folder = args.root.resolve() / f"{stamp}_booth_set{set_no:02d}{tag}"
        folder.mkdir(parents=True)
        master = plan_dir / f"master_set{set_no:02d}.json"
        shutil.copy2(master, folder / "master_snapshot.json")
        (folder / "session.json").write_text(json.dumps({
            "created": datetime.now().isoformat(timespec="seconds"),
            "purpose": "ブース前提の認識試験（中央と左右にずらした撮影）",
            "set": set_no, "from": first, "to": last, "shift_mm": shift,
            "master_file": str(master), "master_snapshot": "master_snapshot.json",
            "plan": str(plan_csv),
            "capture_pose_source_CAPTURE_RIGHT_deg": capture_right_from_source(),
            "no_arm": args.no_arm, "no_camera": args.no_camera, "flip": args.flip,
            "棚の右": "画像の左（カメラが上下逆さ）",
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.resume:
        steps = load_plan(plan_csv, set_no, first, last)
    arm = Arm(not args.no_arm, args.speed, args.flip)
    if not args.browser:
        cam = NoPreview() if args.no_camera else PreviewWindow(folder / "preview.log")
        sess = Session(folder, steps, arm, cam, shift, not args.no_camera, sync=True)
        print(f"撮影フォルダ: {folder}\n配置表: {plan_csv.parent.name}\nset{set_no:02d} 配置 {first}〜{last}（{len(steps)} 枚、撮影済み {sess.idx} 枚）")
        try:
            run_terminal(sess, arm)
        finally:
            cam.close()
        return
    cam = Camera(not args.no_camera)
    sess = Session(folder, steps, arm, cam, shift, not args.no_camera)
    print(f"撮影フォルダ: {folder}\n配置表: {plan_csv.parent.name}\nset{set_no:02d} 配置 {first}〜{last}（{len(steps)} 枚、撮影済み {sess.idx} 枚）")
    print(f"ブラウザで http://127.0.0.1:{args.port} を開いてください。終了は Ctrl+C")
    make_app(sess, cam, arm).run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
