"""xArm7 の手先を，いまの位置からロボット座標系で直線に相対移動させる（撮影距離を変える用）．

目的（2026-12-03）: 認識試験で撮影距離を振るために，撮影姿勢から手先を前後に動かす．
姿勢（向き）は変えず，位置だけ動かす．

使い方（リポジトリ直下から）:
  python move_arm_relative.py              # いまの手先位置を表示するだけ（動かない）
  python move_arm_relative.py --dx 100     # ロボットの +X 方向に 100mm（確認の Enter 後に動く）
  python move_arm_relative.py --dx -100    # 元に戻す
  - 動かす前に，移動前後の座標を表示して Enter を待つ．Ctrl+C でやめられる．
  - 速度はゆっくり（既定 50 mm/s）．--speed で変更．
  - 他のプログラム（取り出し・収納など）がアームを動かしていないときに使うこと．
"""

from __future__ import annotations

import argparse

from xarm.wrapper import XArmAPI

XARM_HOST = "192.168.2.221"  # Retrieval_integration.yaml の robot.xarm.host と同じ


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dx", type=float, default=0.0, help="ロボット座標系 X 方向の移動量 [mm]")
    p.add_argument("--dy", type=float, default=0.0, help="Y 方向 [mm]")
    p.add_argument("--dz", type=float, default=0.0, help="Z 方向 [mm]")
    p.add_argument("--speed", type=float, default=50.0, help="移動速度 [mm/s]")
    p.add_argument("--max", type=float, default=400.0, help="1 回で動かせる距離の上限 [mm]（安全のため）")
    args = p.parse_args()

    arm = XArmAPI(XARM_HOST, is_radian=False)
    try:
        code, pose = arm.get_position(is_radian=False)
        if code != 0:
            raise SystemExit(f"位置を取得できません (code={code})")
        x, y, z, roll, pitch, yaw = pose[:6]
        print(f"いまの手先: X={x:.1f} Y={y:.1f} Z={z:.1f} mm  roll={roll:.1f} pitch={pitch:.1f} yaw={yaw:.1f} deg")
        print(f"エラー={arm.error_code}  警告={arm.warn_code}  状態={arm.state}")
        d = (args.dx, args.dy, args.dz)
        dist = sum(v * v for v in d) ** 0.5
        if dist == 0:
            return
        if dist > args.max:
            raise SystemExit(f"移動量 {dist:.0f}mm が上限 {args.max:.0f}mm を超えています（--max で変更）")
        print(f"移動先  : X={x + d[0]:.1f} Y={y + d[1]:.1f} Z={z + d[2]:.1f} mm  （姿勢はそのまま，{args.speed:.0f} mm/s）")
        input("動かしてよければ Enter（やめるなら Ctrl+C）: ")
        if arm.error_code != 0:
            arm.clean_error()
        if arm.warn_code != 0:
            arm.clean_warn()
        arm.motion_enable(enable=True)
        arm.set_mode(0)
        arm.set_state(0)
        code = arm.set_position(x=d[0], y=d[1], z=d[2], roll=0, pitch=0, yaw=0,
                                relative=True, speed=args.speed, mvacc=200, wait=True, is_radian=False)
        code2, pose2 = arm.get_position(is_radian=False)
        print(f"結果 code={code}  移動後: X={pose2[0]:.1f} Y={pose2[1]:.1f} Z={pose2[2]:.1f} mm")
    finally:
        arm.disconnect()


if __name__ == "__main__":
    main()
