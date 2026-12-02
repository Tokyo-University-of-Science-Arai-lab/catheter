"""グリッパ(ID=1)をid_1_gripper_pos_check.pyと同じキー操作でジョグしながら、
速度(read_velocity)を毎ループ表示し続けるスクリプト。

矢印キーを押している間だけ50ステップずつ位置指令を送る、
id_1_gripper_pos_check.pyと同じジョグ方式(reboot()は呼ばない)。
速度検知(stall検出)が正しく動いているか、実際に手で動かしながら
目で確認するために使う。

一度しきい値以上(=本当に動いている)を観測した後、しきい値未満に
下がったら、grasp()と同じ考え方で「止まった」と判定しプログラムを
終了する。動き始める前の速度0を誤って「止まった」と判定しないように、
しきい値以上を1回観測するまではこの判定を行わない。

    python3 -m Dynamixel_win_pro_hand_book.watch_gripper_velocity

左右矢印キーで開閉、Ctrl+Cで終了。
"""
import time

import Dynamixel_win_pro_hand_book.HandBook_Retrieval as HandBook
from Dynamixel_win_pro_hand_book import kbhit_lin as kbhit


ROT_GAIN = 50
INTERVAL_SEC = 0.05


def main():
    hand = None
    kb = None

    try:
        hand = HandBook.init_dynamixels()
        kb = kbhit.KBHit()

        print(f"VELOCITY_THRESHOLD = {HandBook.VELOCITY_THRESHOLD}")
        print("左右矢印キーで開閉(押している間だけ動きます)。Ctrl+Cで終了。")
        print("-" * 60)

        hand.enable_torque(HandBook.GRIPPER_ID)

        curr_pos = hand.read_position(HandBook.GRIPPER_ID)
        curr_des_pos = curr_pos
        last_sent_pos = curr_des_pos
        prev_position = None
        was_moving = False
        next_print_time = time.monotonic()

        while True:
            # ===== キー入力の確認・反映はid_1_gripper_pos_check.pyと同じく
            # スリープ・通信なしで毎周回す(取りこぼし防止、滑らかさを保つ) =====
            while kb.kbhit():
                ch = kb.getch()

                if ch == "K":  # Left arrow (開)
                    curr_des_pos += ROT_GAIN
                elif ch == "M":  # Right arrow (閉)
                    curr_des_pos -= ROT_GAIN

            if curr_des_pos != last_sent_pos:
                hand.write_position(HandBook.GRIPPER_ID, curr_des_pos)
                last_sent_pos = curr_des_pos

            # ===== 速度の読み取り・表示だけを一定間隔(INTERVAL_SEC)に抑える =====
            now = time.monotonic()
            if now < next_print_time:
                continue
            next_print_time = now + INTERVAL_SEC

            velocity = hand.read_velocity(HandBook.GRIPPER_ID)
            position = hand.read_position(HandBook.GRIPPER_ID)

            delta_str = (
                "" if prev_position is None
                else f"  delta_pos={position - prev_position:+d}"
            )
            prev_position = position

            is_below = abs(velocity) < HandBook.VELOCITY_THRESHOLD
            state = "STALL(閾値未満)" if is_below else "MOVING(閾値以上)"

            print(
                f"velocity={velocity:+6d}  "
                f"position={position:+8d}{delta_str}  "
                f"[{state}]"
            )

            if not is_below:
                was_moving = True
            elif was_moving:
                print("-" * 60)
                print(
                    f"[STOPPED] velocity={velocity:+d}が"
                    f"しきい値{HandBook.VELOCITY_THRESHOLD}未満 "
                    f"→ 停止と判定(position={position})"
                )
                hand.write_position(HandBook.GRIPPER_ID, position)
                break

    except KeyboardInterrupt:
        print("\n[STOPPED] interrupted")

    finally:
        if kb is not None:
            try:
                kb.set_normal_term()
            except Exception:
                pass

        if hand is not None:
            try:
                hand.disable_torque(HandBook.GRIPPER_ID)
                hand.close_port()
            except Exception as exc:
                print(f"[CLEANUP ERROR] {exc}")


if __name__ == "__main__":
    main()
