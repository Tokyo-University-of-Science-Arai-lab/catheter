"""グリッパ(ID=1)だけで「把持→開放→閉じる」を繰り返すハード確認用スクリプト。

完全に閉じない問題がコードではなくハード側かどうかを、目視で確認するために使う。
xArm・SP_ROT・SP_LINは一切動かさない。

    python3 -m Dynamixel_win_pro_hand_book.test_gripper_grasp_cycle
"""
import math
import time

import Dynamixel_win_pro_hand_book.HandBook_Retrieval as HandBook


def close_until_stall(dxl, target_position: int, timeout_sec: float = 3.0) -> dict:
    """
    grasp()と同じ「速度が閾値未満になったら停止」という判定方式で、
    GRIPPER_CLOSEではなく指定した目標位置(target_position)へ閉じる。

    target_positionに極端な値(例: -50000)を渡すと、pos.gripper.closeの
    精度に関わらず、速度(本当にモータが止まったか)だけを根拠に
    停止するようになる。
    """
    dxl.enable_torque(HandBook.GRIPPER_ID)
    dxl.write_position(HandBook.GRIPPER_ID, target_position)
    time.sleep(0.05)

    deadline = time.monotonic() + float(timeout_sec)
    last_velocity = None

    while True:
        if time.monotonic() > deadline:
            raise RuntimeError("close_until_stall timeout")

        last_velocity = dxl.read_velocity(HandBook.GRIPPER_ID)

        if abs(last_velocity) < HandBook.VELOCITY_THRESHOLD:
            break

        time.sleep(HandBook.DXL_MONITOR_INTERVAL_SEC)

    last_position = dxl.read_position(HandBook.GRIPPER_ID)
    dxl.disable_torque(HandBook.GRIPPER_ID)

    result = {
        "position": int(last_position),
        "velocity": int(last_velocity),
        "target": int(target_position),
    }

    print(f"[CLOSE UNTIL STALL RESULT] {result}")

    return result


def grasp_verbose(dxl, timeout_sec: float = 3.0) -> dict:
    """
    HandBook.grasp()と同じロジック(現在位置からGRIPPER_CLOSE_DRIVE_MARGIN分
    閉じ方向へ押し込み、速度のみで停止判定)だが、監視中の速度・位置を
    毎サンプル表示する。把持中の様子を見るためのテスト用。
    """
    dxl.enable_torque(HandBook.GRIPPER_ID)

    current_position = dxl.read_position(HandBook.GRIPPER_ID)
    drive_target = current_position - HandBook.GRIPPER_CLOSE_DRIVE_MARGIN

    dxl.write_position(HandBook.GRIPPER_ID, drive_target)
    time.sleep(0.05)

    deadline = time.monotonic() + float(timeout_sec)
    last_velocity = None

    while True:
        if time.monotonic() > deadline:
            raise RuntimeError("grasp_verbose timeout")

        last_velocity = dxl.read_velocity(HandBook.GRIPPER_ID)
        position = dxl.read_position(HandBook.GRIPPER_ID)

        print(f"  velocity={last_velocity:+6d}  position={position:+8d}")

        if abs(last_velocity) < HandBook.VELOCITY_THRESHOLD:
            break

        time.sleep(HandBook.DXL_MONITOR_INTERVAL_SEC)

    last_position = dxl.read_position(HandBook.GRIPPER_ID)
    dxl.disable_torque(HandBook.GRIPPER_ID)

    result = {
        "position": int(last_position),
        "velocity": int(last_velocity),
        "reason": "velocity_stopped",
    }

    print(f"[GRASP RESULT] {result}")

    return result


def open_until_width_verbose(
    dxl,
    width_mm: float,
    gravity: bool = False,
    timeout_sec: float = 3.0,
    target_position: int | None = None,
) -> dict:
    """
    HandBook.open_until_width()と同じ目標位置計算を行う。

    target_positionを指定した場合は、幅からの計算結果(現在位置+d_step)を
    使わず、その絶対位置(step)へ開く(CLOSE〜FULL_OPENの範囲に制限)。

    HandBook.open_until_width()自体は目標を書き込んだら即returnする
    (完了を待たない非同期的な関数)ため、ここでは実際に動作が終わる
    (速度がしきい値未満になる)まで監視し、毎サンプル速度・位置を表示する。
    一度しきい値以上(=本当に動いている)を観測するまでは停止判定しない
    (動き始める前の速度0を誤って「止まった」と判定しないため)。
    """
    requested_width = float(width_mm)
    calibrated_width = HandBook.calib_width(requested_width)

    dxl.enable_torque(HandBook.GRIPPER_ID)

    asin_value = (
        (calibrated_width + 20) / 80
        - HandBook.GRIPPER_THETA_0
    )
    d_theta = HandBook.GRIPPER_GR * math.asin(asin_value)
    d_step = int(d_theta * HandBook.GRIPPER_R2S + HandBook.GRIPPER_BL)

    curr_pos = dxl.read_position(HandBook.GRIPPER_ID)

    if target_position is not None:
        des_pos = max(
            HandBook.GRIPPER_CLOSE,
            min(int(target_position), HandBook.GRIPPER_FULL_OPEN),
        )
    elif gravity:
        des_pos = max(
            HandBook.GRIPPER_CLOSE,
            min(
                curr_pos + d_step - HandBook.GRIPPER_BL,
                HandBook.GRIPPER_FULL_OPEN,
            ),
        )
    else:
        des_pos = max(
            HandBook.GRIPPER_CLOSE,
            min(curr_pos + d_step, HandBook.GRIPPER_FULL_OPEN),
        )

    print(
        "[OPEN WIDTH] "
        f"requested_width={requested_width:.3f}, "
        f"calibrated_width={calibrated_width:.3f}, "
        f"current_position={curr_pos}, "
        f"desired_position={des_pos}"
    )

    dxl.write_position(HandBook.GRIPPER_ID, des_pos)
    time.sleep(0.05)

    deadline = time.monotonic() + float(timeout_sec)
    last_velocity = None
    was_moving = False

    while True:
        if time.monotonic() > deadline:
            raise RuntimeError("open_until_width_verbose timeout")

        last_velocity = dxl.read_velocity(HandBook.GRIPPER_ID)
        position = dxl.read_position(HandBook.GRIPPER_ID)

        print(f"  velocity={last_velocity:+6d}  position={position:+8d}")

        is_below = abs(last_velocity) < HandBook.VELOCITY_THRESHOLD
        # 既に目標付近にいる場合(動く必要がない場合)も完了とみなす
        at_target = (
            abs(position - des_pos) <= HandBook.POSITION_THRESHOLD
        )

        if not is_below:
            was_moving = True
        elif was_moving or at_target:
            break

        time.sleep(HandBook.DXL_MONITOR_INTERVAL_SEC)

    last_position = dxl.read_position(HandBook.GRIPPER_ID)

    result = {
        "position": int(last_position),
        "velocity": int(last_velocity),
        "target": int(des_pos),
    }

    print(f"[OPEN WIDTH RESULT] {result}")

    return result


def main():
    hand = None

    try:
        hand = HandBook.init_dynamixels()

        # ===== STEP 1: 目標-50000で、速度のみを根拠に完全に閉じる =====
        #input("\n[STEP 1] Enterで、目標-1000で完全に閉じます")
        #print("[STEP 1] close_until_stall(target=-1000)...")
        #close_until_stall(hand, -500)

        cycle = 0
        while True:
            cycle += 1
            input(
                f"\n[CYCLE {cycle}] Enterで "
                "開放→把持→開放→閉じる を実行:"
            )

            # ===== 各サイクルの最初に必ず開放する =====
            # (前サイクルの最後は閉じた状態で終わるため、
            #  サイクルの先頭で開放しないと閉じた状態から
            #  さらに閉じようとしてしまう)
            print("[CYCLE] open_until_width (0回目: 開放、位置6200step固定)...")
            open_until_width_verbose(hand, 15.0, gravity=False, target_position=6200)

            input("Enterで閉じます: ")
            print("[CYCLE] grasp (1回目: 把持)...")
            result_1 = grasp_verbose(hand)
            print(f"[CYCLE] grasp result: {result_1}")
            print(
                f"[CYCLE] position = "
                f"{hand.read_position(HandBook.GRIPPER_ID)}"
            )

            input("Enterで開放します: ")
            print("[CYCLE] open_until_width (開放、位置6200step固定)...")
            open_until_width_verbose(hand, 15.0, gravity=False, target_position=6200)

            input("Enterで閉じます: ")
            print(
                "[CYCLE] grasp (2回目: 閉じる、"
                "現在位置からpos.gripper.margin分閉じ方向へ押し込み、"
                "速度検知のみで停止)..."
            )
            result_2 = grasp_verbose(hand)
            print(f"[CYCLE] grasp result: {result_2}")
            print(
                f"[CYCLE] position = "
                f"{hand.read_position(HandBook.GRIPPER_ID)}"
            )

            print(
                f"[CYCLE {cycle}] position差分 "
                f"(閉じる1回目 - 閉じる2回目) = "
                f"{result_1['position'] - result_2['position']}"
            )

    except KeyboardInterrupt:
        print("\n[STOPPED] interrupted")

    finally:
        if hand is not None:
            try:
                hand.disable_torque(HandBook.GRIPPER_ID)
                hand.close_port()
            except Exception as exc:
                print(f"[CLEANUP ERROR] {exc}")


if __name__ == "__main__":
    main()
