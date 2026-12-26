"""グリッパ(ID=1)だけを閉じる単体確認用スクリプト。

xArm・SP_ROT・SP_LINは一切動かさない。HandBook_Retrieval.grasp()を
そのまま呼ぶので、本番の「把持」動作(速度停止検出のみで判定)と同じ。

    python3 -m Dynamixel_win_pro_hand_book.close_gripper
"""
import Dynamixel_win_pro_hand_book.HandBook_Retrieval as HandBook


def main():
    hand = None

    try:
        hand = HandBook.init_dynamixels()

        print("[CLOSE] grasp()...")
        result = HandBook.grasp(hand)
        print(f"[CLOSE] result: {result}")
        print(f"[CLOSE] position = {hand.read_position(HandBook.GRIPPER_ID)}")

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
