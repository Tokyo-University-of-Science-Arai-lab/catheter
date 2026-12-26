"""グリッパ(ID=1)を、実行時に指定した開口幅[mm]まで開かせるスクリプト。

xArm等は使わず、ハンド単体でopen_until_width()の動作を確認するために使う。

open_until_width()の目標位置計算は「現在位置からの相対計算」
(curr_pos + d_step)になっており、呼ばれる前に閉じている(基準位置にいる)
ことを前提にした設計(本番コードでもgrasp()等で閉じた直後に呼ばれている)。
そのため、このスクリプトも毎回grasp()で閉じ直した後にopen_until_width()
を呼ぶ。閉じ直さないと、呼ぶたびに基準がズレて開く方向にずれていく。

    python3 -m Dynamixel_win_pro_hand_book.test_gripper_open_width
"""
import Dynamixel_win_pro_hand_book.HandBook_Retrieval as HandBook


def main():
    hand = None

    try:
        hand = HandBook.init_dynamixels()

        while True:
            raw = input("\n開口幅[mm]を入力(Ctrl+Cで終了): ").strip()

            try:
                width_mm = float(raw)
            except ValueError:
                print("数値を入力してください")
                continue

            print("[CLOSE] grasp()で基準位置まで閉じます...")
            grasp_result = HandBook.grasp(hand)
            print(f"[CLOSE] grasp result: {grasp_result}")

            print(f"[OPEN] open_until_width(width={width_mm:.1f}mm)...")
            hand = HandBook.open_until_width(hand, width_mm, gravity=False)
            print("[OPEN] 完了")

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
