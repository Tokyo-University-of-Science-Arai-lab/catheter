#!/usr/bin/env bash
# 取り出し対象を番号で指定して、手動テスト用に必要な3トピックを
# まとめてpublishする。
#
# 使い方: ./pub_retrieval_index.sh <book_index>
#   book_index は master JSON (master_catheter_0911.json など) の0始まりの番号
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "使い方: $0 <book_index>" >&2
    exit 1
fi

INDEX="$1"

ros2 topic pub --once /retrieval_stage std_msgs/msg/String "{data: 'IDLE'}"
ros2 topic pub --once /retrieval_book_index std_msgs/msg/Int32 "{data: $INDEX}"
ros2 topic pub --once /retrieval_container_offset_mm std_msgs/msg/Float32 "{data: 0.0}"
