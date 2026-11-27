#!/usr/bin/env bash
# 端到端演示：登记 -> 宽区间试换 -> 收窄区间再试换（复用上次试算）-> 确认/驳回
# 用法：先 docker compose up -d，再 bash examples/demo.sh
set -euo pipefail
BASE="${BASE:-http://localhost:8000}"
here="$(cd "$(dirname "$0")" && pwd)"

echo "== 1. 登记 4 块参考色板（2~16 块） =="
curl -s -X PUT "$BASE/boards" -H 'Content-Type: application/json' \
  -d @"$here/boards.json" | python3 -m json.tool

echo "== 2. 登记在用色样 Lab 闭区间（宽区间） =="
curl -s -X PUT "$BASE/samples" -H 'Content-Type: application/json' \
  -d @"$here/samples_wide.json" | python3 -m json.tool

echo "== 3. 宽区间下试换（无参照，完整求解；记录 lp_calls） =="
wide=$(curl -s -X POST "$BASE/trials" -H 'Content-Type: application/json' \
  -d @"$here/trial_change.json")
echo "$wide" | python3 -m json.tool
wide_calls=$(echo "$wide" | python3 -c "import json,sys; print(json.load(sys.stdin)['lp_calls'])")

echo "== 4. 收窄色样区间（会作废上面待确认的试算） =="
curl -s -X PUT "$BASE/samples" -H 'Content-Type: application/json' \
  -d @"$here/samples_narrow.json" | python3 -m json.tool

echo "== 5. 同一块板、同一试换参数再试换（参照上次试算，增量求解） =="
narrow=$(curl -s -X POST "$BASE/trials" -H 'Content-Type: application/json' \
  -d @"$here/trial_change.json")
echo "$narrow" | python3 -m json.tool
narrow_calls=$(echo "$narrow" | python3 -c "import json,sys; print(json.load(sys.stdin)['lp_calls'])")

echo "== 线性规划调用次数：宽区间 ${wide_calls} 次 -> 收窄后 ${narrow_calls} 次 =="

echo "== 6. 试换安全的小幅移动（预期 can_confirm=true） =="
safe=$(curl -s -X POST "$BASE/trials" -H 'Content-Type: application/json' \
  -d @"$here/trial_safe.json")
echo "$safe" | python3 -m json.tool
safe_id=$(echo "$safe" | python3 -c "import json,sys; print(json.load(sys.stdin)['trial_id'])")

echo "== 7. 确认安全试算（预期 applied=true，色号沿用） =="
curl -s -X POST "$BASE/trials/$safe_id/confirm" | python3 -m json.tool
curl -s "$BASE/boards" | python3 -m json.tool
