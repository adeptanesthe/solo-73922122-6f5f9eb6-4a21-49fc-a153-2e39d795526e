#!/usr/bin/env bash
# 端到端演示：登记 -> 试换（会换号，驳回）-> 试换（安全，确认生效）-> 失效校验
# 用法：先 docker compose up -d，再 bash examples/demo.sh
set -euo pipefail
BASE="${BASE:-http://localhost:8000}"
here="$(cd "$(dirname "$0")" && pwd)"

echo "== 1. 登记 4 块参考色板（2~16 块） =="
curl -s -X PUT "$BASE/boards" -H 'Content-Type: application/json' \
  -d @"$here/boards.json" | python3 -m json.tool

echo "== 2. 登记在用色样 Lab 闭区间 =="
curl -s -X PUT "$BASE/samples" -H 'Content-Type: application/json' \
  -d @"$here/samples.json" | python3 -m json.tool

echo "== 3. 试换会引起换号的移动（预期 can_confirm=false，附复核坐标） =="
risky=$(curl -s -X POST "$BASE/trials" -H 'Content-Type: application/json' \
  -d @"$here/trial_change.json")
echo "$risky" | python3 -m json.tool
risky_id=$(echo "$risky" | python3 -c "import json,sys; print(json.load(sys.stdin)['trial_id'])")

echo "== 4. 确认该试算（预期 applied=false，现用板库不变） =="
curl -s -X POST "$BASE/trials/$risky_id/confirm" | python3 -m json.tool

echo "== 5. 试换安全的小幅移动（预期 can_confirm=true） =="
safe=$(curl -s -X POST "$BASE/trials" -H 'Content-Type: application/json' \
  -d @"$here/trial_safe.json")
echo "$safe" | python3 -m json.tool
safe_id=$(echo "$safe" | python3 -c "import json,sys; print(json.load(sys.stdin)['trial_id'])")

echo "== 6. 确认安全试算（预期 applied=true，色号沿用） =="
curl -s -X POST "$BASE/trials/$safe_id/confirm" | python3 -m json.tool
curl -s "$BASE/boards" | python3 -m json.tool
