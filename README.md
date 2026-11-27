# 釉面质检标准色板换板 API

更换磨损标准色板时，必须保证在用色样沿用原色号。本服务登记 2~16 块参考色板
（编号、色号、Lab 坐标）和在用色样的 Lab 三轴闭区间，支持“试换一块板 → 全量
分析区间内可能的色号变化 → 确认/驳回”的流程。

## 判定规则

- 最近板：欧氏距离最小；**同距取编号较小者**。
- 试换：一次只改一块板的坐标（色号默认沿用，也可显式指定）。
- 找全闭区间内所有可能的 `旧色号 → 新色号` 变化，每种附一个区间内复核坐标。
- **不逐点采样**：距离平方比较展开后为线性半空间约束，与盒子约束一起构成 3 维
  线性规划，用 `scipy.optimize.linprog`（HiGHS）判定可行域；可行解即复核坐标，
  再按欧氏距离+编号平局规则重算复核，保证坐标真实对应所述变化。
- 整个区间（多件色样时为所有区间）都不会换号，`can_confirm=true` 才可确认。
- 确认失败不修改板库，沿用现用板库。
- 板库或区间任何更新都会推进版本号，`active` 试算标记为 `discarded`，确认时
  再次校验版本，旧试算一律作废需重新试换。
- 求解在锁外进行：求解期间仍可登记板库/色样；若登记推进了版本号，本次试算
  不登记并返回 HTTP 409，提示重试。

## 区间收窄后的增量试算

`POST /trials` 开算时以“最近一次成功登记的试算”为参照，参考其逐件色样的判定
记录。只有同时满足以下条件才启用增量复用，否则按现有规则完整求解：

- 参照就是最近一次登记的那次试算（允许它已被后续登记标为 `discarded`）；
- 板库完全没变（编号、色号、坐标都相同）；
- 试换参数完全没变（同一块板、同一新坐标、同一新色号）。

对每件色样：

- 若当前区间**未被参照区间完全包含**（区间放宽、平移或新增色样），该件完整求解；
- 若当前区间包含于参照区间，则按板对 `(旧板, 新板)` 复用：
  - 参照中已判定不可行的板对，新盒更小仍不可行，**直接跳过**；
  - 参照中可行且复核坐标仍落在当前区间内的，**直接沿用坐标**；
  - 参照中可行但复核坐标落到区间外的，只有当该对构成色号变化时才**重新做
    线性规划**；色号未变的板对不需要复核坐标，直接跳过。
- 所有换号按 `(旧色号, 新色号)` 跨色样去重；返回的复核坐标保证落在该色样
  **当前**区间内，并再次按最近板 + 编号平局规则复核。
- 试算响应新增 `reference_trial_id`（参照的试算，无参照为 `null`）、`lp_calls`
  （本次实际线性规划调用次数）、`reused_witnesses`、`skipped_pairs`，便于对照
  收窄前后的开销。

完整求解一件 N 块板的色样最多调用 `2 * N * (N - 1)` 次线性规划（每对先判可行、
再求严格内点）；收窄后通常只剩少量“失去复核坐标且构成换号”的板对需要重算。

## 启动（Docker Compose）

```bash
docker compose up --build
# 服务位于 http://localhost:8000，文档 http://localhost:8000/docs
```

## 请求示例

```bash
BASE=http://localhost:8000

# 1. 登记色板（2~16 块，编号唯一）
curl -s -X PUT $BASE/boards -H 'Content-Type: application/json' \
  -d @examples/boards.json

# 2. 登记在用色样的 Lab 闭区间（宽区间）
curl -s -X PUT $BASE/samples -H 'Content-Type: application/json' \
  -d @examples/samples_wide.json

# 3a. 试换（会引起换号的移动；宽区间下完整求解）
curl -s -X POST $BASE/trials -H 'Content-Type: application/json' \
  -d @examples/trial_change.json

# 3a-2. 收窄区间后用同样的试换再算：参照上次试算，仅补算失去复核坐标的板对
curl -s -X PUT $BASE/samples -H 'Content-Type: application/json' \
  -d @examples/samples_narrow.json
curl -s -X POST $BASE/trials -H 'Content-Type: application/json' \
  -d @examples/trial_change.json

# 3b. 试换（安全的小幅移动）
curl -s -X POST $BASE/trials -H 'Content-Type: application/json' \
  -d @examples/trial_safe.json

# 4. 确认（把 <id> 换成返回的 trial_id；会换号时返回 applied=false，板库不变）
curl -s -X POST $BASE/trials/<id>/confirm
```

## 端点一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/health` | 健康检查与当前板库版本号 |
| PUT | `/boards` | 整库登记 2~16 块色板 |
| POST | `/boards` | 新增/更新单块色板 |
| DELETE | `/boards/{id}` | 删除色板（至少保留 2 块） |
| GET | `/boards` | 查看现用板库 |
| PUT | `/samples` | 整库登记色样区间 |
| POST | `/samples` | 新增/更新单件色样区间 |
| DELETE | `/samples/{id}` | 删除色样 |
| GET | `/samples` | 查看色样区间 |
| POST | `/trials` | 试换一块板，返回全部潜在换号与复核坐标 |
| GET | `/trials`、`/trials/{id}` | 查看试算（含 active/discarded/applied 状态） |
| POST | `/trials/{id}/confirm` | 确认换板；有换号或试算已失效则驳回 |

数据保存在进程内存中，重启即清空（本版无持久化，见“待完成事项”）。

`examples/demo.sh` 会依次完成：宽区间试换 → 收窄区间再试换 → 对照两次
`lp_calls` → 安全试换并确认生效。

## 本地开发 / 测试

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest httpx
pytest -q
python tests/fuzz_geometry.py       # LP 与细网格真值交叉核对
python tests/fuzz_incremental.py    # 增量复用与完整求解逐项一致
uvicorn app.main:app --reload
```
