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

# 2. 登记在用色样的 Lab 闭区间
curl -s -X PUT $BASE/samples -H 'Content-Type: application/json' \
  -d @examples/samples.json

# 3a. 试换（会引起换号的移动）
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

## 本地开发 / 测试

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt pytest httpx
pytest -q
uvicorn app.main:app --reload
```
