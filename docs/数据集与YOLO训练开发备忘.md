# 数据集与 YOLO 训练开发备忘

本文记录本仓库里 **Label Studio 导出 → 1280×640 训练集 → Ultralytics 训练 → 结果查看** 的可复用经验，便于下次换标注或换机器时快速接上。

---

## 1. 推荐流水线（一览）

1. 截屏脚本把原始帧落到 `captures/raw_1280_640/`（文件名建议保持 `cap_*.png` 等与标注引用一致）。
2. 在 Label Studio 里按同一套 **类别顺序** 标注，导出 **YOLO 格式** 到 `datasets/game/project-*/`（含 `labels/`、`classes.txt`）。
3. 用 `scripts/build_1280_640_dataset.py` 把 **导出 labels 文件名** 与 **raw_1280_640 图片** 对齐，生成标准 YOLO 目录 `datasets/1280_640/`。
4. 核对 `classes.txt` 行数、`nc`、`names`、标注里 **最大 class id** 一致后，用 `data/1280_640.yaml` 跑 `src/train.py`。

---

## 2. Label Studio 导出文件名规律

导出后的单个标注文件常类似：

`{任务hash}__captures%5Craw_1280_640%5Ccap_20260419_230313_722.txt`

要点：

- `%5C` 是反斜杠 `\` 的 URL 编码，中间段表示 **相对路径**：`captures\raw_1280_640\cap_...`。
- 脚本用固定片段 **`%5Craw_1280_640%5C`** 定位 stem：`cap_20260419_230313_722`，再到 `captures/raw_1280_640/` 下找 `cap_....png`（或 jpg 等）。

若以后截屏目录改名，需同时改 **导出里的路径/前缀** 或改 `build_1280_640_dataset.py` 里的解析规则。

---

## 3. 构建 `datasets/1280_640`

默认：从某次 project 的 `labels/` + `captures/raw_1280_640` 生成数据，**清空**目标下 `images/train|val` 与 `labels/train|val` 后重写（注意会覆盖本地在该目录下的手工改动）。

在项目根执行：

```powershell
.\.venv\Scripts\python.exe scripts\build_1280_640_dataset.py --project datasets\game\<你的project目录名>
```

常用参数：

| 参数 | 含义 |
|------|------|
| `--project` | Label Studio 导出根目录（含 `labels/`、`classes.txt`） |
| `--images` | 原始图目录，默认 `captures/raw_1280_640` |
| `--out` | 输出根目录，默认 `datasets/1280_640` |
| `--val-ratio` | 验证集比例，默认 `0.2` |
| `--seed` | 划分随机种子，默认 `42` |

脚本会打印 **matched / missing**；`missing` 不为空时，优先检查：stem 是否与磁盘上的截图文件名一致、扩展名是否在脚本支持列表内。

---

## 4. `classes.txt` 与 `data/*.yaml` 必须对齐

YOLO 要求 **`nc` = 类别个数**，且 **`names` 的下标** 与标注 txt 里 **第一个数字（class id）** 一致。

实操检查（建议在更新标注后做一次）：

1. **`classes.txt`**：非空行数 = 类别数；第 1 行对应 id `0`，以此类推。
2. **标注文件**：扫一遍所有 `labels/**/*.txt`，最大 class id 应为 **`nc - 1`**。

本仓库当前 `1280_640` 任务里 **`classes.txt` 为 17 行**（扑克牌面 + 地主/大小王等），对应 **`nc: 17`**，id 范围 `0..16`。若 Label Studio 里增删类别，必须同步改 **`datasets/1280_640/classes.txt`（由脚本从 project 复制）** 和 **`data/1280_640.yaml`**，否则训练会 silent 出错或指标不可信。

另：`data/game.yaml` 是另一套 **22 类** 配置，与 **project-3 的 17 类** 不要混用同一套权重做「直接续训」而不改 `nc`。

---

## 5. 训练命令与产物

在项目根：

```powershell
.\.venv\Scripts\python.exe src\train.py --data data\1280_640.yaml --model weights\yolo26m.pt --epochs 50 --batch 8 --name game_1280_640_yolo26m --workers 4
```

- **`--device`**：不填则自动；单机多卡或强制 CPU 时再填。
- **显存**：`batch` / `imgsz` 与模型（`yolo26n` / `yolo26m`）一起调。

产物通常在 `runs/detect/<name>/`：

- `weights/best.pt`、`last.pt`
- `results.csv`：按 epoch 的曲线数据
- `val_batch*_labels.jpg` / `val_batch*_pred.jpg`：可视化 GT 与预测

---

## 6. 指标与「置信度」去哪看

- **每个 epoch / 最终「类级别」质量**：看终端验证表、`results.csv`、训练结束时的 **P、R、mAP50、mAP50-95**（不是单框「可信度」）。
- **每张图每个框的 conf**：需对图片或验证集做 **`predict`**，读 `Results.boxes.conf`，或 CLI `predict` 使用 `save_txt=True`、`save_conf=True`。项目内也可复用 `src/window_yolo_infer.py` 里对 `Results` 的解析逻辑。

---

## 7. 易错点清单（Checklist）

- [ ] 新导出 project 后是否已重新跑 `build_1280_640_dataset.py --project ...`。
- [ ] `matched` 数量是否符合预期；`missing` 是否为零。
- [ ] `classes.txt` 行数、`data/1280_640.yaml` 的 `nc`、标注中 **最大 class id** 三者一致。
- [ ] 训练用的 **`--data`** 是否指向当前任务 yaml（`1280_640` vs `game`）。
- [ ] 小样本时 val 仅几张图，**mAP 波动大**，以趋势与可视化为主，必要时增大验证集或做 k-fold。

---

## 8. 与本备忘相关的路径速查

| 路径 | 说明 |
|------|------|
| `scripts/build_1280_640_dataset.py` | 1280×640 训练集构建脚本 |
| `datasets/1280_640/` | 构建后的 YOLO 数据根目录 |
| `data/1280_640.yaml` | Ultralytics 数据配置 |
| `src/train.py` | 训练入口 |
| `captures/raw_1280_640/` | 与标注文件名对应的原始截图 |

---

文档随流程迭代可继续往本节追加「踩坑记录」与命令示例即可。

---

## 9. 近期新增经验（gen1000_multi / 实时识别）

### 9.1 合成数据：单类 vs 多类要先定清楚

- 若目标是“只检测 `dz`”，则标签只保留 `dz` 一类，其它牌仅作干扰背景。
- 若目标是“多类别识别”，必须把所有贴上的牌都写入标签，并同步更新 `classes.txt` 与 `data.yaml`（`nc`、`names`）。
- 本次多类合成数据为 `datasets/gen1000_multi/`，总计 1000 张（train 900 / val 100），类别从素材目录自动生成。

### 9.2 训练输出目录重复 `runs` 的原因与修正

在 Ultralytics `detect train` 下，默认根目录就是 `runs/detect/`。如果再传 `project="runs"` 或 `project="runs/detect"`，就会得到重复层级，例如：

- `runs/detect/runs/<name>`
- `runs/detect/runs/detect/<name>`

建议：

- 若想输出到 `runs/detect/<name>`，用 `project="."`，`name="<name>"`。
- 若已训练到错误层级，可先复制到正确路径再清理旧目录（避免文件占用导致移动失败）。

### 9.3 GPU 训练与“显存满”处理

- `device=cuda` 与 `device=0` 在单卡机器上等价（都使用第 0 张 GPU）。
- “内存满”多数是显存紧张：模型、`imgsz`、`batch` 共同决定占用。
- 12GB 显存场景下，`yolo26m` 建议从 `batch=8` 起步；若仍紧张可降到 `batch=4`，或把 `imgsz` 从 640 降到 512。
- 多次中断/重启训练后，注意清理残留 `python.exe` 进程，否则显存会被叠加占用。

### 9.4 实时日志出现 `dz dz` 的解释

- `dz dz` 通常不是日志拼接错误，而是该帧模型输出了两个 `dz` 框。
- 当前策略为“不过滤同类重复”，因此会如实显示重复类别。
- 若仅想减少重复出现频率（而非同类去重），可调高 `conf` 或调 `iou` 使 NMS 更严格。
