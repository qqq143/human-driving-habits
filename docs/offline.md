# CSV 分析、数据格式与画像存储

本说明对应基础离线分析与 SQLite 画像。跨行程协议见 [evaluation.md](evaluation.md)，各轮实际状态见 [status.md](status.md)。

## SQLite 数据库与版本规则

主界面默认导入真实数据；合成夹具位于“实验报告 → 演示与测试”。

默认文件是 **`data/runtime/profiles.sqlite3`**。首次打开页面自动创建目录和空库；点击保存按钮才写入画像。使用 Python 标准库 `sqlite3`，没有新增第三方依赖。运行数据库及 SQLite 的 WAL／SHM／journal 文件均被 Git 忽略。

可以在侧栏“高级设置”修改数据库路径，或启动前配置环境变量：

```powershell
# 从仓库根目录运行
$env:DRIVEDNA_DB_PATH = 'data/runtime/my_profiles.sqlite3'
.\.venv\Scripts\python.exe -m streamlit run app.py
```

相对路径以项目目录为基准。侧栏选择的路径在当前浏览器会话有效；重启后要恢复同一库，请再次选择同一路径，或每次启动都设置上述环境变量。未设置环境变量时使用默认路径。运行中备份使用 `sqlite3.Connection.backup()`；直接复制数据库文件前应关闭全部数据库连接。

- 用户身份由 `(dataset_id, driver_id)` 联合确定，不同来源中的同名驾驶员相互隔离。
- 每个用户从 v1 开始。界面保存不同结果会追加版本，并设为当前查看版本；程序使用 `select_current=False` 保存候选时保持原指针。历史画像内容保持不可变；版本详情可下载为 JSON。
- 去重比较完整画像、来源、算法描述、算法版本和 JSON 格式版本；忽略本次重新计算的生成时间以及字典键顺序。同一组行程交换导入顺序也会得到相同结果。来源路径、数据修订、参数或内容改变会保留为新版本。
- 重复保存返回原版本，不增版，也不覆盖手动选择的当前版本。预览历史版本不改变当前版本，必须点击切换按钮。
- 回滚只修改当前查看指针：例如已有 v1、v2，回滚到 v1 后保存新结果会产生 v3。所有历史版本仍可读取。
- 每个版本保存原画像、适用场景、来源行程与文件哈希、有效样本量和时长、合成标记、生成时间、保存时间、算法版本与画像版本。时间存为 UTC，界面明确标注。
- 保存与切换均使用 SQLite 事务；校验失败、写入异常或不存在的目标版本不会留下孤立用户、半条版本或错误的当前指针。

**“当前版本”只用于离线展示，不代表已经通过驾驶验证。** 当前数据库保存画像和来源证据，不保存原始逐行曲线；曲线查看仍由 CSV 分析入口提供。

## 从保存到重启恢复、版本回滚

1. 启动页面，选择“实验报告 → 演示与测试 → 合成数据演示”，再选择 `synthetic-drivedna-fixture` 中的 `fixture_driver_a`。
2. 打开“驾驶画像与行程对比”页签，点击“保存当前驾驶员画像”。首次保存显示 v1。再次点击会提示相同结果已存在。
3. 切换到“驾驶画像 → 已保存画像”，选择该用户，查看当前版本、样本量、历史列表及版本详情。
4. 用 `Ctrl+C` 停止启动终端，重新执行启动命令，再刷新网页。使用同一数据库路径，会直接恢复已保存用户和当前查看版本，无需重新导入 CSV。
5. 要用夹具产生另一个版本，回到“驾驶画像 → 导入驾驶记录”，选择“本地 index.csv”，填写路径 `fixtures/drivedna_sample/index.csv`；数据集标识填 `synthetic-drivedna-fixture`，数据版本填 `fixture-v1`，勾选“这些数据是合成测试夹具”，把“跟车统计速度下限”改为 `2.0`，点击读取并分析。选择同一驾驶员后保存，得到 v2。
6. 回到“驾驶画像 → 已保存画像”，在“查看历史版本”中选择 v1，再点击“切换为当前查看版本”。顶部当前版本变为 v1，v2 仍在历史列表中。重启后该选择继续保留。
7. 如需验证回滚后继续更新，再用相同来源与驾驶员、不同的分析结果保存，例如将上述门槛改为 `3.0`，新版本编号为 v3。也可随时选择 v2 并切换回来。

上述步骤全程使用合成数据，只验证功能。真实数据使用自己的明确来源、匿名身份和版本信息，验收情况单独记录。

程序接口位于 `drivedna_offline.memory`：`ProfileStore` 提供 `save_profile`、`list_users`、`get_current`、`get_version`、`list_versions`、`set_current`，支持 `with ProfileStore(path) as store` 自动关闭连接。保存单个 `profiles['drivers'][i]` 时，同时传入 `analysis=profiles['analysis']` 和 `profile_schema_version=profiles['schema_version']`。第一轮旧 JSON 没有算法／生成时间元数据，请重新分析原 CSV 生成本轮格式后保存，不自动编造缺失元数据。

## 导入自己的数据

“驾驶画像 → 导入驾驶记录”提供“上传 CSV”和“本地 index.csv”两种入口。上传可选择多个行程，每个文件必须填写来源提供的驾驶员 ID、行程 ID；同一驾驶员使用相同 ID。身份不会从车辆或文件名猜测。修改配置后点击分析按钮；分析失败会清除旧结果，避免误读。

单个行程的命令行示例（替换示例 ID 与数据版本）：

```powershell
.\.venv\Scripts\python.exe -m drivedna_offline.cli --csv data\raw\drivedna_sample\Dataset\TESLA_MODEL_X\driver_078\drive_204.csv --driver-id driver_078 --session-id drive_204 --vehicle-id TESLA_MODEL_X --dataset-revision YOUR_REVISION --speed-unit "m/s" --time-unit s --distance-unit m --output outputs\real_trip
```

批量读取 DriveDNA-Sample 目录：

```powershell
.\.venv\Scripts\python.exe -m drivedna_offline.cli --index data\raw\drivedna_sample\index.csv --dataset-revision YOUR_REVISION --output outputs\real_batch
```

目录应为：

```text
data/raw/drivedna_sample/
  index.csv
  Dataset/<car_model>/<driver>/<drive>.csv
```

索引需要 `car_model,driver,drive,csv_schema`；支持 `drivedna_v1`、`legacy_gnss_removed`。`video_s,csv_s,csv_hz` 可选并保留，若有视频结束时间则报告超出覆盖范围的信号。不会下载或读取视频。

字段根据 [DriveDNA-Sample 官方说明](https://huggingface.co/datasets/HenryYHW/DriveDNA-Sample) 对接，完整格式与旧格式分开处理：

| 输入列 | 处理 |
|---|---|
| `time_s`、`vEgo` | 完整格式必需，转换为秒与 m/s |
| `t`、`vEgo` | 旧格式必需；仍保留原始时钟 |
| `is_human` | 数值 1 为人工，0 为自动，其余或缺失为 unknown |
| `leadOne_status`、`leadOne_dRel` | 前车有效性和距离，缺失时不推算跟车间隔 |
| `leadOne_vRel` | 保留来源符号约定；与 `vEgo` 使用同一声明速度单位 |
| `aEgo` 及其他原始通道 | 保留供核查，派生加速度单独存储 |

CSV 使用 UTF-8（支持 BOM），逗号分隔，必须有唯一表头及一致列数。缺必要时间或速度列会报错；可选字段缺失会记录且对应特征为 `null`。旧格式缺少人工掩码时，可查看原始曲线，但不会把样本算作人工驾驶。规范／派生字段与原始列重名时拒绝导入，防止覆盖原始信号。

速度单位支持 `m/s`、`km/h`；时间支持 `s`、`ms`；距离支持 `m`、`cm`，均须显式声明。默认按 SI 单位读取。速度超出 `[0,90] m/s` 的采样会标记并排除；范围检查**不能识别所有错误的单位声明**，真实数据验收必须核对来源单位。相同数据集内重复行程身份或重复 CSV 内容会报错，避免重复计入证据。

## 特征与画像的计算约定

- 不排序、不插值、不压缩时间；非数值／非有限时间、负时间、重复或回退时间、无效速度、自动／未知控制采样不进入画像。时间回退后，超过此前最高时间才恢复有效序列。
- 默认相邻时间差超过 `0.5 s` 即断段，比较允许 `1e-9 s` 浮点误差。无效采样或控制切换也断段，段首加速度缺失，前两点无法计算 jerk。
- `accel_mps2 = Δspeed_mps / Δt`，`jerk_mps3 = Δaccel_mps2 / Δt`，均为连续人工片段内的后向差分，无平滑。正加速度与负加速度绝对值分别统计；基础统计不区分正常与紧急事件；第十轮另有明确标注的常规事件代理，见 [情境规则](../drivedna_offline/contextual/events.py)。
- `headway_s = lead_distance_m / speed_mps`，要求人工采样有效、前车明确有效、距离有限且大于零、速度严格大于默认 `1 m/s`。停车时单独统计有效前车距离。
- 每个统计量保留单位、`n`、有效时长、有效行程数、均值、最小／最大值、p10／p50／p90。时长只累加同片段且两端均支持该指标的间隔，不包含缺口。画像聚合重新计算全部有效采样的分位数，不平均行程分位数。
- 分布按采样等权，不是时间加权；相邻帧不视为独立证据。30 个采样、驾驶员 2 个有效行程是展示状态的工程门槛，不是统计置信度或真实验收标准。每项指标还有自己的缺样本状态。
- 来源按数据集命名空间隔离；JSON 保留各行程文件哈希、缺失信息、质量报告、有效片段起止原始行号／时间。没有证据的道路、天气等场景为 unknown，不生成风格标签或乘坐偏好。缺值使用标准 JSON `null`，不写 NaN / Infinity。
- 同一用户的行程按明确 `session_id` 稳定排序后聚合，避免导入顺序造成浮点尾差和重复版本；行程内部的原始采样顺序不变。分析元数据保留 `algorithm_version` 与 `generated_at_utc`。

界面可以切换驾驶员和行程，比较各行程统计，缩放曲线、查看逐行排除原因并下载 JSON / CSV。为控制页面开销，曲线每次最多展示 5,000 条采样，画像始终使用完整导入数据。曲线在缺口和控制切换处断开。


## 分析与导出

在项目根目录运行：

```powershell
.\.venv\Scripts\python.exe -m drivedna_offline.cli --demo --output outputs\demo
```

此命令只使用明确标注的合成夹具。真实记录使用上方 `--csv` 或 `--index`，显式填写来源、身份、版本和单位。导出 `profiles.json`、`quality_report.json`、`source_manifest.json` 及逐行特征 CSV；重复使用相同输出目录会覆盖同名文件，不同分析应选择不同目录。

## 跨行程验证

```powershell
.\.venv\Scripts\python.exe -m drivedna_offline.evaluation.cli --demo --inventory-only
.\.venv\Scripts\python.exe -m drivedna_offline.evaluation.cli --demo --output outputs\evaluation
```

输出目录为 `outputs/evaluation/<实验ID>/`，包括整趟划分、来源清单、冻结画像与逐用户／行程比较。用打印出的 `split_manifest.json` 路径传给 `--split-manifest` 可重放划分。真实数据使用 `--index data\raw\drivedna_sample\index.csv`，先核对来源、单位及独立行程。方法、排除条件和匹配局限见 [评估协议](evaluation.md)。

页面查看已生成报告。这里的统计一致性评价不启用驾驶策略，第五轮以后的冻结训练／验证／测试角色也不得因新分析而重新分配。
