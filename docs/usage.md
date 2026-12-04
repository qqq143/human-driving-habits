# 使用指南：从下载到验证

这份指南对应 **R20 / 0.6.0** 的公开源码。首次使用可以直接跑仓库自带的合成样例，验证数据导入、画像生成、保存与跨行程评估。历史 Model 3 和 CARLA 复现需要另外取得外置资源。

## 1. 下载并找到项目入口

1. 打开 [项目 GitHub 首页](https://github.com/qqq143/human-driving-habits)，选择 **Code → Download ZIP**。
2. 完整解压 ZIP。进入同时含有 `app.py`、`pyproject.toml`、`requirements-lock.txt` 和 `fixtures/` 的目录。
3. 从该目录打开 **PowerShell**。例如将解压位置替换为你的实际路径：

```powershell
Set-Location -LiteralPath 'C:\Projects\human-driving-habits-main' -ErrorAction Stop
Get-Item .\app.py, .\requirements-lock.txt, .\fixtures
```

GitHub 首页提供源码和样例文件。运行下方命令后，Streamlit 应用在本机浏览器打开。两者的访问地址和用途如下。

| 入口 | 用途 |
| --- | --- |
| GitHub 仓库 | 浏览源码、下载 ZIP、查看示例 CSV 和 R20 归档 |
| 本地 `http://127.0.0.1:8501` | 导入驾驶记录、查看曲线、生成或保存画像 |
| PowerShell 命令行 | 批量生成特征和画像、按整趟行程评估、核对机器可读产物 |

## 2. 安装并启动本地界面

公开归档的锁文件按 **Windows x64 / CPython 3.13.15** 验证。首次使用建议从该环境开始。下面用 Windows Python 启动器 `py` 建立独立环境，后续命令用环境里的解释器，PowerShell 无需执行激活脚本。

```powershell
py -3.13 --version
py -3.13 -m venv .venv
if ($LASTEXITCODE -ne 0) { throw '虚拟环境创建失败，请核对 Python 3.13 是否已安装。' }

$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt -e .
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败，请查看上方第一条安装错误。' }
& $py -m pip check
```

如果系统只有 `python` 命令，先执行 `python --version`，确认指向预期版本，再用 `python -m venv .venv` 替代创建命令。依赖检查通过后启动：

```powershell
& $py -m streamlit run app.py --server.address 127.0.0.1
```

保持终端运行，在浏览器打开 [本地界面](http://127.0.0.1:8501)。可以在运行终端按 `Ctrl+C` 停止服务。如果另开 PowerShell 执行后续命令，先进入同一个项目根目录，再设置 `$py = '.\.venv\Scripts\python.exe'`。

## 3. 在网页跑通第一次画像

1. 在侧栏进入 **实验报告 → 演示与测试 → 合成数据演示**。
2. 选择合成驾驶员 `fixture_driver_a`，再选择 `fixture_drive_001`。查看车速曲线、样本质量和行程统计。
3. 在 **原始与计算曲线** 页签点 **下载当前行程完整特征 CSV**，获得 `drive_features.csv`。打开后应看到时间、速度、有效采样标记及可计算的派生特征。缺少有效前车资料时，跟车时距应保持缺失。
4. 在 **驾驶画像与行程对比** 页签点 **保存当前驾驶员画像**。如果使用新建的空数据库，首次保存后应看到版本 `v1`。
5. 转到 **驾驶画像 → 已保存画像**，核对驾驶员、数据来源、样本量和当前版本。可在此下载所选版本的 JSON。
6. 停止并重启 Streamlit，使用同一个 SQLite 路径，再次进入 **已保存画像**。确认刚才保存的版本仍可打开。默认数据库是 `data/runtime/profiles.sqlite3`，侧栏的 **高级设置**可查看或更改路径。

这一步应看到 **3 趟合成行程、2 位驾驶员**。A 有 2 趟，B 有 1 趟。界面用于演示分析和保存流程。 [样例盘点](data_inventory.md) · [画像版本与回滚](offline.md)

## 4. 运行整趟留出评估并核对

### 网页方式

1. 进入 **实验报告 → 仿真与验证 → 跨行程画像验证**。
2. 选择 **专用合成测试夹具**。保持每人留出原始行程数为 `1`，把重放清单路径留空，点 **冻结划分并评估**。
3. 在 **整趟行程划分** 核对 A、B 各有两趟建模和一趟留出。在 **逐用户、逐行程对比** 选择 A 的 `trip_003`，指标选 **有效跟车间隔中位数**，再切换到 B 的 `trip_003`，对照下方结果。
4. 点 **下载对比 CSV** 或 **下载报告 Markdown** 可带走结果。点 **保存独立评估报告** 可在本机保存完整报告和冻结划分。

### 命令行方式

在仓库根目录打开 PowerShell，运行两项检查。每条成功命令应返回退出码 `0`。

```powershell
$py = '.\.venv\Scripts\python.exe'

& $py -m drivedna_offline.cli --demo --output outputs/usage_demo
if ($LASTEXITCODE -ne 0) { throw '离线画像演示失败。' }

& $py -m drivedna_offline.evaluation.cli --demo --output outputs/usage_evaluation
if ($LASTEXITCODE -ne 0) { throw '跨行程评估演示失败。' }

Get-ChildItem outputs/usage_demo -File
Get-ChildItem outputs/usage_evaluation -Recurse -Filter report.md
```

按下面的文件和数值判断流程是否跑通：

| 检查 | 产物或位置 | 预期 |
| --- | --- | --- |
| 离线画像 | `outputs/usage_demo/profiles.json`、`quality_report.json`、`source_manifest.json` 和逐行特征 CSV | 3 趟、2 人。每趟 120 行中有 108 行进入人工驾驶统计。 |
| 整趟划分 | CLI 打印的实验目录内的 `split_manifest.json` | A、B 各用 `trip_001` 和 `trip_002` 建模，`trip_003` 留出。C 只有 1 趟，在评估中排除。 |
| 评估结果 | 同目录的 `report.md`、`report.json` 和 `frozen_profiles.json` | `evaluated`，2 趟留出。跟车时距中位数的绝对误差，A 的个人画像约 0.70 秒、统一画像接近 0 秒，B 的个人画像接近 0 秒、统一画像约 0.70 秒。 |

打开 `report.md` 的「分用户、分行程结果」，检查这两条跟车时距结果，与 README 的对比图对应。查看 `split_manifest.json` 可以确认留出行程未参与画像建模。该结果用于确认程序能同时报告改善与退化。 [README 图表](../README.zh-CN.md#可复现样例与实验结果) · [评估协议](evaluation.md)

如果要单独检查网页服务是否能启动，运行以下命令。脚本会启动一个临时本地 Streamlit 进程，检查完毕后停止该进程：

```powershell
& $py scripts/smoke_streamlit.py
Get-Content outputs/verification/runtime_smoke.json
```

预期为 `status: passed`、首页和健康端点均返回 `200`，且 `child_process_stopped` 为 `true`。该检查验证服务可访问。第 3 步的保存和重启操作用于验证交互和数据库。

## 5. 导入自己的驾驶数据

1. 将有权使用的原始记录放在本机仓库的 `data/raw/`。已有 DriveDNA Sample 索引可按 `data/raw/drivedna_sample/index.csv` 组织。
2. 在网页侧栏选择 **驾驶画像 → 导入驾驶记录**。单趟或少量行程使用 **上传 CSV**，成批索引使用 **本地 index.csv**。
3. 确认数据集、驾驶员 ID、行程 ID、车型和数据版本，使用原始记录可核对的身份。不同行程使用不同的行程 ID。确认时间、速度和距离的单位，再开始读取和分析。
4. 先核对时间和车速曲线，再检查人工驾驶有效行数、缺失字段和统计量。确认数据来源后，再导出特征或保存画像。做对比时，以完整原始行程划分建模与留出。

完整格式需要 `time_s` 与 `vEgo`。人工驾驶画像依赖 `is_human` 的有效人工标记。跟车时距还要求可用的前车有效性与距离信号。NGSIM、highD 等其他来源需要先核对字段与单位，并转换或编写适配；缺失的人工控制标记或前车信号应保留为缺失。 [CSV 格式、索引目录和字段规则](offline.md#导入自己的数据)

## 6. 判断验证到了哪一步

| 目标 | 需要什么 | 如何判断 |
| --- | --- | --- |
| 复现 README 的合成行程和画像图 | 公开仓库、主程序依赖、仓库附带的 CSV | 第 3～4 步的样本数、划分和误差与预期一致 |
| 验证自己的数据能导入 | 有权使用的 CSV 或索引、清楚的单位和身份标记 | 质量报告可解释，画像保留来源，留出行程独立 |
| 复现 R20 的 Model 3 历史实验 | CARLA 0.9.15、独立 Python 3.8.10、R18 冻结模型、R19 采集及对应历史归档 | 用历史复现文档核对版本和收据，按该文档执行对应的数值复核或历史回放 |

R20 未产生通过开发门槛的新候选，独立 MPC 验收和 CARLA 闭环均未执行。合成样例、测试和网页冒烟只验证各自的工程流程。 [CARLA 环境与历史复现命令](carla_setup.md) · [R20 归档状态](status.md)

## 常见问题

| 现象 | 检查方法 |
| --- | --- |
| 找不到 `app.py` | 确认终端位于解压后包含 `requirements-lock.txt` 的那一层。 |
| `py -3.13` 或依赖安装失败 | 先核对解释器版本和系统架构，再查看安装日志中第一个报错的依赖。离线主程序和 CARLA 使用独立虚拟环境。 |
| 8501 无法打开 | 确认 Streamlit 终端仍在运行。如果端口被占用，启动命令加 `--server.port 8502`，然后打开 `http://127.0.0.1:8502`。 |
| 看不到跟车时距 | 核对前车是否有效、距离是否为正、车速是否超过跟车统计下限，以及采样是否被标记为人工驾驶。 |
| 保存后找不到画像 | 在 **高级设置**核对数据库路径与之前一致，在 **已保存画像**核对数据集和驾驶员身份。 |
| 历史脚本提示缺文件或哈希不符 | 按历史复现文档取得对应版本的模型、采集和收据。仓库中的合成 CSV 只用于演示。 |
