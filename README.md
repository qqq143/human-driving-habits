# 人类习惯学习与类人驾驶

从人类的完整驾驶行程中学习个体习惯，涵盖起步、跟车、制动、停车和道路保持，并在 CARLA 中对照评估从出发到停稳的类人驾驶行为。

项目关注起步、行驶、跟车、减速和停稳怎样随路况变化，以及这些行为怎样在一次行程中衔接。程序从明确标注的有效人工驾驶片段提取统计量，保留来源、样本量和缺失信号，形成可追溯、可更新的个人画像。画像可保存到本地 SQLite 并查看历史版本。驾驶记录的人工控制标记、时间缺口和前车有效性会影响各项统计能否计算。

研究的验证设计是在同一车型配置、路线、初态和控制约束下，只切换统一策略、正确画像和错配画像。按完整行程留出数据，再按行程和行为报告风格差距、任务完成、跟踪误差、停车误差与碰撞。若某项观测缺失或资产未通过控制门槛，相应结果保留为证据不足或未执行。

## 归档状态

项目开发暂停。本包是 **R20 源码归档**，项目版本为 `0.6.0`。R20 动力学开发完成评分，未选出可冻结候选。历史 MPC 回放使用已记录的仿真状态。新独立 MPC 验收与 CARLA 闭环均未执行，实际接管 0 周期。 [R20 状态和结果边界](docs/status.md)

## 离线安装、样例与测试

`pyproject.toml` 声明主流程支持 Python 3.11+。R20 锁文件和本包的实际验证使用 Windows x64、CPython 3.13.15。以下 PowerShell 命令从解压后的仓库根目录执行。

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-lock.txt -e .
& $py -m drivedna_offline.cli --demo --output outputs/demo
& $py -m drivedna_offline.evaluation.cli --demo --output outputs/evaluation
& $py -m pytest -q tests/test_round18.py tests/test_round19.py tests/test_round20.py
& $py -m pytest -q
& $py scripts/smoke_streamlit.py
& $py -m streamlit run app.py --server.address 127.0.0.1
```

浏览器打开 [本地界面](http://127.0.0.1:8501)，在“实验报告 → 演示与测试”选择合成样例。部分历史验证需要另配原始归档。运行数据写入仓库内的 `outputs/`、`reports/` 和 `data/runtime/`。 [CSV 与 SQLite 使用说明](docs/offline.md) · [整趟留出评估](docs/evaluation.md)

## 数据来源与实验资源

仓库中的 CSV 均为合成测试夹具，用来验证采样、分段、画像和报告。真实数据使用须遵守来源条款。持有合法副本时，将索引和相对目录结构保存在 `data/raw/drivedna_sample/`。 [DriveDNA Sample 数据集说明](https://huggingface.co/datasets/HenryYHW/DriveDNA-Sample) · [基础夹具](fixtures/drivedna_sample/README.md) · [评估夹具](fixtures/evaluation_sample/README.md)

CARLA 服务端、原始采集、R18 模型、R19 归档和更早的训练收据为外置资源。仿真、历史求解与 Python 3.8.10 数值核验各有独立入口。 [CARLA 0.9.15 和外置归档说明](docs/carla_setup.md)

## 使用条件

项目原创代码版权为 © 2026 wen，采用 [PolyForm Noncommercial 1.0.0](LICENSE)。你可以依照许可复现、使用、修改及分发代码。分发时请按许可传递 [版权声明](NOTICE) 和许可条款。超出公开许可范围的商业用途，请联系 wen 另行取得书面授权。 [商用授权咨询](https://github.com/qqq143/human-driving-habits/issues/new)

合成驾驶样例中的既有 CC0-1.0 声明仅适用于明确标明的数据。外部数据、模型、CARLA 和 Python 依赖分别遵循各自的条款。 [第三方与数据声明](THIRD_PARTY_NOTICES.md)

## 引用

在论文、报告或其他研究成果中使用本项目时，请引用以下条目。 [引用文件](CITATION.cff)

> wen. 《人类习惯学习与类人驾驶》［软件］。R20，v0.6.0。https://github.com/qqq143/human-driving-habits
