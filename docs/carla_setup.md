# CARLA 0.9.15 与外置归档

历史仿真使用 Windows x64、CARLA 服务端和客户端 0.9.15、独立 CPython 3.8.10。离线主程序继续使用 Python 3.11+。将官方 Windows 服务端解压到仓库根目录下的 `simulators/CARLA_0.9.15/`，其中应直接包含 `CarlaUE4.exe`。也可以把 `configs/simulation_baseline.json` 复制为本地配置，并更新副本中的 `carla_root`。历史协议和归档收据依赖内容哈希，保留其原始值。 [CARLA 官方发布页](https://github.com/carla-simulator/carla/releases/tag/0.9.15)

```powershell
# $Python38 指向本机独立安装的 64 位 CPython 3.8.10
& $Python38 -m venv .venv-carla-0915
$sim = '.\.venv-carla-0915\Scripts\python.exe'
& $sim -m pip install --require-hashes -r requirements-carla-0915.txt
& $sim -m pip install -r requirements-personal-driving-carla.txt
.\scripts\start_carla.ps1
& $sim scripts/round20.py --help
& $sim scripts/round20.py verify --help
& $sim scripts/round20.py replay-mpc --help
```

## 历史复现所需材料

依据收据向项目归档维护者申请以下原始目录，取得授权后按原相对路径放置。历史脚本会核对目录内清单、模型、采集、配置和部分源码的字节级 SHA-256。实际需要的传递依赖以各清单中绑定的路径为准。R19 旧版本收据还需对应的历史源码快照。

| 材料 | 归档识别方式 |
|---|---|
| R18 Model 3 冻结模型及其历史确认 | `reports/round18/freeze_20261126T074051.376339Z_c2445060` 与同轮 `confirm_20261126T074430.150979Z_3e4d7939`，绑定见 [R19 配置](../configs/round19.json) |
| R19 固定踏板及求解来源 | `reports/round19/batch_20261126T174412.894584Z_a4e99514/collect_development_20261126T233620.810194Z_8e93f878`，包含已固定的训练、开发和历史求解行程 |
| 上游冻结收据、历史训练采集 | `configs/round18.json` 绑定 R17 冻结、历史评分和其依赖。按收据追溯更早的训练采集及版本 |
| R20 数值复核 | 完整的 R20 `develop_*` 或 `confirm_*` 归档，以及其绑定的原始来源、源码和模型 |

```powershell
# $DevelopmentReceiptDir 为经授权的完整 R20 开发归档目录
& $sim scripts/round20.py verify --development $DevelopmentReceiptDir

# $FreezeDir 和 $CaptureDir 分别指向上述 R18 冻结目录和已记录的 R19 采集目录
$history = 'reports/round20/batch_history_' + [guid]::NewGuid().ToString('N')
& $sim scripts/round20.py --batch $history replay-mpc --freeze $FreezeDir --origins $CaptureDir
```

历史 MPC 回放基于存档状态求解，退出码 2 时应结合生成的清单判断研究门槛。R20 没有通过动力学准入的新候选，独立 MPC 与车辆闭环处于未执行状态。
