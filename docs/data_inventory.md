# 合成样例盘点

本页整理随源码归档提供的合成样例。

| 数据集 / 用户 | 独立行程数 | 车辆 | 有效人工时长（秒） | 跨行程资格 |
|---|---:|---|---:|---|
| synthetic-drivedna-fixture / fixture_driver_a（第一轮） | 2 | SYNTHETIC_CAR | 20.6 | 可 1 趟建模 + 1 趟留出；该数据集只有一位符合条件的用户，统一对照证据不足 |
| synthetic-drivedna-fixture / fixture_driver_b（第一轮） | 1 | SYNTHETIC_CAR | 10.3 | 不足，不能参加对照建模 |
| synthetic-evaluation-fixture / eval_driver_a（本轮） | 3 | SYNTHETIC_SEDAN | 49.5 | 2 趟建模 + 1 趟留出 |
| synthetic-evaluation-fixture / eval_driver_b（本轮） | 3 | SYNTHETIC_SEDAN | 49.5 | 2 趟建模 + 1 趟留出 |
| synthetic-evaluation-fixture / eval_driver_c（本轮） | 1 | SYNTHETIC_SEDAN | 16.5 | 不足，完全排除 |

第一轮每趟 120 行、108 个有效人工采样、10.3 秒有效时长。字段为 `time_s`、`vEgo`、`aEgo`、`is_human`、`leadOne_status`、`leadOne_dRel`、`leadOne_vRel`、`cruiseState_enabled`、`cs_enabled`、`steeringAngleDeg`；道路、天气及动作条件未知。另有 40 行旧格式 `fixtures/drivedna_sample/legacy/synthetic_legacy.csv`，缺少人工标记，不能作为人工驾驶证据；也没有索引中的独立用户／行程身份，未计入上表。

本轮每趟 180 行、169 个有效人工采样、16.5 秒有效时长。A、B 有 `time_s`、`vEgo`、`is_human`、`leadOne_status`、`leadOne_dRel`、`leadOne_vRel`；C 只有前三个字段，没有前车通道。加速度与 jerk 沿用原算法由速度差分计算，不要求原始 `aEgo`。C 缺前车字段不会被补为观测值。

本轮 index 显式标注虚构的 `synthetic_highway` / `synthetic_dry` / `synthetic_following` 场景及 `local_test_generator` 标注来源。每趟包含自动驾驶段、无效速度及时间缺口，持续时间只累计有效连续人工边，不包含这些间断。数据集名、用户身份、行程 ID、时长、字段以及质量缺失都能在程序导出的 `inventory.json` 中复核。

本轮夹具的设定用于验证改善与退化均能显示：A 建模跟车中位数约 1.7 秒、留出约 2.4 秒；B 分别约 3.1 秒与 3.1 秒；统一值约 2.4 秒。因此 A 的个人误差约 0.7 秒、大于统一误差；B 的个人误差小于统一误差。数值受 CSV 小数舍入影响，机器报告保留未舍入值。这不是现实驾驶收益的证据。

