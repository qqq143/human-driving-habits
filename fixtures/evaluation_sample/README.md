# 跨行程评估专用合成夹具

所有人物、车辆、场景和信号均由 `scripts/generate_evaluation_fixtures.py` 在本地生成，不是真实 DriveDNA 记录。来源为 `synthetic-evaluation-fixture`，修订 `evaluation-fixture-v1`。

- A、B 各有 3 趟完整的独立虚构行程，C 只有 1 趟；每趟 180 行。
- 默认按整趟原始行程 ID 排序，每人最后 1 趟留出。A、B 的前 2 趟建模，C 排除于实验和统一画像。
- 同一合成车型、同一由生成器明确标注的虚构场景，包含自动驾驶段、无效速度、采样缺口和失效前车；C 缺少前车通道。
- 有意构造 A 在留出行程上的跟车间隔更接近统一画像、B 更接近个人画像，验证报告同时显示退化和改善。
- 跟车时距、速度与场景标签均为测试设定，不能用来证明真实个性化效果。

再生成：`.\.venv\Scripts\python.exe scripts\generate_evaluation_fixtures.py`。字段单位为秒、m/s、米；详细参数见 `manifest.json`。
