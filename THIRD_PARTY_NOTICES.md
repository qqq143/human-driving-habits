# 第三方与数据声明

- CARLA 0.9.15 服务端与客户端由 CARLA 项目提供。项目仿真入口在本机调用 CARLA 的 Python API 和导航控制组件。各组件的版权与许可随官方分发物提供。 [CARLA 发布](https://github.com/carla-simulator/carla/releases/tag/0.9.15)
- DriveDNA Sample 用于真实数据适配及已归档实验。真实记录及其衍生轨迹、数据库、画像与权重独立授权。 [DriveDNA Sample 数据集卡](https://huggingface.co/datasets/HenryYHW/DriveDNA-Sample)
- 公开副本的基础夹具含原样保留的合成数据来源及 CC0-1.0 声明。评估夹具也是本地生成的虚构数据。 [基础夹具说明](fixtures/drivedna_sample/README.md) · [评估夹具说明](fixtures/evaluation_sample/README.md)
- 第三方 Python 依赖由依赖清单安装，使用对应版本随包分发的声明和许可。 [主项目依赖](requirements-lock.txt) · [CARLA 客户端依赖](requirements-carla-0915.txt)
