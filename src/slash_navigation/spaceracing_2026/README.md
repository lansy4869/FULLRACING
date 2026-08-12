# spaceracing_2026

这是 SpaceRacing 2026 的正式 ROS 2 `ament_python` 控制包。

目录含义：

- `spaceracing_2026/`：唯一会被安装的 Python 模块，包含正式控制算法；
- `launch/`：ROS 2 启动文件；
- `test/`：单元与行为回归；
- `resource/`、`package.xml`、`setup.py`、`setup.cfg`：ROS/Python 包元数据。

外层目录和内层同名 Python 目录是 `ament_python` 的标准结构。构建产物、日志、
图片、旧控制器副本和实验工程不得放入本包；历史材料统一位于工作区 `archive/`，
可重建产物统一位于 `runtime_generated/`。

旧包中依赖未交付离线脚本的测试和会越界扫描整个工作区的 ROS 模板 linter，已按
原字节移入 `archive/navigation_experiments_pre_spaceracing_20260804/orphaned_tests/`。
当前 `test/` 只验证本包实际交付、可导入和可运行的源码。
