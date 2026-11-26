# 本次验证记录

日期：2026-11-12，2026-11-19 补充界面迁移。此文件区分已观察到的软件结果与尚需实机验证的部分，不报告不存在的用户实验。

## 2026-11-19：界面迁移到 pywebview（中文）

环境：macOS 27.0.1 arm64、Python 3.12.14、pywebview 6.2.1（PyObjC 13.0）。只验证了界面与引擎的软件层面，未接摄像头，未授予辅助功能权限。

| 检查 | 实际结果 | 能支持的结论 |
| --- | --- | --- |
| 自动测试 | 77 个测试通过（新增 12 个前端契约测试：页面内联且无外部资源、状态快照中文与 JSON、命令、画面只在更新时发送、叠加层就绪前不发送系统事件） | 引擎与界面的接口按预期工作 |
| 真实 pywebview 窗口 + 模拟输入 | 窗口正常打开；页面约 45 次/秒读取状态、约 12 次/秒读取画面；`--max-seconds` 到时自动关窗并写出汇总；连续 4 次运行均完成命中 | 线程模型、JS 桥和退出流程在 macOS 上可运行 |
| 叠加层窗口属性 | 无边框、`ignoresMouseEvents` 为真、不能成为焦点窗口、屏保层级、覆盖整个主显示器（含菜单栏，1470×956）、背景透明 | 叠加层按设计配置；**未实际验证 CGEvent 点击穿透到下层应用** |
| 静态预览 | 靶场、校准、无点击观察、系统模式、叠加层（跟踪/暂停）在浏览器中检查布局 | 布局可读；不是摄像头实测 |

首次冷启动时观察到一次模拟会话在开始阶段被断帧保护暂停（WebKit 首次加载造成的停顿）；已改为页面加载完成后再启动引擎，之后未再出现。

## 2026-11-12：已执行并通过

环境：Linux x86_64、Python 3.12.14；MediaPipe 0.10.21、OpenCV 4.11.0、NumPy 1.26.4；模型按项目脚本中的固定版本下载。

| 检查 | 实际结果 | 能支持的结论 |
| --- | --- | --- |
| 自动测试 | 44 个测试通过：交互 26、Mac 适配器 mock 9、测量/日志 7、边界映射 2 | 确认时序、单次触发、错误输入、计时与事件构造的受测分支符合预期 |
| 编译与 CLI | Python compileall、命令行帮助、3 个启动脚本语法检查通过 | 无已发现的语法/入口错误 |
| 模型加载与空白图像 | 成功推理，0 张脸，返回 No face | 模型文件及 Python Tasks API 能运行，空白输入不会当作有效脸 |
| 官方人像静态样例 | 成功推理，1 张脸、478 点，取得 jawOpen | 关键点和表情提取链路已运行；不代表各类脸/光照准确率 |
| 静态样例驱动完整主循环 | 完成中立校准，进入 READY → DWELLING → ARMED；无张嘴确认，无点击 | 真实模型输出可接入应用状态机；输入是测试图像，非实时相机 |
| 三种模式模拟流程 | dual、dwell、mouth 均各完成 1 个合成目标，日志和 summary 可汇总 | 软件流程贯通；不构成视觉或用户表现数据 |
| UI（旧版 OpenCV 界面，已替换） | 离屏绘制并检查靶场预览 | 画布布局可读；不是 macOS 原生窗口实测 |
| Apple Silicon 依赖解析 | Python 3.11 / macOS 13 arm64，pip --dry-run --ignore-installed --only-binary=:all: 成功解析 26 个包 | 当前存在适合指定目标标签的完整 wheel 组合 |
| Intel Mac 依赖解析 | Python 3.11 / macOS 13 x86_64，同样解析 26 个包 | 同上；不是在 Intel Mac 上实际安装执行 |

本次静态人像来自 Google MediaPipe 官方测试资源 `https://storage.googleapis.com/mediapipe-assets/portrait.jpg`，仅在开发验证中使用，没有将图像加入代码包。推理使用 CPU，未以单张图像的时间推导实时 FPS 或操作延迟。

## 状态机已覆盖的具体风险

测试包括：准备前张嘴、极短尖峰、临界值抖动、长张嘴不会先点击、释放边界、持续张嘴不重复切换、超时、移动取消、慢漂移、人脸无效、非有限坐标、时间倒退、长帧间隔、暂停清空、闭嘴复位、dwell 必须离开上次位置，以及屏幕边界饱和不能把持续头动伪装成稳定。

Mac 适配器测试使用 mock C 函数，检查权限拒绝不发事件、无额外 Retina 缩放、双击 down/up 顺序、事件分配失败、异常时释放按钮、引用释放与滚动函数 ABI。**mock 不证明 Core Graphics 在某台 Mac 上的实际行为。**

## 尚未完成

- 真实 Mac 摄像头、AVFoundation 与权限提示流程。
- 真实 macOS 主显示器、Retina 缩放、鼠标接管，以及目标应用消费单击/双击/滚动事件。
- 真实摄像头运行时 pywebview 窗口与焦点行为；叠加层对系统点击的实际穿透、在其他应用全屏空间之上的显示及切换桌面空间时的表现。
- 不同摄像头、光线、脸部特征、眼镜与坐姿的识别表现。
- 目标用户的成功率、误触次数、效率和疲劳。
- 屏幕注视点估计；本版本没有这个功能。

因此不能写“已在 Mac 实测可用”“误触率降低 X%”“达到眼动仪精度”。下一步按 [Mac 首次验收](MAC_TEST_PLAN_zh.md) 完成平台集成，再按 [实验设计](RESEARCH_zh.md) 收集真实数据。

## 可重复的软件命令

在已按 README 安装的虚拟环境中：

```bash
python -m unittest discover -s tests -v
python -m compileall -q facepilot scripts
python -m facepilot --simulate --headless --mode dual --trials 1 --max-seconds 8
python -m facepilot --simulate --headless --mode dwell --trials 1 --max-seconds 8
python -m facepilot --simulate --headless --mode mouth --trials 1 --max-seconds 8
python scripts/summarize_logs.py logs --output results.csv
```

模拟数据应保留 `simulated=true` 标记并单独排除，不得作为答辩的真人实验数据。
