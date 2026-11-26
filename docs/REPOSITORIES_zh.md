# 五个参考仓库：源码比较与采用边界

检查日期：**2026-11-12**。本记录基于 GitHub 仓库、README、关键源码和 issue 的静态审阅，**没有运行这些项目，也没有复现其识别准确率或无障碍效果**。表中的提交用于固定本次分析；仓库页面和 issue 状态以后可能变化。FacePilot demo 独立实现，只借鉴模块划分与交互思路，未复制这些仓库的源码。

## 检查版本

| 官方仓库 | 本次检查的默认分支提交 | 许可证 |
|---|---|---|
| [Eye-Controlled-Cursor-System](https://github.com/ImaginationGod/Eye-Controlled-Cursor-System) | `9c0f6f79ca8f361c0af224981e7a868f52ac8273` | API 未识别；仓库树未见 LICENSE |
| [Hands-free-computer-interaction](https://github.com/smithayenugu/Hands-free-computer-interaction) | `a419aaf18579a777d4231de5ea63cfa2911c93a2` | API 未识别；仓库树未见 LICENSE |
| [Project Gameface](https://github.com/google/project-gameface) | `daceab7bc30b617cd56dd2e528967bbb2d1fa209` | Apache-2.0 |
| [Tracky Mouse](https://github.com/1j01/tracky-mouse) | `2219e06aa434428877647b4f9ceff2193827bf3d` | MIT |
| [OptiKey](https://github.com/OptiKey/OptiKey) | `b0800b241784dc94746636cb533f2ed26478d2f3` | GPL-3.0 |

## 1. Eye-Controlled-Cursor-System：模块清楚，眼动与点击仍需重做

[eye_tracker.py](https://github.com/ImaginationGod/Eye-Controlled-Cursor-System/blob/9c0f6f79ca8f361c0af224981e7a868f52ac8273/core/eye_tracker.py) 把相对初始姿势的鼻尖位移与虹膜点平均位置位移按 **70%/30%** 混合，再映射到屏幕。虹膜使用图像绝对坐标，头部移动也会推动虹膜坐标，所以这不能证明系统实现了独立、准确的屏幕视线估计。“头部粗调＋眼睛细调”在这里仍需校准与解耦验证。

[cursor_controller.py](https://github.com/ImaginationGod/Eye-Controlled-Cursor-System/blob/9c0f6f79ca8f361c0af224981e7a868f52ac8273/core/cursor_controller.py) 每次收到 `blink=True` 且允许点击便调用 `click()`，没有在该控制器中实现闭眼上升沿、持续时间或冷却；持续闭眼可能连续点击。可借鉴 camera、tracker、controller 的拆分，不能照搬触发逻辑。未发现明确许可，也未验证维护或运行质量。

## 2. Hands-free-computer-interaction：适合理解最小链路

[backend/scripts/eye1.py](https://github.com/smithayenugu/Hands-free-computer-interaction/blob/a419aaf18579a777d4231de5ea63cfa2911c93a2/backend/scripts/eye1.py) 把 landmark 475 的图像位置直接映射到硬编码的 **1920×1080** 屏幕。它没有形成针对具体屏幕和人的视线标定，换设备、坐姿或摄像头位置后，需要重新设计坐标映射。

左右眼判断采用两个独立 `if`，同时闭眼时可能在一轮中触发单击和双击。README 提到张嘴，但被检查的这个控制脚本没有相应识别逻辑；不能把说明文字当作已实现功能。其价值是展示摄像头到鼠标事件的基本链路，不适合作为已验证的辅助软件。未发现明确许可。

## 3. Project Gameface：最适合参考感知与动作映射

Gameface 明确采用**头部移动和面部表情**，提供 Windows、Android 实现。GitHub 标注仓库于 **2025-09-05 归档**，不宜期待持续上游维护。

[facemesh.py](https://github.com/google/project-gameface/blob/daceab7bc30b617cd56dd2e528967bbb2d1fa209/Windows/src/detectors/facemesh.py) 使用 MediaPipe Face Landmarker，输出 landmarks、52 个 blendshape 系数及面部变换矩阵；光标由选定面部点或脸部朝向控制。这是头部指向，不是屏幕注视点。[keybinder.py](https://github.com/google/project-gameface/blob/daceab7bc30b617cd56dd2e528967bbb2d1fa209/Windows/src/controllers/keybinder.py) 把表情分数和阈值映射为鼠标、键盘、暂停等动作，但依赖 `pydirectinput`、`win32api`。

可参考其感知输出与配置方式；Mac 需要替换系统事件、显示器、权限与打包部分。不要直接沿用它的旧版本依赖清单，也不要把表情系数当成经过个体校准的概率。

## 4. Tracky Mouse：交互参考最丰富，Mac 打包仍有边界

该项目有浏览器核心和 Electron 桌面端，以 Lucas–Kanade 光流追踪面部点，并可混合三维头部姿态。当前版本支持停留、眨单眼、张嘴点击、视觉反馈及实体鼠标接管暂停；本次检查的默认分支提交日期为 2026-10-06。

[gestures.js](https://github.com/1j01/tracky-mouse/blob/2219e06aa434428877647b4f9ceff2193827bf3d/core/src/gestures.js) 对嘴部高宽比使用不同开闭阈值，形成滞回；张嘴上升沿可结合闭左眼或右眼选择鼠标按钮。这说明组合动作可以工程实现，但不能证明“停留＋张嘴”的效果大小。[dwell-clicker.js](https://github.com/1j01/tracky-mouse/blob/2219e06aa434428877647b4f9ceff2193827bf3d/core/src/dwell-clicker.js) 还处理候选目标、倒计时和恢复后的抑制期。

Mac 可按开发流程运行，尚无预编译发行。[摄像头打包权限问题 #119](https://github.com/1j01/tracky-mouse/issues/119) 仍开放。README 列出的旧点击问题 #102 已于 2026-10-03 关闭；[新驱动说明](https://github.com/1j01/tracky-mouse/blob/2219e06aa434428877647b4f9ceff2193827bf3d/desktop-app/tm-driver/README.md) 记录了改用 Go/RobotGo 后的修复，不能继续把它写成未解决缺陷。

## 5. OptiKey：学习辅助交互，不宜整体迁移

OptiKey 是 Windows 的屏幕键盘与电脑控制软件，使用 .NET Framework 4.6/WPF；本次默认分支提交日期为 2026-09-03。[GazeTrackerSource.cs](https://github.com/OptiKey/OptiKey/blob/b0800b241784dc94746636cb533f2ed26478d2f3/src/JuliusSweetland.OptiKey.Core/Observables/PointSources/GazeTrackerSource.cs) 接收外部 UDP 坐标并过滤、平滑，不能把这个输入适配器理解为摄像头视线模型。

[PointFixationSource.cs](https://github.com/OptiKey/OptiKey/blob/b0800b241784dc94746636cb533f2ed26478d2f3/src/JuliusSweetland.OptiKey.Core/Observables/TriggerSources/PointFixationSource.cs) 把目标锁定与完成选择分为两个阶段，并设置空间半径与进度反馈。适合借鉴点源、确认器、输出服务的分离；直接移植整个 Windows 界面到 Mac 的工作量明显大于替换鼠标调用。

## 本 demo 的选择与许可边界

第一版采用头控定位、稳定停留、新张嘴确认、冷却与闭嘴复位。稳定的光标不等于生理意义上的凝视；双条件主要约束点击意图，不能修复定位偏差。效果需通过单独停留、单独张嘴、顺序双确认的对照任务测量。

算法层可共用特征提取、平滑和确认状态机，但平台差异仍会进入实验结果：摄像头实际帧率、图像方向、显示缩放、鼠标事件时序及权限状态都可能影响操作。应把视觉输出统一为带时间戳的信号，再由独立的 Mac 适配器发送事件。这样未来更换 Windows 适配器时，可以保留同一组确认逻辑测试，并单独验证系统集成。

比较实验需记录误点击、漏触发、目标命中率与完成时间，分别安排正常点选和只阅读、不点击的任务。所有模式应使用相同定位器与目标大小，避免把头控和眼控本身的精度差异误算成确认策略的收益。先在自己的机器验证链路，再在不同使用者、光照与姿势下检查可复现性；本次源码审阅没有提供这些实测数据，也不能据项目演示视频推断长期使用体验。

未发现许可证的公开仓库不代表可以任意复制、修改和分发。若以后直接采用代码，需核对确切文件及其许可；MIT、Apache-2.0 的声明保留要求和 GPL-3.0 的分发条件也需分别处理。本 demo 当前使用独立代码，参考项目与运行依赖的许可应分开管理。
