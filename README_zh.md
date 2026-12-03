# FacePilot：纯摄像头头控与双条件确认 Demo

**推荐先运行虚拟靶场，再启用 macOS 系统鼠标。** 本项目使用普通 RGB 摄像头、MediaPipe 面部关键点与 `jawOpen` 表情系数，实现“头动定位 → 稳定停留 → 新张嘴 → 闭嘴确认”。默认不操控系统鼠标。

这是一个面向课程研究的可运行源码原型。**当前没有实现屏幕注视点估计**，也不识别人脸身份。它用上半脸在摄像头图像中的位移控制指针；不能把界面的指针停留称为已经测得的生理凝视。

## 已包含什么

- 自动采集 1.5 秒闭嘴、稳定的中立头部位置；可调灵敏度与按实际时间计算的平滑。
- 按人校准张嘴阈值：根据本人闭嘴基线和 3 次张嘴峰值计算开/闭两道阈值，可存为个人档案复用。
- 三种可比较的确认方式：`dual` 停留后短张嘴、`dwell` 停留、`mouth` 短张嘴。
- 候选坐标锁定、开闭嘴滞回、确认超时、移开取消、冷却、一次动作一次触发。
- 长张嘴暂停/恢复；人脸丢失、检测到多人、旧帧或输入异常时暂停。
- 虚拟目标点选、无点击意图观察任务、仅记录事件的 JSONL 日志、CSV 汇总工具。
- macOS 主显示器鼠标移动及单击；启动参数可选右键、双击或单步滚动。
- 可选的中文语音输入（`--dictation`）：在 Chrome 里点进输入框后自动待听，直接说话即可输入，移动头部取消；说“删掉”撤销上一句，结束后可用“撤销输入”按钮撤销整段；本地 SenseVoice 识别，不联网、不保存音频。
- 系统适配器与视觉、交互逻辑分离。Mac 原生输入通过标准库 `ctypes` 调用 Core Graphics，不需要 PyAutoGUI。
- 中文界面基于 [pywebview](https://pywebview.flowrl.com/)（系统 WebKit 窗口，HTML/CSS 绘制，不加载任何外部资源）。系统模式另有透明、点击穿透、置顶的桌面叠加层，在真实光标旁显示停留进度和状态。
- 明确标记的模拟模式，用于检查软件流程；模拟命中率不能当作摄像头或用户实验结果。

## 环境与验证状态

建议使用 **macOS 13 或以上、Python 3.11 的原生 64 位环境**；Python 3.12 也在本次软件验证范围内。依赖固定为 MediaPipe 0.10.21、OpenCV contrib 4.11.0.86、NumPy 1.26.4、JAX/JAXlib 0.4.38，以保留 Intel 与 Apple Silicon 的预编译包；界面使用 pywebview 6.2.1，它在 macOS 上会一并安装 PyObjC。原生包只装预编译 wheel；pywebview 依赖的纯 Python 包 `proxy_tools` 只有源码包，允许从源码安装。没有追逐最新版本，也未声称支持 Python 3.13/3.14。

固定版本的公开 wheel 信息：[MediaPipe](https://pypi.org/project/mediapipe/0.10.21/)、[OpenCV](https://pypi.org/project/opencv-contrib-python/4.11.0.86/)、[JAXlib](https://pypi.org/project/jaxlib/0.4.38/)。OpenCV 这组 Mac 包要求 macOS 13+，不能仅依据 MediaPipe 的 macOS 11+ 标签判断整个项目的最低系统版本。

本次已在 **Linux / Python 3.12** 完成依赖安装、自动测试、模型推理和模拟流程验证。**尚未在真实 Mac 上验证 AVFoundation 摄像头、TCC 权限、Retina 桌面坐标与目标应用消费鼠标事件。** 详见 [验证记录](docs/VALIDATION_zh.md) 与 [Mac 首次验收](docs/MAC_TEST_PLAN_zh.md)。

语音输入是后加的功能，已在一台 **Apple Silicon Mac / Python 3.12** 上单独验证了几个环节：Chrome 输入框识别、往 Chrome 注入中文（含输入法开启时）、SenseVoice 对合成中文语音的识别。**尚未在真人、真实麦克风、摄像头控制的完整流程中验收**，见 Mac 首次验收中的“语音输入”一节。

## 1. 安装

本项目用 [PDM](https://pdm-project.org) 管理环境，依赖写在 `pyproject.toml`，锁定在 `pdm.lock`。解压后进入 `facepilot_mac`。终端示例：

```bash
cd /你的下载目录/facepilot_mac
pdm use -f python3.12
pdm install
pdm run model
pdm run speech-model   # 全功能启动所需的 SenseVoice 与 Silero VAD（约 165 MB）
```

PDM 会在项目内创建 `.venv`，`start_*.command` 直接使用其中的 Python。常用命令：`pdm run practice`（虚拟靶场）、`pdm run control`（系统鼠标）、`pdm run test`（自动测试）。也可以 `source .venv/bin/activate` 后按下文直接运行 `python -m facepilot`。

不用 PDM 时，`requirements.txt` 保留了同一组版本，可用 `python -m pip install --only-binary=:all: -r requirements.txt` 安装。

也可在终端执行 `bash setup_mac.command`。它用 PDM 在本项目下创建虚拟环境、安装依赖并下载人脸和语音模型。如果没有 PDM 或 Python 3.11/3.12，会停止并给出说明。首次安装需联网，应用运行期间不发送视频或图像到网络。

模型从 Google 的固定版本地址下载，写入 `models/face_landmarker.task`；该文件已存在时脚本直接跳过。模型不包含在代码包中。若所在网络无法连接该地址，可在可访问网络上下载同一个文件，直接放到该路径即可。

- 官方地址：<https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task>
- 文件大小：3,758,596 bytes。

## 2. 先运行摄像头虚拟靶场

```bash
python -m facepilot
```

操作顺序：

1. 允许启动程序的应用使用摄像头。尽量保持摄像头固定、正面光线充足、画面中只有一人。
2. **校准 1/2**：在舒适的中立姿势下闭嘴并保持头部稳定 1.5 秒。界面显示校准进度。
   **校准 2/2**：像平时选择那样舒适地张嘴再闭上，共 3 次，程序据此计算你的张嘴阈值（见“张嘴阈值校准”）。校准期间不会产生选择。
3. 小幅移动头部，把十字指针移到青绿色目标上。默认镜像预览，方向应与自己的移动直觉一致。
4. 闭嘴、停稳约 0.65 秒（仅停留模式默认 0.8 秒），状态显示 **可以确认**（进度环变为金色）后，再张嘴 0.10–1.25 秒并闭嘴，完成一次选择。只要在 2.0 秒确认窗口内开始张嘴，闭嘴收尾不会被窗口超时打断。
5. 冷却 0.8 秒后开始下一次。张嘴早于准备状态、动作太短或超过确认窗口，均不点击。
   - 锁定后张嘴太短：不点击，但**目标保持锁定**（最多 2 次，每次至少再给 1 秒），闭嘴后直接再张一次即可，不必重新停留。
   - 停稳过程中提前张嘴：不点击，停留进度**暂停而不清零**；张嘴期间不计时，闭嘴后指针仍在原处就接着计时。短暂轻微抖出稳定半径（≤ 0.08 秒）也会先暂停而不直接清零。
   - 锁定后全程未张嘴而自然过期时，进入**静置待机**（移开指针或轻张嘴一次即可重新瞄准），阅读页面时不会反复闪烁锁定。
   - 张嘴确认期内进度环保持满环并提示“闭嘴即确认”；超过 1.25 秒后切换为“继续张嘴 → 暂停”并开始走暂停进度条；这次张嘴因未先闭嘴而不计数时，提示“不计数，先闭嘴”，进度环不再走。

短张嘴在**闭嘴释放时**提交，所以长张嘴不会先产生一次短点击。持续张嘴达到 1.8 秒会暂停；先闭嘴至少 0.10 秒，再重新长张嘴可恢复。短暂的单帧多人/丢脸（< 0.22 秒）会先冻结输出防止误断；持续丢脸或多人后立即暂停，恢复后同样须闭嘴复位再长张嘴继续，旧计时不会沿用。

`P` 手动暂停/恢复，`C` 重新采集中立头姿，`M` 重新校准张嘴阈值，`Esc` 或 `Q` 退出；右侧面板也有对应按钮，方便协助者用鼠标操作。快捷键只有在 FacePilot 窗口获得焦点时有效；终端 `Ctrl+C` 则需终端焦点。关闭窗口或 `Cmd+Q` 会先让程序写完汇总、释放摄像头再退出。长张嘴手势在程序持续运行、有效跟踪时不依赖窗口焦点。

初次安装、权限授予、启动和辅助调参可能需要他人帮助。当前没有实现无手完成整个系统登录、开机启动、所有参数选择和故障恢复的完整流程。

## 3. 在 Mac 上控制系统鼠标

运行 `./start_control.command` 可同时使用头动指针、左键点击、三连眨拖拽和 Chrome 输入框听写。

### 三连眨拖拽

- **拖拽靶场**用 `./start_drag.command` 启动。完成张嘴和眨眼校准后，在同一个实心圆内连续眨眼三次。允许每次眨眼落在圆内的不同位置。抓住后把圆完整拖进虚线圈，短张嘴再闭嘴放下。
- **系统鼠标**在同一个窗口内连续眨眼三次，第三次睁眼时在光标处按下左键。拖动窗口时对准标题栏或应用原有的拖动区域。短张嘴再闭嘴松开，长张嘴会松开并暂停。
- 在 FacePilot 主窗口按 `B` 可重新校准眨眼。眨眼和刚睁眼的帧暂停更新头姿指针。松开手势和自动暂停仍使用已有的张嘴配置。

先在“系统设置 → 隐私与安全性”里允许实际启动 Python 的应用（例如 Terminal、iTerm 或 VS Code）：

- **摄像头**：用于采集视频。
- **辅助功能**：用于向桌面发送鼠标事件。
- **麦克风**：用于 Chrome 输入框听写。

更改权限后，完全退出并重新打开该应用，再运行程序。通过终端启动时通常由 Terminal 等宿主获得授权；若仍被拒绝，应以系统实际提示的进程为准检查。程序不需要截图，不要求屏幕录制权限，也不安装全局键盘监听器。

```bash
./start_control.command
```

系统模式（`--control`）会从摄像头开始采集时在后台录制原始画面，校准和暂停期间也会继续录制。每次运行生成一个本地视频 `logs/camera_*.mp4`，正常退出时写完文件。视频只含摄像头画面，无音轨。可用 `--log-dir` 指定保存目录，或加 `--no-record` 关闭录像，例如 `./start_control.command --no-record`。

系统模式启动时会依次校准中立头姿、张嘴和眨眼。已通过参数、配置或个人档案提供张嘴阈值时，直接使用该阈值，然后继续眨眼校准。完成全部校准后，**真实系统控制仍保持暂停**。先闭嘴，再长张嘴达到阈值启动，之后闭嘴复位。把指针移到要操作的位置，按同样的“停留 → 张嘴 → 闭嘴”流程点击。

系统模式会在主显示器上覆盖一层**透明的桌面叠加层**：跟踪时在真实光标旁显示进度环和状态（可以确认时变金色），校准、暂停或丢失人脸时在屏幕顶部居中提示。叠加层设置为忽略鼠标事件（点击穿透）、不能成为焦点窗口、位于屏保层级并加入所有桌面空间。**程序在确认叠加层已点击穿透之前不发送任何系统鼠标事件**；设置失败时会关闭叠加层并在终端提示，控制照常进行。不需要叠加层时可加 `--no-overlay`。叠加层使用不激活的面板（NSPanel），因此也会显示在其他应用的全屏空间之上（例如浏览器全屏看视频）。

当前只覆盖主显示器，使用 `CGDisplayBounds` 与系统鼠标相同的全局坐标，不额外乘 Retina 倍率。切换显示器布局或主显示器后应重启并重新校准。系统鼠标被外部移动较远时有接管暂停逻辑，该行为仍需在 Mac 实机验收。

其他动作在启动时选择：

```bash
python -m facepilot --control --action right
python -m facepilot --control --action double
python -m facepilot --control --action scroll-down
python -m facepilot --control --action scroll-up
```

这些模式把每次确认映射到同一种动作。Chrome 输入框听写通过左键确认触发。可以用左击操作已打开的系统辅助键盘。

### 语音输入（Chrome 输入框）

```bash
pdm run speech-model          # 尚未安装语音模型时，下载到 models/speech/
./start_control.command       # 同时启用系统鼠标和听写
```

流程：用头动加确认动作**点进 Chrome 里的输入框** → 叠加层顶部出现“请说话”，指针冻结 → **直接说话**，每说完一句（停顿约 0.5 秒）就把带标点的文字输入到光标处 → 说完再停顿约 1.5 秒自动结束，指针恢复。

- **待听**：点进输入框后 3 秒内没开口就静默退出，什么都不输入（`--listen-wait` 调整）。
- **移头取消**：待听时头动指针离开起点超过 130 个坐标单位、并持续 0.25 秒即取消（`--dictation-radius`）；已开口听写后容忍半径自动放宽（默认约 240），减少点头或看识别卡片造成的提前打断，移头超出后已说的话照常输入。开始后的前 0.6 秒不判断移动（张嘴点击后头部会回弹），到时仍在范围外才取消。撤销后自动重听时，撤销按钮和原输入框之间都算起点，回看输入框不会取消。
- **说错了怎么删**（用户没有键盘，所以两种办法都只删本程序刚打进去的字，不会动输入框里原有的内容）：
  - **语音命令**：听写中单独说一句“删掉”（或“删除”“撤销”“撤回”“删掉上一句”“删掉这句”等），这一句不会被输入，而是用退格删去上一句；可以连说几次，逐句往回删，删完本次听写的内容后再说就只提示“没有可删除的”。必须是整句只有这个命令，“请删除这个文件”这样的句子照常输入。听写期间指针冻结，光标不动，所以退格删的正好是上一句。
  - **“撤销输入”按钮**：听写结束后，指针下方约 120 个坐标单位处（靠近屏幕底边时改到上方）出现一个圆形按钮，显示本次还留着的字数和倒计时。把指针移过去确认，就用退格删掉本次听写的全部内容，不会发送真实点击。停留 + 张嘴模式下按钮上不用停留：指针进入按钮即显示“张嘴即确认”，短暂张嘴后闭嘴立即撤销（仍需先闭嘴、长张嘴仍是暂停）；其他模式按平时的确认方式。撤销后如果输入框仍有焦点，会自动重新待听（日志 `dictation_wait` 的 `source` 为 `after_undo`），直接重说即可。8 秒后（`--undo-window` 调整）、点击别处、暂停或重新开始听写时按钮消失，之后光标可能已经移动，就不再提供撤销。
  - **输入框悬停提示**：指针停稳在 Chrome 输入框上（停留中、已锁定，或刚听写完还没移开）时，提示变为“张嘴即可开始语音输入”，指针旁的胶囊加注“语音输入”。用辅助功能对指针位置做只读的命中检测，不读取内容、不改 Chrome 设置；日志只在提示出现时记一条 `hover_editable`。
  - 退格数按“看得见的字”计算：中文、英文、数字、标点准确；少见的组合 emoji 可能数错。如果网页输入框有字数上限、截掉了一部分，撤销会多删，请留意。
- 听写期间**张嘴手势全部失效**（说话会让 `jawOpen` 大幅变化），也不会点击或暂停；结束后要先把指针移开原位置才能再次选择，避免停留在输入框上反复点击、反复开始听写。要再说一段，就再点一次输入框。
- 只对 Chrome（含 Beta/Dev/Canary）生效。密码框、只读框、按钮、复选框不会触发。按 `P` 暂停、`C`/`M` 重新校准或检测到外部鼠标移动时，立即停止并丢弃未识别的内容。
- 识别：SenseVoice-Small（int8，sherpa-onnx 本地推理）+ Silero VAD 断句，默认普通话（`--speech-language auto` 可自动判断语种）。文字用 Unicode 键盘事件直接写入，不经过输入法，也不占用剪贴板。
- 隐私：只在听写期间打开麦克风；音频只在内存里，识别后即丢弃。日志只记录事件和字数（`dictation_wait`、`text_typed`、`dictation_delete`、`undo_offered`、`dictation_undo` 等），不记录识别出的文字。诊断字段：`dictation_mic_ready`（`latency_s` 从开始待听到收到第一块音频，`open_s` 打开麦克风耗时）、`speech`（VAD 判断开口/停顿，`active`）、`speech_segment`（每段语音的 `segment_s` 时长、`asr_s` 识别耗时、`chars` 字数，识别为空时字数为 0）、`dictation_stop` 的 `move_px`/`max_move_px`/`outside_s`（停止时离起点的距离、本次最大距离、已持续出界的秒数）。

需要的权限：除了上文的摄像头和辅助功能，还要在 **系统设置 → 隐私与安全性 → 麦克风** 中允许启动 Python 的应用。没有麦克风权限时 macOS 只给静音数据，程序会提示“麦克风没有声音”并停止听写。

Chrome 一般不需要任何设置：它收到辅助功能查询后会自己暴露网页里的控件。少数情况下读不到网页控件时，程序会给 Chrome 打开 `AXEnhancedUserInterface`，退出时恢复。这个属性已知会让窗口缩放动画变慢，并干扰 Rectangle 这类窗口管理工具。

不用摄像头控制、只想先测识别效果：`python -m facepilot --dictation` 打开虚拟靶场，按 `D` 开始/结束听写，识别结果只显示在右侧面板，不会输入到其他应用。

## 4. 调参

### 张嘴阈值校准

`jawOpen` 是表情系数，不同的人、摄像头和光线下范围差别很大。实测中有人舒适张嘴的峰值只有 0.32–0.47，固定阈值 0.55 永远达不到，表现为“一直选不中”。因此默认每次启动都做张嘴校准：

- 闭嘴基线取校准 1/2 期间 `jawOpen` 的 P95；3 次张嘴各取峰值，用其中**最小**的一次计算，宁可略灵敏也不漏选。
- 开阈值 = 基线 + 0.50 × 间隔，闭阈值 = 基线 + 0.30 × 间隔（间隔 = 最小峰值 − 基线），开阈值限制在 0.15–0.70。
- 间隔小于 0.12，或开阈值离某次峰值太近时，不硬算阈值，提示“张大一点”并重新收集 3 次。
- 校准中丢脸或断帧，已收集的张嘴作废重来；头部校准和张嘴校准都不产生点击或暂停。
- 校准完成后有 1.5 秒过渡，界面显示 **校准完成** 和算出的阈值，此时张嘴同样不产生选择，避免把多做的校准动作误当成点击。

用个人档案保存结果，下次直接复用，不再校准：

```bash
python -m facepilot --profile alice                      # 首次：校准并写入 profiles/alice.json
python -m facepilot --profile alice                      # 之后：读取档案，跳过张嘴校准
python -m facepilot --profile alice --recalibrate-mouth  # 状态变化后重新校准并覆盖
```

不带 `--profile` 时每次都校准，结果只用于本次运行。命令行 `--mouth-open/--mouth-close`，或 `--config` 文件里写了 `mouth_open`，视为固定阈值，不再校准。界面右侧“张嘴程度 `jawOpen`”条上的金色刻度是开阈值、灰色是闭阈值。日志记录阈值来源和校准统计（`mouth_calibration_complete`），汇总 CSV 有 `mouth_threshold_source`、`mouth_open`、`mouth_close` 列，可用于比较固定阈值与个人校准。校准只能看到闭嘴与刻意张嘴，说话是否误触仍须用无意图任务检查。档案在 `.gitignore` 中排除，只保留 `default.json`。

### 其他参数

默认数值是工程起点，未经目标用户实验确定。先用虚拟靶场调整。

```bash
python -m facepilot --gain 0.8 --dwell 1.0 --mouth-open 0.40 --mouth-close 0.22
```

`--gain` 越大，完成同样指针移动所需的头动越小，也更容易放大抖动。`--smoothing` 越大，指针越平滑但延迟更高。手动给阈值时（未校准时的回退值为开 0.55、闭 0.30），可观察右侧数值在自然闭嘴和舒适张嘴时的变化，再选择有间隔的两道阈值。表情分数不是针对你的生理概率。

如“总是停不稳”，先降低增益、增加平滑、检查光线；如“张嘴无反应”，先确认 `jawOpen` 是否越过金色刻度，以及是否在准备后才发生动作；必要时按 `M` 重新校准。不要先把停留一律加到几秒。

完整参数见 `profiles/default.json`：

```bash
python -m facepilot --config profiles/default.json
```

该文件不含张嘴阈值，因此仍会自动校准。可复制该文件设置稳定半径、取消半径、确认窗口、短嘴最短/最长时间、长嘴暂停阈值、冷却和帧间隔。短嘴最长时间须小于长嘴暂停阈值。命令行显式给出的参数覆盖配置文件。

虚拟靶场半径以靶场像素计（与旧版画布坐标相同，日志可直接对比）；系统模式以 Core Graphics 全局显示坐标计。当前不是自动学习个人完整活动范围，只采集中立点；范围由增益控制。

## 5. 对照实验与日志

保持同一摄像头、头动定位器、参数和目标序列，只改变确认方式：

```bash
python -m facepilot --mode dwell --trials 15 --seed 7
python -m facepilot --mode mouth --trials 15 --seed 7
python -m facepilot --mode dual --trials 15 --seed 7
```

每人先练习，正式测试平衡顺序。目标命中率是“命中次数/产生的选择次数”，不是凝视识别准确率；没完成的试次也要记录，不能用只成功的试次掩盖困难。

再分别运行无点击意图观察任务。控制有效时，阅读、自然眨眼、说几句话，但不主动选择；每个生成的选择按任务定义记作无意点击：

```bash
python -m facepilot --mode dwell --task idle --duration 60
python -m facepilot --mode mouth --task idle --duration 60
python -m facepilot --mode dual --task idle --duration 60
```

三种模式共用丢脸保护、长嘴暂停和冷却。停留模式也在张嘴时取消 pending，避免暂停动作途中先点击；每次停留点击后须离开前一个区域，防止静止连点。冷却期间本版本冻结输出坐标，这个效率代价应算进解释。

事件日志默认写入 `logs/session_*.jsonl`，内容包括时间、配置、状态、点击坐标、目标和结果。`--no-log` 仅关闭事件日志，系统模式的摄像头录像由 `--no-record` 单独关闭。

为了调灵敏度，状态机还会写三类诊断记录（`session_start` 中 `gate_diagnostics: 1` 表示有这些记录）：

| 事件 | 何时写 | 字段 |
| --- | --- | --- |
| `dwell` | 每次停留完成（锁定或停留点击） | `total_s`（从可选择起到锁定）、`travel_s`（指针最后一次快于 `settle_speed_px_s`=150 坐标单位/秒之前）、`settle_s`（之后到锁定）、`anchor_resets`（停留锚点被重置次数）、`settle_resets`（其中发生在慢速阶段、即抖动导致的次数）、`mouth_interruptions`（提前张嘴次数）、`window_rms_px`/`window_max_px`（最后一个停留窗口内相对锚点的抖动） |
| `mouth_gesture` | 每次张嘴结束 | `from_state`、`held_s`、`peak`（jawOpen 峰值）、`eligible`（是否已闭嘴就绪）、`outcome`：`click`、`too_short_retry`、`not_rearmed_retry`、`too_short`、`not_armed`、`not_rearmed`、`cooldown`、`paused`、`pause`、`resume`、`moved_outside_confirmation`、`confirmation_expired`、`mouth_held_too_long`、`interrupted` |
| `armed_end` | 每次锁定结束 | `outcome`（`click`、`confirmation_expired`、`moved_outside_confirmation`、`mouth_held_too_long`、`too_short`、`pause`、`interrupted` 等）、`armed_s`、`mouth_attempts`、`retries` |

```bash
python scripts/summarize_logs.py logs --output results.csv
```

CSV 区分目标任务的错误选点与无意图任务的无意点击，保留 `simulated` 和 `completed`。无意点击率的分母是**有效控制分钟数**，排除暂停、校准和无效跟踪；同时记录总墙钟时间。应一起报告，避免通过大量暂停得到误导性的低误触率。异常退出缺少 summary 时，汇总不编造完整结果。诊断列（`dwell_*`、`mouth_*`、`armed_*`）只对带 `gate_diagnostics` 的日志填写，旧日志留空而不是填 0；它们同时适用于靶场和系统模式。

更完整的研究设计在 [技术方案与实验设计](docs/RESEARCH_zh.md)。

## 6. 无摄像头的软件检查

```bash
python -m unittest discover -s tests -v
python -m facepilot --simulate
python -m facepilot --simulate --headless --trials 1 --max-seconds 8
python -m facepilot --render-preview preview.html
```

模拟窗口会在顶栏明确显示 **模拟输入 · 无摄像头**。它演示状态机与靶场，不衡量视觉性能。`--render-preview` 把一帧模拟状态写成独立 HTML，可用任意浏览器打开检查布局。`--simulate`、`--headless` 不能和 `--control` 一起使用。

## 常见问题

| 现象 | 检查方式 |
| --- | --- |
| 找不到 MediaPipe wheel | 使用 Python 3.11/3.12、macOS 13+；确认 Python 架构与系统环境一致，重新建 venv。 |
| `cv2` 冲突 | 只安装 `requirements.txt` 中的 opencv-contrib-python，不同时装 opencv-python/headless。 |
| 窗口打不开 / 缺少 pywebview | 运行 `pdm install`；pywebview 在 macOS 上使用系统 WebKit，无需另装浏览器。 |
| 系统模式点击没有生效 | 终端出现“叠加层不可用”说明叠加层已被关闭；否则检查日志中的 `overlay_ready` 和 `os_event_posted`。 |
| 摄像头打不开 | 检查宿主应用摄像头权限、占用和编号，可试 `--camera 1`。 |
| 指针方向反了 | 默认已镜像；尝试 `--no-mirror`，之后重新校准。 |
| 系统鼠标不动 | 确认用了 `--control`、辅助功能授权有效、校准已完成，并已用长嘴从“已暂停”恢复。 |
| 频繁“画面延迟过大”/ frame_gap | 检查 CPU 负载和实际处理帧率；仅在充分理解时适当增大配置中的最大帧间隔。 |
| 头回到镜头后仍暂停 | 这是预定行为：闭嘴复位，再重新长张嘴恢复。必要时按 C 重新采集中立点。 |
| 张嘴后没点 | 必须先出现“可以确认”并在 2.0 秒确认窗口内开始张嘴；1.25–1.8 秒间的动作只取消；未先闭嘴复位时张嘴不计数（暂停横幅会显示实时张嘴条与闭嘴绿线）。 |

## 项目结构与课程贡献

核心文件是 `vision.py`（相机、面部信号与头动映射）、`speech.py`（麦克风、VAD 与 SenseVoice 识别）、`dictation.py`（听写的待听/结束/取消时序）、`chrome_focus.py`（Chrome 输入框检测）、`interaction.py`（可独立测试的确认状态机）、`mouth_calibration.py`（按人计算张嘴阈值）、`macos.py`（原生系统输入）、`engine.py`（主循环，与界面无关）、`gui.py` 与 `webui/`（pywebview 窗口、叠加层和页面）、`texts.py`（中文文案）、`app.py`（命令行入口）、`experiment.py`（测量与事件日志）。

引擎在后台线程运行，每帧生成一份状态快照；页面通过 pywebview 的 JS API 轮询快照、发送命令。日志中的状态名和原因代码保持英文原值，界面负责翻译，因此新旧日志可以一起汇总。

用户附件《课程大作业安排》要求 Python 可运行项目、两人合作、先完成核心功能再增加改进。可将分工设为视觉与校准，以及交互与 Mac 适配/实验。建议课题名为：**《基于普通摄像头的上肢障碍用户免手操作原型：头动定位与时序双条件确认》**。

头控和张嘴点击已有先例，改进应落在时序确认、个体调参、取消机制与对照实验；不能把调用预训练模型写成自己训练了眼动网络。报告应注明开源和 AI 辅助，并能解释核心逻辑。

来源比较见 [五个参考仓库](docs/REPOSITORIES_zh.md)，依赖与模型说明见 [第三方说明](THIRD_PARTY_NOTICES.md)。
