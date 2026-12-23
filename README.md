# FacePilot

FacePilot 是一款用普通摄像头控制 macOS 鼠标的开源工具。轻移头部定位指针，停稳后短暂张嘴再闭嘴即可点击。FacePilot 还支持三连眨拖拽窗口和 Chrome 中文语音输入。

## 快速开始

准备 macOS 13 或更高版本、Python 3.11 或 3.12 和 [PDM](https://pdm-project.org/)。首次安装需要联网下载依赖和模型。

```bash
git clone https://github.com/jiajiaxd/facepilot.git
cd facepilot
bash setup_mac.command
pdm run practice
```

允许终端访问摄像头，按提示校准头部位置和张嘴幅度。练习模式只控制窗口内的指针。将指针移到目标上，等进度环变为金色，再张嘴并闭嘴完成第一次点击。

## 控制系统鼠标

在「系统设置 → 隐私与安全性 → 辅助功能」中授权启动 FacePilot 的应用。使用听写时还需授予麦克风权限。

**系统模式默认录制摄像头画面**，校准和暂停期间也会录像。视频保存在本机 `logs/camera_*.mp4`。以下命令均已关闭录像。

| 用途 | 命令 |
| --- | --- |
| 控制主屏幕鼠标 | `pdm run control --no-record` |
| 同时启用 Chrome 本地听写 | `pdm run dictate --no-record` |

校准完成后，系统鼠标保持暂停。先闭嘴，再持续张嘴约 1.8 秒即可启动。重复这个动作可以暂停或恢复。听写期间张嘴手势暂时停用。

## 开发与文档

运行 `pdm run test` 执行自动化测试。没有摄像头时，可用 `pdm run practice --simulate` 体验模拟操作。

[使用指南与常见问题](docs/GUIDE_zh.md) · [Mac 测试清单](docs/MAC_TEST_PLAN_zh.md) · [验证记录](docs/VALIDATION_zh.md) · [实验设计](docs/RESEARCH_zh.md)

## 许可证

项目代码采用 [MIT 许可证](LICENSE)。下载的模型和第三方依赖遵循各自的许可条款。
