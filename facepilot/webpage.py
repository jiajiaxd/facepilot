"""把 webui/ 下的页面内联成单个 HTML 字符串。

运行时直接交给 pywebview（不依赖本地 HTTP 服务或外部资源），
``--render-preview`` 也用同一份页面，只是额外注入一个固定状态。
"""
import json
from pathlib import Path
import re

WEBUI = Path(__file__).resolve().parent / "webui"
PAGES = ("main", "overlay")


def _inline(html):
    def css(match):
        return "<style>\n" + (WEBUI / match.group(1)).read_text(encoding="utf-8") + "</style>"

    def js(match):
        return "<script>\n" + (WEBUI / match.group(1)).read_text(encoding="utf-8") + "</script>"

    html = re.sub(r'<link rel="stylesheet" href="([\w.-]+\.css)">', css, html)
    return re.sub(r'<script src="([\w.-]+\.js)"></script>', js, html)


def page(name, preview=None):
    if name not in PAGES:
        raise ValueError(f"未知页面：{name}")
    html = _inline((WEBUI / f"{name}.html").read_text(encoding="utf-8"))
    if preview is not None:
        data = json.dumps(preview, ensure_ascii=False).replace("</", "<\\/")
        html = html.replace("</head>", f"<script>window.FACEPILOT_PREVIEW = {data};</script>\n</head>", 1)
    return html
