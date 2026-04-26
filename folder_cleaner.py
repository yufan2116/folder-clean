#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
原 Tkinter GUI 已移除。请使用 Web 前后端：

  python api_server.py

浏览器访问 http://127.0.0.1:8765（若占用则自动换端口，见控制台打印）
核心逻辑见 folder_cleaner_logic.py（可被脚本 import）。
"""

from __future__ import annotations


def main() -> None:
    import uvicorn

    from port_util import resolve_host_port

    host, port = resolve_host_port()
    print(f"\n文件夹清理 Web 界面： http://{host}:{port}\n")
    uvicorn.run(
        "api_server:app",
        host=host,
        port=port,
        log_level="info",
    )


if __name__ == "__main__":
    main()
