"""Web 服务绑定：避免 WinError 10048 端口占用。"""

from __future__ import annotations

import os
import socket
from typing import Tuple


def bind_ok(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind((host, port))
            return True
        except OSError:
            return False


def resolve_host_port(
    default_port: int = 8765,
    max_scan: int = 50,
) -> Tuple[str, int]:
    """
    返回 (host, port)。
    若环境变量 FOLDER_CLEANER_PORT 为合法整数且可绑定则用之；
    否则从 default_port 起递增扫描直至可绑定。
    """
    host = os.environ.get("FOLDER_CLEANER_HOST", "127.0.0.1").strip() or "127.0.0.1"
    raw = os.environ.get("FOLDER_CLEANER_PORT", "").strip()
    if raw.isdigit():
        p = int(raw)
        if bind_ok(host, p):
            return host, p
    for p in range(default_port, default_port + max_scan):
        if bind_ok(host, p):
            return host, p
    raise RuntimeError(
        f"无法在 {host}:{default_port}~{default_port + max_scan - 1} 找到可用 TCP 端口，"
        "请关闭占用端口的进程或设置 FOLDER_CLEANER_PORT。"
    )
