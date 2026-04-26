#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件夹清理核心逻辑（无 GUI）：扫描空目录、重复文件、大/最近/未使用文件、垃圾扫描、相似图片（感知哈希）等。
供 Web API 或其它脚本引用。
"""

from __future__ import annotations

import hashlib
import heapq
import io
import os
import time
from datetime import datetime
import subprocess
import sys
import threading
import traceback
from collections import defaultdict
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

try:
    from PIL import Image

    _HAS_PIL = True
except ImportError:
    _HAS_PIL = False
    Image = None  # type: ignore[assignment,misc]

try:
    import cv2

    _HAS_CV2 = True
    _CV2_IMPORT_ERROR: Optional[str] = None
except (ImportError, OSError) as _cv2_exc:
    _HAS_CV2 = False
    _CV2_IMPORT_ERROR = f"{type(_cv2_exc).__name__}: {_cv2_exc}"
    cv2 = None  # type: ignore[assignment,misc]

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment,misc]

try:
    import imagehash

    _HAS_IMAGEHASH = True
except ImportError:
    _HAS_IMAGEHASH = False
    imagehash = None  # type: ignore[assignment,misc]

# 与旧版 GUI 一致的重复检测扩展名默认值（Web 前端可传自定义列表）
_DEFAULT_DUP_EXTENSIONS: Tuple[str, ...] = (
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".m4v",
    ".wmv",
    ".flv",
    ".webm",
    ".mp3",
    ".wav",
    ".flac",
    ".aac",
    ".m4a",
    ".jpg",
    ".jpeg",
    ".png",
    ".gif",
    ".webp",
    ".bmp",
    ".tif",
    ".tiff",
    ".pdf",
    ".zip",
    ".rar",
    ".7z",
    ".tar",
    ".gz",
    ".txt",
    ".md",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
)

# 预览 / 相似图片分析（感知哈希）用图片扩展名
_DUP_IMAGE_PREVIEW_EXTS: frozenset = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".gif",
        ".bmp",
        ".webp",
        ".tif",
        ".tiff",
    }
)

_DUP_VIDEO_PREVIEW_EXTS: frozenset = frozenset(
    {
        ".mp4",
        ".mkv",
        ".avi",
        ".mov",
        ".m4v",
        ".wmv",
        ".flv",
        ".webm",
        ".mpeg",
        ".mpg",
        ".3gp",
    }
)
_DUP_PREVIEW_MAX_SIDE = 128
_DUP_PREVIEW_MAX_BYTES = 20 * 1024 * 1024
_DUP_VIDEO_PREVIEW_MAX_BYTES = 2 * 1024 * 1024 * 1024

# (已处理项, 总项或 None, 已读字节累计, 总字节或 None) — Web 端用字节 ETA
ScanProgressFn = Callable[[int, Optional[int], int, Optional[int]], None]


def normalize_extension(s: str) -> str:
    t = (s or "").strip().lower()
    if not t:
        return ""
    return t if t.startswith(".") else f".{t}"


def relpath_display(base: str, path: str) -> str:
    try:
        return os.path.relpath(path, base)
    except ValueError:
        return path


def format_eta_seconds(sec: float) -> str:
    """将秒数格式化为简短中文剩余时间文案。"""
    if sec != sec or sec < 0:  # NaN
        return "—"
    if sec < 1:
        return "不到 1 秒"
    if sec < 60:
        return f"约 {int(sec)} 秒"
    m = int(sec // 60)
    s = int(sec % 60)
    if m < 60:
        return f"约 {m} 分 {s:02d} 秒"
    h, m = divmod(m, 60)
    return f"约 {h} 小时 {m} 分"


def find_empty_dirs(scan_root: str, progress: Optional[ScanProgressFn] = None) -> List[str]:
    """
    找出「无文件且仅包含可一并删除的空子目录链」的目录，按路径深度从深到浅排序。
    使用自底向上思路：先收集所有目录，按深度降序处理，维护 empty_mark。
    """
    scan_root = os.path.abspath(scan_root)
    all_dirs: List[str] = []
    for root, _dirs, _files in os.walk(scan_root, topdown=False, followlinks=False):
        all_dirs.append(root)
        if progress:
            progress(len(all_dirs), None, 0, None)

    n = len(all_dirs)
    total_ops = 2 * n
    if progress and n > 0:
        progress(n, total_ops, 0, None)

    all_dirs.sort(key=lambda p: (-p.count(os.sep), -len(p)))

    empty_mark: Set[str] = set()
    for i, d in enumerate(all_dirs):
        if progress:
            progress(n + i + 1, total_ops, 0, None)
        try:
            names = os.listdir(d)
        except OSError:
            continue

        ok = True
        for name in names:
            p = os.path.join(d, name)
            if not os.path.isdir(p):
                ok = False
                break
            if p not in empty_mark:
                ok = False
                break
        if ok:
            empty_mark.add(d)

    result = sorted(empty_mark, key=lambda p: (-p.count(os.sep), -len(p)))
    return result


def _file_md5(
    path: str,
    chunk: int = 1 << 20,
    progress: Optional[Callable[[], None]] = None,
    progress_bytes: Optional[Callable[[int], None]] = None,
) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            if progress:
                progress()
            if progress_bytes:
                progress_bytes(len(b))
    return h.hexdigest()


def find_duplicate_groups(
    scan_root: str,
    progress: Optional[ScanProgressFn] = None,
    extensions: Optional[Set[str]] = None,
) -> List[Tuple[str, int, List[str]]]:
    """
    返回 [(md5_hex, size, [paths...]), ...]，仅包含至少 2 个文件的组。
    extensions 为 None 或空集时不过滤；否则仅统计后缀（小写带点）在该集合内的文件。
    """
    scan_root = os.path.abspath(scan_root)
    size_map: Dict[int, List[str]] = defaultdict(list)
    ext_filter: Optional[Set[str]] = None
    if extensions:
        ext_filter = {normalize_extension(e) for e in extensions if normalize_extension(e)}
        if not ext_filter:
            ext_filter = None

    indexed = 0
    for root, _dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
        for name in files:
            if ext_filter is not None:
                _base, ext = os.path.splitext(name)
                if ext.lower() not in ext_filter:
                    continue
            p = os.path.join(root, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if not os.path.isfile(p):
                continue
            size_map[st.st_size].append(p)
            indexed += 1
            if progress:
                progress(indexed, None, 0, None)

    files_to_hash = sum(len(paths) for paths in size_map.values() if len(paths) >= 2)
    total_hash_bytes = sum(
        sz * len(paths) for sz, paths in size_map.items() if len(paths) >= 2
    )
    base = indexed
    total_ops = base + files_to_hash
    if progress:
        progress(
            base,
            total_ops if total_ops > 0 else None,
            0,
            total_hash_bytes if total_hash_bytes > 0 else None,
        )

    groups: List[Tuple[str, int, List[str]]] = []
    hashed = 0
    md5_bytes_read = 0
    last_emit_t = [-1.0]

    def emit_md5_progress(items_done: int, force: bool = False) -> None:
        if not progress:
            return
        now = time.time()
        if total_hash_bytes <= 0:
            done_items = total_ops is not None and items_done >= total_ops
            if not done_items and not force and (now - last_emit_t[0] < 0.12):
                return
            last_emit_t[0] = now
            progress(items_done, total_ops if total_ops > 0 else None, 0, None)
            return
        done_bytes = md5_bytes_read >= total_hash_bytes
        if not force and not done_bytes and (now - last_emit_t[0] < 0.12):
            return
        last_emit_t[0] = now
        progress(
            items_done,
            total_ops if total_ops > 0 else None,
            md5_bytes_read,
            total_hash_bytes,
        )

    def on_read_chunk(n: int) -> None:
        nonlocal md5_bytes_read
        md5_bytes_read += n
        emit_md5_progress(base + hashed, force=False)

    for size, paths in size_map.items():
        if len(paths) < 2:
            continue
        hash_map: Dict[str, List[str]] = defaultdict(list)
        for p in paths:
            hashed += 1
            try:
                digest = _file_md5(p, progress=None, progress_bytes=on_read_chunk)
            except OSError:
                emit_md5_progress(base + hashed, force=True)
                continue
            hash_map[digest].append(p)
            emit_md5_progress(base + hashed, force=True)
        for digest, plist in hash_map.items():
            if len(plist) < 2:
                continue
            plist_sorted = sorted(plist)
            groups.append((digest, size, plist_sorted))

    groups.sort(key=lambda g: (-g[1], g[0]))
    return groups


def try_remove_empty_dir(path: str) -> Tuple[bool, str]:
    try:
        os.rmdir(path)
        return True, ""
    except OSError as e:
        return False, str(e)


def try_remove_file(path: str) -> Tuple[bool, str]:
    try:
        os.remove(path)
        return True, ""
    except OSError as e:
        return False, str(e)


def format_byte_size(n: int) -> str:
    """将字节数格式化为人类可读字符串。"""
    x = float(max(0, n))
    i = 0
    units = ("B", "KB", "MB", "GB", "TB")
    while i < len(units) - 1 and x >= 1024.0:
        x /= 1024.0
        i += 1
    if i == 0:
        return f"{int(x)} B"
    return f"{x:.2f} {units[i]}"


def find_top_n_largest_files(
    scan_root: str,
    n: int,
    progress: Optional[Callable[[], None]] = None,
) -> List[Tuple[str, int]]:
    """
    遍历目录下所有常规文件，返回体积最大的前 n 个：[(path, size), ...]，按 size 降序。
    使用容量为 n 的最小堆，避免对全量文件排序。
    """
    scan_root = os.path.abspath(scan_root)
    n = max(1, min(int(n), 10_000))
    heap: List[Tuple[int, str]] = []

    for root, _dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
        for name in files:
            p = os.path.join(root, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if not os.path.isfile(p):
                continue
            sz = int(st.st_size)
            if len(heap) < n:
                heapq.heappush(heap, (sz, p))
            elif sz > heap[0][0]:
                heapq.heapreplace(heap, (sz, p))
            if progress:
                progress()

    heap.sort(key=lambda t: -t[0])
    return [(path, size) for size, path in heap]


def format_local_timestamp(ts: float) -> str:
    """将时间戳格式化为本地日期时间字符串。"""
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, OSError):
        return repr(ts)


def find_top_n_recent_files(
    scan_root: str,
    n: int,
    progress: Optional[Callable[[], None]] = None,
) -> List[Tuple[str, int, float]]:
    """
    按最后修改时间 mtime 找出「最近改动」的前 n 个文件。
    返回 [(path, size, mtime), ...]，mtime 降序（最新在前）。
    """
    scan_root = os.path.abspath(scan_root)
    n = max(1, min(int(n), 10_000))
    heap: List[Tuple[float, int, str]] = []

    for root, _dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
        for name in files:
            p = os.path.join(root, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if not os.path.isfile(p):
                continue
            mt = float(st.st_mtime)
            sz = int(st.st_size)
            if len(heap) < n:
                heapq.heappush(heap, (mt, sz, p))
            elif mt > heap[0][0]:
                heapq.heapreplace(heap, (mt, sz, p))
            if progress:
                progress()

    heap.sort(key=lambda t: -t[0])
    return [(path, sz, mt) for mt, sz, path in heap]


def find_top_n_unused_files(
    scan_root: str,
    n: int,
    progress: Optional[Callable[[], None]] = None,
) -> List[Tuple[str, int, float]]:
    """
    「未使用」启发式：按最后访问时间 atime 找出最久未被访问的前 n 个文件。
    返回 [(path, size, atime), ...]，atime 升序（最久未访问在前）。
    注意：Linux 可能使用 noatime；Windows 上访问时间是否更新与系统策略有关，结果仅供参考。
    """
    scan_root = os.path.abspath(scan_root)
    n = max(1, min(int(n), 10_000))
    heap: List[Tuple[float, int, str]] = []

    for root, _dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
        for name in files:
            p = os.path.join(root, name)
            try:
                st = os.stat(p)
            except OSError:
                continue
            if not os.path.isfile(p):
                continue
            at = float(st.st_atime)
            sz = int(st.st_size)
            if len(heap) < n:
                heapq.heappush(heap, (-at, sz, p))
            elif at < -heap[0][0]:
                heapq.heapreplace(heap, (-at, sz, p))
            if progress:
                progress()

    heap.sort(key=lambda t: -t[0])
    return [(p, sz, -na) for na, sz, p in heap]


# --- 垃圾文件清理（规则 + 可选浏览器缓存目录）---
JUNK_CLEAN_WARN = (
    "有些软件会把“自动保存”的内容也放在 .tmp 类似的路径下。"
    "如果你刚刚经历过软件闪退，先尝试恢复文档，再清理临时文件夹。"
)

JUNK_USER_EXTENSIONS: frozenset = frozenset(
    {
        ".tmp",
        ".temp",
        ".log",
        ".bak",
        ".old",
        ".cache",
        ".crdownload",
        ".part",
    }
)


def _is_junk_user_file(path: str) -> bool:
    base = os.path.basename(path)
    low = base.lower()
    if low == "thumbs.db":
        return True
    return os.path.splitext(low)[1] in JUNK_USER_EXTENSIONS


def _chrome_like_profile_dirs(user_data_dir: str) -> List[str]:
    """Chrome/Edge User Data 下的配置目录（Default、Profile N 等）。"""
    if not user_data_dir or not os.path.isdir(user_data_dir):
        return []
    out: List[str] = []
    try:
        names = os.listdir(user_data_dir)
    except OSError:
        return []
    for name in names:
        if name in ("Default", "System Profile") or name.startswith("Profile "):
            p = os.path.join(user_data_dir, name)
            if os.path.isdir(p):
                out.append(p)
    return out


def _windows_browser_cache_roots() -> List[str]:
    """Windows 下 Chrome / Edge 常见缓存子目录（每个存在的路径单独列出）。"""
    if sys.platform != "win32":
        return []
    la = os.environ.get("LOCALAPPDATA", "")
    if not la:
        return []
    roots: List[str] = []
    cache_leaves = (
        "Cache",
        "Code Cache",
        "GPUCache",
        "ShaderCache",
        "DawnGraphiteCache",
        "DawnWebGPUCache",
    )
    for vendor in (
        (os.path.join(la, "Google", "Chrome", "User Data"), cache_leaves),
        (os.path.join(la, "Microsoft", "Edge", "User Data"), cache_leaves),
    ):
        ud, leaves = vendor
        for prof in _chrome_like_profile_dirs(ud):
            for leaf in leaves:
                p = os.path.join(prof, leaf)
                if os.path.isdir(p):
                    roots.append(p)
    # 去重且稳定顺序
    seen: Set[str] = set()
    uniq: List[str] = []
    for r in roots:
        r = os.path.normpath(r)
        if r not in seen:
            seen.add(r)
            uniq.append(r)
    return uniq


def scan_junk_files(
    scan_root: Optional[str],
    include_browser_cache: bool,
    progress: Optional[Callable[[], None]] = None,
) -> List[Tuple[str, int]]:
    """
    收集可清理的垃圾文件：(绝对路径, 大小)。
    - 用户目录：按扩展名/Thumbs.db 规则（仅常规文件）。
    - 浏览器：在选定缓存目录内枚举文件（建议关闭浏览器后再删）。
    """
    found: Dict[str, int] = {}

    def add_file(p: str) -> None:
        try:
            st = os.stat(p)
        except OSError:
            return
        if not os.path.isfile(p):
            return
        found[os.path.abspath(p)] = int(st.st_size)

    if scan_root and os.path.isdir(scan_root):
        scan_root = os.path.abspath(scan_root)
        for root, _dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
            for name in files:
                p = os.path.join(root, name)
                if _is_junk_user_file(p):
                    add_file(p)
                if progress:
                    progress()

    if include_browser_cache:
        for cdir in _windows_browser_cache_roots():
            for root, _dirs, files in os.walk(cdir, topdown=True, followlinks=False):
                for name in files:
                    add_file(os.path.join(root, name))
                if progress:
                    progress()

    items = sorted(found.items(), key=lambda t: (-t[1], t[0]))
    return [(p, sz) for p, sz in items]


def collect_similar_image_paths(
    scan_root: str,
    max_files: int,
    max_bytes: int = 25 * 1024 * 1024,
    progress: Optional[Callable[[], None]] = None,
) -> List[str]:
    """收集用于相似图片分析的图片路径（与缩略图预览相同扩展名），最多 max_files 个。"""
    scan_root = os.path.abspath(scan_root)
    max_files = max(1, min(int(max_files), 2000))
    out: List[str] = []
    for root, _dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
        for name in files:
            if len(out) >= max_files:
                return out
            ext = os.path.splitext(name)[1].lower()
            if ext not in _DUP_IMAGE_PREVIEW_EXTS:
                continue
            p = os.path.join(root, name)
            try:
                if os.path.isfile(p) and os.path.getsize(p) <= max_bytes:
                    out.append(p)
            except OSError:
                continue
            if progress:
                progress()
    return out


def _path_under_root(root: str, path: str) -> bool:
    try:
        r = os.path.realpath(os.path.abspath(root))
        p = os.path.realpath(os.path.abspath(path))
        return os.path.commonpath([r, p]) == r
    except (ValueError, OSError):
        return False


def collect_similar_image_paths_continue(
    scan_root: str,
    max_files: int,
    previous_input_paths: Sequence[str],
    seed_paths: Sequence[str],
    max_bytes: int = 25 * 1024 * 1024,
    progress: Optional[Callable[[], None]] = None,
) -> List[str]:
    """
    「继续查找」用：先把 seed_paths（用户保留）按顺序纳入，再从盘中遍历，
    跳过上一轮已作为候选的路径 previous_input_paths，补足到 max_files。
    """
    scan_root = os.path.abspath(scan_root)
    max_files = max(1, min(int(max_files), 2000))
    prev_set: Set[str] = {os.path.abspath(p) for p in previous_input_paths}
    out: List[str] = []
    seen: Set[str] = set()

    def try_add(raw: str) -> None:
        if len(out) >= max_files:
            return
        ap = os.path.abspath((raw or "").strip().strip('"').strip("'"))
        if ap in seen:
            return
        if not _path_under_root(scan_root, ap):
            return
        ext = os.path.splitext(ap)[1].lower()
        if ext not in _DUP_IMAGE_PREVIEW_EXTS:
            return
        try:
            if not os.path.isfile(ap) or os.path.getsize(ap) > max_bytes:
                return
        except OSError:
            return
        seen.add(ap)
        out.append(ap)

    for p in seed_paths:
        if len(out) >= max_files:
            return out
        try_add(p)
        if progress:
            progress()

    for root, _dirs, files in os.walk(scan_root, topdown=True, followlinks=False):
        for name in files:
            if len(out) >= max_files:
                return out
            p = os.path.join(root, name)
            ap = os.path.abspath(p)
            if ap in prev_set:
                continue
            try_add(p)
            if progress:
                progress()
    return out


# dHash + pHash 各 64 bit（ImageHash 默认 hash_size=8）→ 合计用于归一化汉明距离
_PHASH_DHASH_MAX_COMBINED_HAMMING = 128.0


def _union_find_similarity_groups(sim: Any, threshold: float) -> List[List[int]]:
    """sim: numpy (n,n) 对称相似度矩阵，元素越大越相似；返回索引组（仅长度>=2）。"""
    assert np is not None
    n = int(sim.shape[0])
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        pa, pb = find(a), find(b)
        if pa != pb:
            parent[pb] = pa

    for i in range(n):
        for j in range(i + 1, n):
            if float(sim[i, j]) >= threshold:
                union(i, j)
    buckets: Dict[int, List[int]] = {}
    for i in range(n):
        r = find(i)
        buckets.setdefault(r, []).append(i)
    return [sorted(v) for v in buckets.values() if len(v) >= 2]


def run_perceptual_hash_similar_groups(
    paths: List[str],
    threshold: float,
    batch_size: int,
    progress: Optional[Callable[[], None]] = None,
) -> Tuple[List[List[str]], List[str]]:
    """
    对 paths 中的图片计算 difference hash (dHash) 与 perceptual hash (pHash)，
    综合相似度 sim = 1 - (hamming_d + hamming_p) / 128，按 sim >= threshold 做并查集分组。
    batch_size 仅保留与 API 兼容，当前实现逐张解码，忽略该参数。
    返回 (相似组列表, 实际成功计算哈希的路径列表)。
    """
    del batch_size  # API 兼容，感知哈希无需神经网络批大小
    if not paths:
        return [], []
    if not _HAS_IMAGEHASH or imagehash is None:
        raise RuntimeError(
            "相似图片分析需要 ImageHash。请执行：pip install ImageHash pillow"
        )
    assert np is not None and Image is not None
    threshold = float(max(0.75, min(threshold, 0.995)))

    paths_ok: List[str] = []
    d_list: List[Any] = []
    p_list: List[Any] = []

    for p in paths:
        try:
            im = Image.open(p).convert("RGB")
            d_list.append(imagehash.dhash(im))
            p_list.append(imagehash.phash(im))
        except Exception:
            continue
        paths_ok.append(p)
        if progress:
            progress()

    n = len(paths_ok)
    if n < 2:
        return [], paths_ok

    sim = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        sim[i, i] = 1.0
        for j in range(i + 1, n):
            h = float(d_list[i] - d_list[j]) + float(p_list[i] - p_list[j])
            s = 1.0 - h / _PHASH_DHASH_MAX_COMBINED_HAMMING
            if s < 0.0:
                s = 0.0
            sim[i, j] = sim[j, i] = s

    groups_i = _union_find_similarity_groups(sim, threshold)
    groups_out = [[paths_ok[i] for i in g] for g in groups_i]
    return groups_out, paths_ok


def duplicate_preview_jpeg(path: str) -> Optional[bytes]:
    """为重复文件列表生成缩略图 JPEG 数据；无法生成时返回 None。"""
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        return None
    try:
        sz = os.path.getsize(path)
    except OSError:
        return None
    _base, ext = os.path.splitext(path)
    ext_l = ext.lower()

    def _resample():
        if not _HAS_PIL or Image is None:
            return None
        try:
            return Image.Resampling.LANCZOS  # type: ignore[attr-defined]
        except AttributeError:
            return Image.LANCZOS  # type: ignore[attr-defined]

    if ext_l in _DUP_IMAGE_PREVIEW_EXTS:
        if sz > _DUP_PREVIEW_MAX_BYTES:
            return None
        if not _HAS_PIL or Image is None:
            return None
        resample = _resample()
        if resample is None:
            return None
        try:
            with Image.open(path) as im:
                im = im.convert("RGBA")
                im.thumbnail((_DUP_PREVIEW_MAX_SIDE, _DUP_PREVIEW_MAX_SIDE), resample)
                buf = io.BytesIO()
                im.convert("RGB").save(buf, format="JPEG", quality=85, optimize=True)
                return buf.getvalue()
        except Exception:
            return None

    if ext_l in _DUP_VIDEO_PREVIEW_EXTS:
        if sz > _DUP_VIDEO_PREVIEW_MAX_BYTES:
            return None
        if not _HAS_PIL or not _HAS_CV2 or Image is None or cv2 is None:
            return None
        resample = _resample()
        if resample is None:
            return None
        try:
            cap = cv2.VideoCapture(path)
            if not cap.isOpened():
                return None
            try:
                ok, frame = cap.read()
            finally:
                cap.release()
            if not ok or frame is None:
                return None
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            im = Image.fromarray(rgb)
            im.thumbnail((_DUP_PREVIEW_MAX_SIDE, _DUP_PREVIEW_MAX_SIDE), resample)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=85, optimize=True)
            return buf.getvalue()
        except Exception:
            return None

    return None


def open_folder_in_file_manager(folder: str) -> Tuple[bool, str]:
    """在系统文件管理器中打开文件夹（Windows 资源管理器 / macOS Finder / Linux xdg-open）。"""
    folder = os.path.normpath(os.path.abspath(folder))
    if not os.path.isdir(folder):
        return False, "路径不存在或不是文件夹。"
    try:
        if sys.platform == "win32":
            # 使用独立进程打开资源管理器，避免 os.startfile 偶发阻塞 UI 线程
            subprocess.Popen(
                ["explorer", folder],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
            )
        elif sys.platform == "darwin":
            subprocess.Popen(["open", folder])
        else:
            subprocess.Popen(["xdg-open", folder])
        return True, ""
    except OSError as e:
        return False, str(e)
