#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件分类：先提取特征 → 粗分类（大类）→ 细分类 → 输出置信度与建议动作。

第一层大类：image / video / audio / document / archive / code / other
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, Final, List, Literal, Optional, Tuple

# --- 大类（与需求一致）---
CoarseLabel = Literal["image", "video", "audio", "document", "archive", "code", "other"]

# 扩展名（小写、带点）→ 粗类
_EXT_TO_COARSE: Dict[str, CoarseLabel] = {}
for _ext in (
    ".jpg",
    ".jpeg",
    ".png",
    ".webp",
    ".gif",
    ".bmp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
    ".avif",
):
    _EXT_TO_COARSE[_ext] = "image"
for _ext in (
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
):
    _EXT_TO_COARSE[_ext] = "video"
for _ext in (
    ".mp3",
    ".wav",
    ".flac",
    ".aac",
    ".m4a",
    ".ogg",
    ".opus",
    ".wma",
    ".aiff",
    ".ape",
):
    _EXT_TO_COARSE[_ext] = "audio"
for _ext in (
    ".pdf",
    ".docx",
    ".pptx",
    ".doc",
    ".ppt",
    ".xls",
    ".xlsx",
    ".odt",
    ".ods",
    ".odp",
    ".rtf",
    ".txt",
    ".md",
    ".csv",
    ".epub",
):
    _EXT_TO_COARSE[_ext] = "document"
for _ext in (".zip", ".rar", ".7z", ".tar", ".gz", ".bz2", ".xz", ".zst", ".lz4"):
    _EXT_TO_COARSE[_ext] = "archive"
for _ext in (
    ".py",
    ".pyw",
    ".pyi",
    ".js",
    ".mjs",
    ".cjs",
    ".ts",
    ".tsx",
    ".jsx",
    ".java",
    ".kt",
    ".kts",
    ".c",
    ".h",
    ".cc",
    ".cpp",
    ".cxx",
    ".hpp",
    ".cs",
    ".go",
    ".rs",
    ".rb",
    ".php",
    ".swift",
    ".scala",
    ".clj",
    ".lua",
    ".r",
    ".sql",
    ".sh",
    ".bash",
    ".zsh",
    ".ps1",
    ".bat",
    ".cmd",
    ".html",
    ".htm",
    ".css",
    ".scss",
    ".sass",
    ".less",
    ".vue",
    ".svelte",
    ".json",
    ".jsonc",
    ".xml",
    ".yml",
    ".yaml",
    ".toml",
    ".ini",
    ".cfg",
    ".dockerfile",
):
    _EXT_TO_COARSE[_ext] = "code"

# Dockerfile 无扩展名：单独处理
_SPECIAL_BASENAMES_CODE: Final[frozenset] = frozenset(
    {"dockerfile", "makefile", "gnumakefile", "cmakelists.txt"}
)


def normalize_extension(s: str) -> str:
    t = (s or "").strip().lower()
    if not t:
        return ""
    return t if t.startswith(".") else f".{t}"


@dataclass(frozen=True)
class FileFeatures:
    """从路径与 stat 抽取的轻量特征（不读文件内容）。"""

    path: str
    basename: str
    extension: str  # 小写带点，可能为空
    stem: str
    size_bytes: int
    mtime: float
    is_file: bool
    stat_error: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "basename": self.basename,
            "extension": self.extension,
            "stem": self.stem,
            "size_bytes": self.size_bytes,
            "mtime": self.mtime,
            "is_file": self.is_file,
            "stat_error": self.stat_error,
        }


def extract_file_features(path: str) -> FileFeatures:
    """获取文件特征：路径拆分 + os.stat（失败时仍返回路径类特征）。"""
    path = os.path.abspath(path)
    base = os.path.basename(path)
    stem, ext = os.path.splitext(base)
    ext_n = ext.lower() if ext else ""
    size_b = 0
    mtime = 0.0
    is_file = False
    stat_err: Optional[str] = None
    try:
        st = os.stat(path)
        size_b = int(st.st_size)
        mtime = float(st.st_mtime)
        is_file = os.path.isfile(path)
    except OSError as e:
        stat_err = f"{type(e).__name__}: {e}"
    return FileFeatures(
        path=path,
        basename=base,
        extension=ext_n,
        stem=stem,
        size_bytes=size_b,
        mtime=mtime,
        is_file=is_file,
        stat_error=stat_err,
    )


def _basename_rule_coarse(basename_lower: str) -> Optional[CoarseLabel]:
    if basename_lower in _SPECIAL_BASENAMES_CODE:
        return "code"
    return None


def classify_coarse(features: FileFeatures) -> Tuple[CoarseLabel, str]:
    """
    粗分类：优先扩展名表，其次无扩展名时的文件名规则。
    返回 (大类, 简短依据)。
    """
    if features.stat_error:
        return "other", "无法 stat，仅按路径推断"
    if not features.is_file:
        return "other", "非普通文件"

    b_low = features.basename.lower()
    by_name = _basename_rule_coarse(b_low)
    if by_name is not None:
        return by_name, "文件名规则（如 Dockerfile）"

    ext = features.extension
    if ext and ext in _EXT_TO_COARSE:
        return _EXT_TO_COARSE[ext], f"扩展名 {ext}"

    if not ext:
        return "other", "无扩展名"

    return "other", f"扩展名 {ext} 未列入已知表"


# 细分类标签：人类可读子类型
def classify_fine(features: FileFeatures, coarse: CoarseLabel) -> Tuple[str, str]:
    """
    细分类：在大类下给出子类型与一句说明。
    返回 (fine_label, detail).
    """
    ext = features.extension

    if coarse == "image":
        raster = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff"}
        modern = {".heic", ".heif", ".avif"}
        if ext in raster:
            return "光栅图片", f"常见位图 {ext}"
        if ext in modern:
            return "高效/容器型图片", ext
        return "图片", ext or "未知子类"

    if coarse == "video":
        return "视频容器", ext or "未知容器"

    if coarse == "audio":
        return "音频", ext or "未知编码封装"

    if coarse == "document":
        if ext == ".pdf":
            return "PDF", "便携式文档"
        if ext in (".docx", ".doc"):
            return "Word 文档", ext
        if ext in (".pptx", ".ppt"):
            return "演示文稿", ext
        if ext in (".xlsx", ".xls"):
            return "表格", ext
        if ext in (".txt", ".md", ".csv"):
            return "纯文本/笔记", ext
        if ext in (".odt", ".ods", ".odp"):
            return "OpenDocument", ext
        return "办公/文档", ext or "通用文档"

    if coarse == "archive":
        if ext == ".zip":
            return "ZIP 压缩包", "最常见归档格式"
        if ext == ".rar":
            return "RAR 压缩包", ext
        if ext == ".7z":
            return "7-Zip 压缩包", ext
        if ext in (".tar", ".gz", ".bz2", ".xz", ".zst", ".lz4"):
            return "tar/压缩流", ext
        return "归档", ext or "未知归档类型"

    if coarse == "code":
        if ext in (".py", ".pyw", ".pyi"):
            return "Python", ext
        if ext in (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx"):
            return "JavaScript/TypeScript", ext
        if ext in (".html", ".htm", ".css", ".vue", ".svelte"):
            return "Web 前端", ext
        if ext in (".json", ".jsonc", ".xml", ".yml", ".yaml", ".toml"):
            return "配置/数据交换", ext
        if ext in (".go", ".rs", ".java", ".cs", ".c", ".h", ".cpp", ".hpp"):
            return "系统/应用语言", ext
        if b_low := features.basename.lower():
            if b_low in _SPECIAL_BASENAMES_CODE:
                return "构建/容器脚本", features.basename
        return "源代码/脚本", ext or "无扩展名源码"

    return "未分类", "归入 other"


def _confidence_for(
    features: FileFeatures,
    coarse: CoarseLabel,
    coarse_reason: str,
) -> float:
    """0~1：已知扩展名较高；无扩展名/异常较低。"""
    if features.stat_error or not features.is_file:
        return 0.35
    ext = features.extension
    if coarse == "other":
        if not ext:
            return 0.45
        return 0.55
    if ext and ext in _EXT_TO_COARSE and _EXT_TO_COARSE[ext] == coarse:
        return 0.94
    if coarse == "code" and features.basename.lower() in _SPECIAL_BASENAMES_CODE:
        return 0.88
    return 0.72


def _suggested_action(coarse: CoarseLabel, fine: str) -> str:
    if coarse == "image":
        return "可放入图片库或按相册整理；删除前建议预览确认。"
    if coarse == "video":
        return "可归入视频库；大文件可结合体积与修改时间决定是否归档或转码。"
    if coarse == "audio":
        return "可导入音乐库或备份；注意版权与个人录音区分。"
    if coarse == "document":
        return "建议保留至文档目录并按项目/日期归档；重要文件删除前打开确认。"
    if coarse == "archive":
        return "解压前确认来源与杀毒扫描；不明压缩包勿随意解压。"
    if coarse == "code":
        return "可能属于项目目录，勿批量误删；整理前确认是否仍为活跃工程。"
    return "类型不明确，建议人工查看内容与来源后再决定移动或删除。"


CLASSIFICATION_DISCLAIMER = (
    "启发式分类，非最终认定；不会自动移动或删除文件，整理前请人工确认。"
)


@dataclass
class ClassificationResult:
    features: FileFeatures
    coarse: CoarseLabel
    coarse_reason: str
    fine: str
    fine_detail: str
    confidence: float
    suggested_action: str
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": self.features.path,
            "coarse": self.coarse,
            "coarse_reason": self.coarse_reason,
            "fine": self.fine,
            "fine_detail": self.fine_detail,
            "confidence": round(self.confidence, 4),
            "suggested_action": self.suggested_action,
            "notes": list(self.notes),
            "features": self.features.to_dict(),
            "classification_disclaimer": CLASSIFICATION_DISCLAIMER,
        }


def classify_file(path: str) -> ClassificationResult:
    """
    完整流水线：特征 → 粗分类 → 细分类 → 置信度与建议动作。
    """
    feat = extract_file_features(path)
    coarse, coarse_reason = classify_coarse(feat)
    fine, fine_detail = classify_fine(feat, coarse)
    conf = _confidence_for(feat, coarse, coarse_reason)
    action = _suggested_action(coarse, fine)
    notes: List[str] = []
    if feat.stat_error:
        notes.append(f"stat: {feat.stat_error}")
    return ClassificationResult(
        features=feat,
        coarse=coarse,
        coarse_reason=coarse_reason,
        fine=fine,
        fine_detail=fine_detail,
        confidence=max(0.0, min(1.0, conf)),
        suggested_action=action,
        notes=notes,
    )


def classify_paths(paths: List[str]) -> List[ClassificationResult]:
    return [classify_file(p) for p in paths]
