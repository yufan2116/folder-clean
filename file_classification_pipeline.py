#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件分类整体流水线（Step 1～5）

Step 1 扫描：path / filename / extension / size / 创建与修改时间 / 父目录 / 可选 hash
Step 2 特征：通用（文件名/路径关键词、同目录命名相似、连拍统计）+ 按大类提取
    图片：宽高、宽高比、体积、EXIF、OCR 字数与样例、pHash、像素亮度/近白占比、透明通道、
    可选 CLIP embedding（include_clip_embedding=True）
Step 3 规则优先：图片按 A/B/C/D/E（截屏/相机照/扫描与笔记/梗图/票据证件）等可解释规则打分
Step 4 模型辅助：图片用流水线专用 CLIP 五提示（screenshot / scanned_document / camera_photo /
    meme_sticker / id_receipt）展开后与规则融合，默认 0.65×规则 + 0.35×CLIP（image_rule_weight）
Step 5 输出：主标签、备选标签、证据、置信度、建议动作——均为「建议」非绝对判决；
    可解释（摘要+证据链）、可撤销（不自动移动/删除，须用户确认）

相似聚类：cluster_images_by_clip_cosine(paths) 基于 embedding 余弦传递闭包分组。

用法：
    from file_classification_pipeline import classify_file_full_pipeline
    out = classify_file_full_pipeline(
        path,
        same_folder_filenames=[...],
        peer_mtimes=[("a.png", mtime), ...],
    )
    print(out.to_dict())
"""

from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import file_classifier as fc
import file_classifier_semantic as sem

# ---------------------------------------------------------------------------
# Step 1：扫描记录
# ---------------------------------------------------------------------------


@dataclass
class ScanRecord:
    path: str
    filename: str
    extension: str
    size: int
    created_time: float
    modified_time: float
    parent_folder: str
    content_hash: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "path": self.path,
            "filename": self.filename,
            "extension": self.extension,
            "size": self.size,
            "created_time": self.created_time,
            "modified_time": self.modified_time,
            "parent_folder": self.parent_folder,
            "content_hash": self.content_hash,
        }


def _creation_timestamp(st: os.stat_result) -> float:
    """优先 birthtime（macOS 等），否则 st_ctime（Windows 上多为创建时间）。"""
    if getattr(st, "st_birthtime", None) is not None:
        return float(st.st_birthtime)
    return float(st.st_ctime)


def scan_file(
    path: str,
    *,
    compute_hash: bool = False,
    hash_max_bytes: int = 0,
) -> ScanRecord:
    """
    Step 1：读取单个文件的基本信息。
    hash_max_bytes>0 时仅哈希前 N 字节（大文件省时间）；0 表示全文件。
    """
    ap = os.path.abspath(path)
    parent = str(Path(ap).parent)
    name = os.path.basename(ap)
    ext = Path(name).suffix.lower()
    st = os.stat(ap)
    size = int(st.st_size)
    ctime = _creation_timestamp(st)
    mtime = float(st.st_mtime)
    h: Optional[str] = None
    if compute_hash:
        h = _file_md5_partial(ap, hash_max_bytes)
    return ScanRecord(
        path=ap,
        filename=name,
        extension=ext,
        size=size,
        created_time=ctime,
        modified_time=mtime,
        parent_folder=parent,
        content_hash=h,
    )


def _file_md5_partial(path: str, max_bytes: int = 0) -> str:
    h = hashlib.md5()
    chunk = 1 << 20
    nread = 0
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
            nread += len(b)
            if max_bytes and nread >= max_bytes:
                break
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Step 2：特征包
# ---------------------------------------------------------------------------


@dataclass
class CommonFeatures:
    basename: str
    filename_lower: str
    path_lower: str
    filename_keywords: List[str]
    path_keywords: List[str]
    naming_similarity_score: float
    naming_similarity_note: str
    stem_lower: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "basename": self.basename,
            "filename_keywords": list(self.filename_keywords),
            "path_keywords": list(self.path_keywords),
            "naming_similarity_score": round(self.naming_similarity_score, 4),
            "naming_similarity_note": self.naming_similarity_note,
            "stem_lower": self.stem_lower,
        }


@dataclass
class ImageFeatures:
    """图片 Step 2：文件名/路径在 CommonFeatures；此处为像素与内容侧特征。"""

    file_size_bytes: int = 0
    width: int = 0
    height: int = 0
    aspect_ratio: float = 0.0
    exif_time: Optional[float] = None
    has_exif_datetime: bool = False
    ocr_char_count: int = 0
    ocr_text_sample: str = ""
    perceptual_hash: Optional[str] = None
    pixel_mean_luma: Optional[float] = None
    pixel_near_white_ratio: Optional[float] = None
    has_alpha: bool = False
    burst_peer_count: int = 0
    folder_image_peer_count: int = 0
    clip_embedding_dim: int = 0
    clip_embedding_head: Optional[List[float]] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "file_size_bytes": self.file_size_bytes,
            "width": self.width,
            "height": self.height,
            "aspect_ratio": round(self.aspect_ratio, 4),
            "exif_time": self.exif_time,
            "has_exif_datetime": self.has_exif_datetime,
            "ocr_char_count": self.ocr_char_count,
            "ocr_text_sample": (self.ocr_text_sample[:200] + "…")
            if len(self.ocr_text_sample) > 200
            else self.ocr_text_sample,
            "perceptual_hash": self.perceptual_hash,
            "pixel_mean_luma": round(self.pixel_mean_luma, 2) if self.pixel_mean_luma is not None else None,
            "pixel_near_white_ratio": round(self.pixel_near_white_ratio, 4)
            if self.pixel_near_white_ratio is not None
            else None,
            "has_alpha": self.has_alpha,
            "burst_peer_count": self.burst_peer_count,
            "folder_image_peer_count": self.folder_image_peer_count,
            "clip_embedding_dim": self.clip_embedding_dim,
            "clip_embedding_head": list(self.clip_embedding_head) if self.clip_embedding_head else None,
        }


@dataclass
class VideoFeatures:
    duration_sec: float = 0.0
    frame_count: int = 0
    fps: float = 0.0
    width: int = 0
    height: int = 0
    aspect_ratio: float = 0.0
    filename_season_episode: Optional[str] = None
    filename_year: Optional[int] = None
    fansub_markers: List[str] = field(default_factory=list)
    folder_video_peer_count: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "duration_sec": round(self.duration_sec, 3),
            "frame_count": self.frame_count,
            "fps": round(self.fps, 3),
            "width": self.width,
            "height": self.height,
            "aspect_ratio": round(self.aspect_ratio, 4),
            "filename_season_episode": self.filename_season_episode,
            "filename_year": self.filename_year,
            "fansub_markers": list(self.fansub_markers),
            "folder_video_peer_count": self.folder_video_peer_count,
        }


@dataclass
class DocumentFeatures:
    title_guess: str = ""
    page_count: int = 0
    text_char_count: int = 0
    text_keywords_hit: List[str] = field(default_factory=list)
    filename_pattern_note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "title_guess": self.title_guess,
            "page_count": self.page_count,
            "text_char_count": self.text_char_count,
            "text_keywords_hit": list(self.text_keywords_hit),
            "filename_pattern_note": self.filename_pattern_note,
        }


@dataclass
class FeatureBundle:
    coarse: fc.CoarseLabel
    common: CommonFeatures
    image: Optional[ImageFeatures] = None
    video: Optional[VideoFeatures] = None
    document: Optional[DocumentFeatures] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"coarse": self.coarse, "common": self.common.to_dict()}
        if self.image:
            d["image"] = self.image.to_dict()
        if self.video:
            d["video"] = self.video.to_dict()
        if self.document:
            d["document"] = self.document.to_dict()
        return d


# --- 通用：文件名 / 路径关键词与相似命名 ---

_FN_KEYWORD_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("screenshot", re.compile(r"screenshot|截屏|截图|screencap|screen\s*shot", re.I)),
    ("note_name", re.compile(r"\bnote\b|笔记|memo|便签", re.I)),
    ("camera_roll", re.compile(r"^img_|^dsc_|^p\d{3,}|^20\d{6}_|wechat|微信|wx_camera", re.I)),
    ("scan", re.compile(r"scan|扫描|合同|发票|收据", re.I)),
    ("ppt", re.compile(r"ppt|slides|幻灯|演示", re.I)),
    ("homework", re.compile(r"作业|homework|assignment|习题|实验报告", re.I)),
    ("subtitle_group", re.compile(r"\[.{1,12}\]|字幕组|汉化|压制", re.I)),
)

_IMG_EXT: frozenset = frozenset(
    {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tif", ".tiff", ".heic", ".avif"}
)

_VIDEO_EXT: frozenset = frozenset(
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

_PATH_KEYWORD_PATTERNS: Tuple[Tuple[str, re.Pattern], ...] = (
    ("download", re.compile(r"download|下载|chrome|edge", re.I)),
    ("desktop", re.compile(r"desktop|桌面", re.I)),
    ("screenshot_folder", re.compile(r"screenshot|截图|截屏", re.I)),
    ("course", re.compile(r"course|课件|lecture|教程", re.I)),
)

_TV_PATTERNS = [
    re.compile(r"\bS(\d{1,2})E(\d{1,3})\b", re.I),
    re.compile(r"第\s*(\d+)\s*集", re.I),
    re.compile(r"\bEP\s*(\d{1,3})\b", re.I),
    re.compile(r"Season\s*(\d+).*Episode\s*(\d+)", re.I),
]
_YEAR_PATTERN = re.compile(r"(19|20)\d{2}")


def _match_keyword_labels(patterns: Tuple[Tuple[str, re.Pattern], ...], text: str) -> List[str]:
    out: List[str] = []
    for label, pat in patterns:
        if pat.search(text):
            out.append(label)
    return out


def _peer_naming_similarity(filename: str, peers: Optional[Sequence[str]]) -> Tuple[float, str]:
    if not peers:
        return 0.0, "无同目录参照"
    stem = Path(filename).stem.lower()
    if len(stem) < 2:
        return 0.0, "文件名过短"
    n = 0
    for p in peers:
        if os.path.basename(p) == filename:
            continue
        ost = Path(os.path.basename(p)).stem.lower()
        if ost == stem:
            continue
        pre = os.path.commonprefix([stem, ost])
        if len(pre) >= max(6, min(len(stem), len(ost)) // 2):
            n += 1
            continue
        for suf in ("(1)", "(2)", "_1", "_2", " copy", "副本"):
            if stem.startswith(ost) or ost.startswith(stem) or stem.replace(suf, "") == ost:
                n += 1
                break
    score = min(1.0, n * 0.15)
    return score, f"同目录疑似连拍/副本≈{n}个"


def _parse_video_filename_meta(name: str) -> Tuple[Optional[str], Optional[int], List[str]]:
    ep: Optional[str] = None
    for pat in _TV_PATTERNS:
        m = pat.search(name)
        if m:
            ep = m.group(0)
            break
    year: Optional[int] = None
    ym = _YEAR_PATTERN.search(name)
    if ym:
        try:
            year = int(ym.group(0))
        except ValueError:
            year = None
    fansub: List[str] = []
    if re.search(r"\[.{1,12}\]", name):
        fansub.append("bracket_tag")
    if re.search(r"字幕组|汉化组", name):
        fansub.append("fansub_cn")
    return ep, year, fansub


def _video_metrics(path: str) -> Tuple[float, int, float, int, int]:
    try:
        import cv2
    except ImportError:
        return 0.0, 0, 0.0, 0, 0
    cap = cv2.VideoCapture(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        dur = (n / fps) if fps > 1e-3 else 0.0
        return dur, n, fps, w, h
    finally:
        cap.release()


def _image_metrics(path: str) -> Tuple[int, int, float, Optional[float], Optional[str]]:
    w = h = 0
    ar = 0.0
    exif_t: Optional[float] = None
    phash: Optional[str] = None
    try:
        from PIL import Image
        from PIL.ExifTags import TAGS
    except ImportError:
        return w, h, ar, exif_t, phash
    try:
        with Image.open(path) as im:
            w, h = im.size
            ar = (w / h) if h else 0.0
            ex = im.getexif()
            if ex:
                for k, v in ex.items():
                    tag = TAGS.get(k, k)
                    if tag in ("DateTimeOriginal", "DateTime", "DateTimeDigitized") and isinstance(
                        v, str
                    ):
                        try:
                            import datetime as _dt

                            exif_t = _dt.datetime.strptime(
                                v[:19], "%Y:%m:%d %H:%M:%S"
                            ).timestamp()
                            break
                        except (ValueError, OSError):
                            pass
    except Exception:
        pass
    try:
        import imagehash

        with Image.open(path) as im2:
            phash = str(imagehash.phash(im2))
    except Exception:
        phash = None
    return w, h, ar, exif_t, phash


def _image_pixel_stats(path: str) -> Tuple[Optional[float], Optional[float], bool]:
    """缩略采样后的亮度均值、[0,255] 近白占比、是否有透明通道。"""
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return None, None, False
    try:
        with Image.open(path) as im:
            has_alpha = im.mode in ("RGBA", "LA") or "transparency" in im.info
            rgb = im.convert("RGB")
            rgb.thumbnail((320, 320))
            arr = np.asarray(rgb, dtype=np.float32)
            gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
            mean = float(np.mean(gray))
            near_white = float(np.mean(gray > 235.0))
            return mean, near_white, has_alpha
    except Exception:
        return None, None, False


def _near_ratio(actual: float, target: float, rel_tol: float) -> bool:
    if actual <= 0 or target <= 0:
        return False
    return abs(actual - target) / target <= rel_tol


def _common_screen_aspect_match(ar: float) -> Tuple[bool, str]:
    """常见显示器/手机截图像素比 w/h。"""
    pairs = [
        (16 / 9, "16:9"),
        (16 / 10, "16:10"),
        (4 / 3, "4:3"),
        (3 / 2, "3:2"),
        (21 / 9, "21:9"),
        (9 / 16, "9:16"),
        (10 / 16, "10:16"),
    ]
    for t, name in pairs:
        if _near_ratio(ar, t, 0.09) or _near_ratio(ar, 1.0 / t, 0.09):
            return True, name
    return False, ""


def _phone_photo_aspect_match(ar: float) -> bool:
    for t in (4 / 3, 3 / 4, 16 / 9, 9 / 16, 1.0):
        if _near_ratio(ar, t, 0.085) or _near_ratio(ar, 1.0 / t, 0.085):
            return True
    return False


def _aspect_close_a4(ar: float, tol: float = 0.08) -> bool:
    a4p = 210 / 297
    a4l = 297 / 210
    return abs(ar - a4p) <= tol or abs(ar - a4l) <= tol


def _receipt_strip_aspect(ar: float) -> bool:
    return ar > 0 and (ar < 0.52 or ar > 2.8)


_CAMERA_STEM_RE = re.compile(r"^(img|dsc|pxl)_?\d+", re.I)


def _burst_peer_count(
    my_name: str,
    my_mtime: float,
    peer_mtimes: Optional[Sequence[Tuple[str, float]]],
    window_sec: float = 90.0,
) -> int:
    if not peer_mtimes:
        return 0
    n = 0
    for name, mt in peer_mtimes:
        if name == my_name:
            continue
        if abs(float(mt) - float(my_mtime)) <= window_sec:
            n += 1
    return n


def _folder_image_peer_count(filenames: Optional[Sequence[str]]) -> int:
    if not filenames:
        return 0
    c = 0
    for f in filenames:
        if Path(f).suffix.lower() in _IMG_EXT:
            c += 1
    return c


def _folder_video_peer_count(filenames: Optional[Sequence[str]]) -> int:
    if not filenames:
        return 0
    return sum(1 for f in filenames if Path(f).suffix.lower() in _VIDEO_EXT)


def _video_episode_patterns(lower: str) -> Tuple[bool, List[str]]:
    """是否像剧集命名，及命中标签列表。"""
    hits: List[str] = []
    if re.search(r"s\d{1,2}e\d{1,3}\b", lower) or re.search(r"\bs\d{1,2}\s*e\d{1,3}\b", lower):
        hits.append("SxxExx")
    if re.search(r"第\s*\d+\s*集", lower) or re.search(r"\bep\s*\d{1,3}\b", lower):
        hits.append("集/EP")
    if re.search(r"season\s*\d+", lower):
        hits.append("SeasonN")
    return (len(hits) > 0), hits


_RE_MOVIE_RELEASE_TAG = re.compile(
    r"bluray|blu-?ray|web-?dl|webrip|x264|x265|hevc|h\.?264|h\.?265|1080p|2160p|720p|remux",
    re.I,
)


def _video_anime_episode_hint(lower: str) -> bool:
    return bool(re.search(r"第\s*\d+\s*话", lower))


def _ocr_receipt_id_signals(text: str) -> Tuple[float, List[str]]:
    """OCR 内金额/日期/编号等 → id_receipt 规则加分。"""
    if not text:
        return 0.0, []
    bonus = 0.0
    hits: List[str] = []
    if re.search(r"[￥¥]\s*[\d,]+\.?\d*", text):
        bonus += 0.35
        hits.append("金额(￥)")
    if re.search(r"\d{4}[-/年]\d{1,2}[-/月]\d{1,2}", text):
        bonus += 0.12
        hits.append("日期样式")
    if re.search(r"订单|单号|NO\.?\s*\d|发票代码|纳税人识别|商户", text, re.I):
        bonus += 0.2
        hits.append("票据字段词")
    if re.search(r"身份证|公民身份|有效期", text):
        bonus += 0.25
        hits.append("证件词")
    return min(0.95, bonus), hits


def _document_metrics(path: str, ext: str) -> DocumentFeatures:
    df = DocumentFeatures()
    ext_l = ext.lower()
    if ext_l == ".pdf":
        try:
            from pypdf import PdfReader

            r = PdfReader(path)
            df.page_count = len(r.pages)
            if r.pages:
                t0 = r.pages[0].extract_text() or ""
                df.text_char_count = sum(
                    len((p.extract_text() or "")[:5000]) for p in r.pages[:30]
                )
                line = (t0.split("\n")[0] or t0[:120]).strip()
                df.title_guess = line[:200]
        except Exception:
            pass
    elif ext_l == ".docx":
        try:
            import docx  # type: ignore

            d = docx.Document(path)
            paras = [p.text for p in d.paragraphs if p.text.strip()]
            df.text_char_count = sum(len(x) for x in paras)
            df.page_count = 0
            df.title_guess = (paras[0] if paras else "")[:200]
        except Exception:
            pass
    elif ext_l in (".txt", ".md", ".csv"):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                body = f.read(100_000)
            df.text_char_count = len(body)
            df.title_guess = (body.split("\n")[0] or "")[:200]
        except OSError:
            pass
    low = Path(path).name.lower()
    if re.search(r"发票|收据|合同|简历|作业|课件|报告|幻灯", low):
        df.filename_pattern_note = "文件名含文档类关键词"
    return df


def extract_features(
    scan: ScanRecord,
    *,
    same_folder_filenames: Optional[Sequence[str]] = None,
    peer_mtimes: Optional[Sequence[Tuple[str, float]]] = None,
    run_ocr_for_image: bool = True,
    include_clip_embedding: bool = False,
) -> FeatureBundle:
    """Step 2：在已知 coarse（由扩展名等先验）前提下提取特征；coarse 由 fc 再算一遍以一致。"""
    ff = fc.extract_file_features(scan.path)
    coarse, _ = fc.classify_coarse(ff)
    fn_low = scan.filename.lower()
    stem_low = Path(scan.filename).stem.lower()
    plow = scan.path.lower()
    fk = _match_keyword_labels(_FN_KEYWORD_PATTERNS, fn_low)
    pk = _match_keyword_labels(_PATH_KEYWORD_PATTERNS, plow)
    ns_score, ns_note = _peer_naming_similarity(scan.filename, same_folder_filenames)
    common = CommonFeatures(
        basename=scan.filename,
        filename_lower=fn_low,
        path_lower=plow,
        filename_keywords=fk,
        path_keywords=pk,
        naming_similarity_score=ns_score,
        naming_similarity_note=ns_note,
        stem_lower=stem_low,
    )
    img_f: Optional[ImageFeatures] = None
    vid_f: Optional[VideoFeatures] = None
    doc_f: Optional[DocumentFeatures] = None

    if coarse == "image":
        w, h, ar, exif_t, ph = _image_metrics(scan.path)
        luma, nw, has_alpha = _image_pixel_stats(scan.path)
        ocr_txt = ""
        ocr_n = 0
        if run_ocr_for_image and sem._HAS_PADDLE_OCR:
            ocr_txt, _ = sem.run_paddle_ocr_on_image(scan.path)
            ocr_n = len(ocr_txt)
        burst = _burst_peer_count(scan.filename, scan.modified_time, peer_mtimes)
        fic = _folder_image_peer_count(same_folder_filenames)
        emb_dim = 0
        emb_head: Optional[List[float]] = None
        if include_clip_embedding and sem._HAS_OPEN_CLIP:
            try:
                vec = sem.open_clip_image_embedding_normalized(scan.path)
                emb_dim = int(vec.shape[0])
                emb_head = [float(x) for x in vec[:16].tolist()]
            except Exception:
                pass
        img_f = ImageFeatures(
            file_size_bytes=scan.size,
            width=w,
            height=h,
            aspect_ratio=ar,
            exif_time=exif_t,
            has_exif_datetime=exif_t is not None,
            ocr_char_count=ocr_n,
            ocr_text_sample=ocr_txt[:800],
            perceptual_hash=ph,
            pixel_mean_luma=luma,
            pixel_near_white_ratio=nw,
            has_alpha=has_alpha,
            burst_peer_count=burst,
            folder_image_peer_count=fic,
            clip_embedding_dim=emb_dim,
            clip_embedding_head=emb_head,
        )
    elif coarse == "video":
        dur, nf, fps, vw, vh = _video_metrics(scan.path)
        ep, yr, fansub = _parse_video_filename_meta(scan.filename)
        ar_v = (vw / vh) if vh else 0.0
        fvc = _folder_video_peer_count(same_folder_filenames)
        vid_f = VideoFeatures(
            duration_sec=dur,
            frame_count=nf,
            fps=fps,
            width=vw,
            height=vh,
            aspect_ratio=ar_v,
            filename_season_episode=ep,
            filename_year=yr,
            fansub_markers=fansub,
            folder_video_peer_count=fvc,
        )
    elif coarse == "document":
        doc_f = _document_metrics(scan.path, scan.extension)

    return FeatureBundle(coarse=coarse, common=common, image=img_f, video=vid_f, document=doc_f)


# ---------------------------------------------------------------------------
# Step 3：规则打分
# ---------------------------------------------------------------------------

RuleScoreMap = Dict[str, float]
EvidenceList = List[str]


def _normalize_scores(m: RuleScoreMap) -> RuleScoreMap:
    s = sum(max(0.0, v) for v in m.values())
    if s <= 1e-9:
        return {k: 1.0 / max(1, len(m)) for k in m}
    return {k: max(0.0, v) / s for k, v in m.items()}


def rule_scores_for_image(fb: FeatureBundle) -> Tuple[RuleScoreMap, EvidenceList]:
    """
    图片规则优先：screenshot / camera_photo / scanned_document & note_material /
    meme_sticker / id_receipt 等，与「文件名 + 比例 + OCR + EXIF + 目录上下文」一致。
    """
    assert fb.image is not None
    im = fb.image
    cm = fb.common
    scores: RuleScoreMap = {k: 0.05 for k in sem.IMAGE_SEMANTIC_LABELS}
    ev: EvidenceList = []

    lower_name = cm.filename_lower
    ocr = im.ocr_char_count
    ocr_text = im.ocr_text_sample or ""
    ar = im.aspect_ratio

    # ----- A. screenshot -----
    if "screenshot" in cm.filename_keywords or "screenshot_folder" in cm.path_keywords:
        scores["screenshot"] += 0.7
        ev.append("规则[A]：文件名或路径含 screenshot/截屏")
    if "ppt" in cm.filename_keywords:
        scores["screenshot"] += 0.35
        scores["note_material"] += 0.12
        ev.append("规则[A]：文件名含 PPT/幻灯（多为截屏）")
    if ocr > 50:
        scores["screenshot"] += 0.15
        ev.append(f"规则[A]：OCR 字数>{50}（界面文字多）→截屏+")
    scr_ok, scr_name = _common_screen_aspect_match(ar)
    if scr_ok:
        scores["screenshot"] += 0.1
        ev.append(f"规则[A]：宽高比接近常见屏幕比例({scr_name}, ar={ar:.3f})")
    if not im.has_exif_datetime:
        scores["screenshot"] += 0.08
        ev.append("规则[A]：无 EXIF 拍摄时间→偏截屏/导出")
    if im.burst_peer_count >= 3:
        scores["screenshot"] += 0.12
        ev.append(f"规则[A]：约 {im.burst_peer_count} 张同目录同时段文件→连拍截屏启发")

    # ----- B. camera_photo -----
    if im.has_exif_datetime:
        scores["camera_photo"] += 0.35
        ev.append("规则[B]：存在 EXIF 拍摄时间→相机/手机照片")
    if _CAMERA_STEM_RE.match(cm.stem_lower):
        scores["camera_photo"] += 0.25
        ev.append("规则[B]：文件名符合 IMG_/DSC_/PXL_ 编号模式")
    if ocr < 20:
        scores["camera_photo"] += 0.1
        ev.append("规则[B]：OCR 很少→自然照片倾向")
    if _phone_photo_aspect_match(ar):
        scores["camera_photo"] += 0.12
        ev.append(f"规则[B]：比例接近手机常见 4:3/16:9(ar={ar:.3f})")
    megapixels = (im.width * im.height) / 1e6 if im.width and im.height else 0.0
    if megapixels >= 2.5 and im.has_exif_datetime:
        scores["camera_photo"] += 0.1
        ev.append(f"规则[B]：分辨率较高(~{megapixels:.1f}MP)且有 EXIF")

    # ----- C. scanned_document / note_material -----
    if ocr > 150:
        scores["scanned_document"] += 0.35
        ev.append(f"规则[C]：OCR 很长({ocr})→扫描/文档图")
    if _aspect_close_a4(ar):
        scores["scanned_document"] += 0.2
        ev.append(f"规则[C]：宽高比近 A4(ar={ar:.3f})")
    if "scan" in lower_name or "document" in lower_name:
        scores["scanned_document"] += 0.2
        ev.append("规则[C]：文件名含 scan/document")
    if "note_name" in cm.filename_keywords:
        scores["note_material"] += 0.22
        scores["scanned_document"] += 0.08
        ev.append("规则[C]：文件名含 note/笔记→笔记材料")
    if "homework" in cm.filename_keywords:
        scores["note_material"] += 0.55
        ev.append("规则[C]：文件名含作业/报告")
    nw = im.pixel_near_white_ratio
    lm = im.pixel_mean_luma
    if nw is not None and nw > 0.35 and lm is not None and lm > 200:
        scores["scanned_document"] += 0.15
        ev.append("规则[C]：画面偏亮、近白像素多→纸张/扫描启发")
    if ocr > 400 and _aspect_close_a4(ar):
        scores["scanned_document"] += 0.25
        ev.append("规则[C]：长 OCR + A4 比例→强扫描件")

    # ----- D. meme_sticker -----
    if im.width and im.height and im.width < 800 and im.height < 800:
        scores["meme_sticker"] += 0.2
        ev.append("规则[D]：分辨率小于 800×800→梗图/表情倾向")
    if im.file_size_bytes and im.file_size_bytes < 300 * 1024:
        scores["meme_sticker"] += 0.15
        ev.append("规则[D]：文件小于 300KB→压缩梗图启发")
    if ocr < 40 and ocr > 0:
        scores["meme_sticker"] += 0.1
        ev.append("规则[D]：OCR 仅少量短句→梗图常见")
    if im.has_alpha:
        scores["meme_sticker"] += 0.08
        ev.append("规则[D]：含透明通道→贴纸/PNG 表情可能")
    if im.folder_image_peer_count >= 12 and im.width < 900 and im.height < 900:
        scores["meme_sticker"] += 0.12
        ev.append(f"规则[D]：目录内图片多({im.folder_image_peer_count})且尺寸偏小→表情包批次")

    # ----- E. receipt / ID -----
    rb, rhits = _ocr_receipt_id_signals(ocr_text)
    if rb > 0:
        scores["id_receipt"] += rb
        ev.append(f"规则[E]：OCR 票据/证件信号 +{rb:.2f} ({','.join(rhits)})")
    if _receipt_strip_aspect(ar) and ocr > 30:
        scores["id_receipt"] += 0.15
        ev.append(f"规则[E]：长条比例(ar={ar:.3f})+一定 OCR→小票/单据")
    if "scan" in cm.filename_keywords or "scan" in lower_name:
        scores["id_receipt"] += 0.08

    # ----- 壁纸 / 其它 -----
    if im.width >= 1920 and im.height >= 1080 and ocr < 80:
        scores["wallpaper_artwork"] += 0.22
        ev.append("规则：高分辨率且 OCR 少→壁纸/素材")

    return scores, ev


def rule_scores_for_video(fb: FeatureBundle) -> Tuple[RuleScoreMap, EvidenceList]:
    """
    视频规则 A～F：tv_series / movie / anime / screen_recording /
    short_clip & downloaded_social_video / course_recording（与 CLIP 抽帧互补）。
    """
    assert fb.video is not None
    v = fb.video
    cm = fb.common
    scores: RuleScoreMap = {k: 0.05 for k in sem.VideoSemanticLabel.__args__}  # type: ignore[attr-defined]
    ev: EvidenceList = []

    lower = cm.filename_lower
    d = v.duration_sec
    ar = v.aspect_ratio if v.aspect_ratio > 0 else ((v.width / v.height) if v.height else 0.0)

    has_ep, _ = _video_episode_patterns(lower)
    if v.filename_season_episode:
        has_ep = True

    # ----- A. tv_series -----
    if re.search(r"s\d{1,2}e\d{1,3}", lower):
        scores["tv_series"] += 0.6
        ev.append("规则[A]：文件名 SxxExx→剧集")
    if re.search(r"第\s*\d+\s*集", lower) or re.search(r"\bep\s*\d{1,3}\b", lower):
        scores["tv_series"] += 0.5
        ev.append("规则[A]：第N集 / EP→剧集")
    if re.search(r"season\s*\d+", lower):
        scores["tv_series"] += 0.35
        ev.append("规则[A]：Season N→剧集")
    if 1200 <= d <= 4200:
        scores["tv_series"] += 0.15
        ev.append(f"规则[A]：时长 {d:.0f}s 落在 20–70 分常见单集区间→剧集+")
    if v.folder_video_peer_count >= 4 and cm.naming_similarity_score >= 0.15:
        scores["tv_series"] += 0.12
        ev.append(
            f"规则[A]：同目录视频多({v.folder_video_peer_count})且命名相似→批量剧集启发"
        )

    # ----- B. movie -----
    if not has_ep:
        if re.search(r"\b(19|20)\d{2}\b", lower):
            scores["movie"] += 0.2
            ev.append("规则[B]：文件名含年份且无强剧集标→电影+")
        if _RE_MOVIE_RELEASE_TAG.search(lower):
            scores["movie"] += 0.25
            ev.append("规则[B]：BluRay/WEB-DL/x264/1080p 等压制标签→电影/片源")
        if 4200 <= d <= 12000:
            scores["movie"] += 0.25
            ev.append(f"规则[B]：时长 {d:.0f}s 约 70–200 分→院线/长片启发")
    else:
        if re.search(r"\b(19|20)\d{2}\b", lower):
            scores["movie"] += 0.06
            ev.append("规则[B]：含年份但已有剧集模式→电影分弱加成")

    # ----- C. anime -----
    if re.search(r"\[[^\]]{1,24}\]", cm.basename):
        scores["anime"] += 0.15
        ev.append("规则[C]：文件名方括号组标→动漫/字幕资源")
    if _video_anime_episode_hint(lower):
        scores["anime"] += 0.2
        ev.append("规则[C]：第N话→动漫单话常见")
    if re.search(r"第\s*\d+\s*集", lower) and (
        v.fansub_markers or "subtitle_group" in cm.filename_keywords
    ):
        scores["anime"] += 0.12
        ev.append("规则[C]：第N集 + 字幕组标记→偏动漫番剧")
    if 1200 <= d <= 2100:
        scores["anime"] += 0.1
        ev.append("规则[C]：时长约 20–35 分→番剧单话常见长度")
    if "subtitle_group" in cm.filename_keywords or v.fansub_markers:
        scores["anime"] += 0.12
        scores["tv_series"] += 0.08
        ev.append("规则[C]：字幕组/压制标→动漫或剧集（CLIP 补画风）")

    # ----- D. screen_recording -----
    _rec_kw = (
        "screen",
        "record",
        "录屏",
        "obs",
        "capture",
        "screencast",
        "bandicam",
        "fraps",
    )
    if any(k in lower for k in _rec_kw):
        scores["screen_recording"] += 0.5
        ev.append("规则[D]：文件名含 screen/record/录屏/obs/capture→录屏")
    scr_like, scr_lbl = _common_screen_aspect_match(ar)
    if scr_like and v.width >= 1280:
        scores["screen_recording"] += 0.12
        ev.append(f"规则[D]：分辨率近显示器比例({scr_lbl})→桌面录屏启发")
    ev.append("规则[D]：窗口/IDE/浏览器等由抽帧+CLIP 在模型步补充")

    # ----- E. short_clip / social -----
    if d > 0 and d < 180:
        scores["short_clip"] += 0.25
        ev.append("规则[E]：时长 <3 分钟→短视频")
    if v.height > v.width and v.height > 0:
        scores["short_clip"] += 0.2
        scores["downloaded_social_video"] += 0.15
        ev.append("规则[E]：竖屏 (h>w)→社交平台导出启发")
    if "download" in cm.path_keywords or re.search(
        r"tiktok|douyin|抖音|bilibili|shorts|reels|快手", lower
    ):
        scores["downloaded_social_video"] += 0.2
        ev.append("规则[E]：路径下载目录或平台风格文件名→社交视频")

    # ----- F. course_recording -----
    _course_kw = ("lecture", "tutorial", "week", "zoom", "teams", "会议", "网课", "课件")
    if any(k in lower for k in _course_kw):
        scores["course_recording"] += 0.45
        ev.append("规则[F]：lecture/tutorial/week/zoom/网课→课程录屏")
    if d >= 1800 and re.search(r"课程|course|lecture|教程|tutorial|ppt|幻灯", lower):
        scores["course_recording"] += 0.2
        ev.append("规则[F]：长视频 + 课程/PPT 关键词→课程录制")
    if d >= 2400 and scr_like:
        scores["course_recording"] += 0.08
        ev.append("规则[F]：长时 + 屏幕比例→可能是课程/演示录屏")

    # ----- gameplay：文件名弱提示 -----
    if re.search(r"gameplay|游戏实况|游戏录像|\bgame\s*cap", lower):
        scores["gameplay"] += 0.35
        ev.append("规则：文件名含 gameplay/游戏→实况（CLIP 补游戏画面）")

    return scores, ev


def rule_scores_for_document(fb: FeatureBundle) -> Tuple[RuleScoreMap, EvidenceList]:
    assert fb.document is not None
    d = fb.document
    cm = fb.common
    scores: RuleScoreMap = {k: 0.05 for k in sem.DocumentSemanticLabel.__args__}  # type: ignore[attr-defined]
    ev: EvidenceList = []

    blob = (d.title_guess + " " + cm.filename_lower)[:4000]
    rules = [
        ("invoice_receipt", ["发票", "收据", "invoice", "receipt", "税号"]),
        ("resume", ["简历", "resume", "cv", "求职"]),
        ("assignment", ["作业", "assignment", "实验", "习题"]),
        ("lecture_notes", ["课件", "讲义", "lecture", "chapter", "第", "章"]),
        ("report", ["报告", "report", "论文", "摘要"]),
        ("slide", ["幻灯", "slide", "ppt"]),
        ("form", ["申请表", "登记表", "form"]),
    ]
    for label, kws in rules:
        hit = [k for k in kws if k.lower() in blob.lower()]
        if hit:
            scores[label] += 0.35 + 0.05 * len(hit)
            ev.append(f"规则：正文/文件名关键词 {label} ← {hit[:5]}")
    if scan_ext := Path(cm.filename_lower).suffix:
        if scan_ext in (".ppt", ".pptx"):
            scores["slide"] += 0.55
            ev.append("规则：扩展名为演示文稿")

    return scores, ev


def rule_coarse_prior(scan: ScanRecord, ff: fc.FileFeatures) -> Tuple[fc.CoarseLabel, EvidenceList]:
    """扩展名与特殊文件名决定大类（与 fc 一致）。"""
    coarse, reason = fc.classify_coarse(ff)
    return coarse, [f"大类规则：{reason}"]


# ---------------------------------------------------------------------------
# Step 4～5：模型辅助与最终输出
# ---------------------------------------------------------------------------

# 输出哲学：非绝对判决、可解释、可撤销（只建议，不自动删移）
DECISION_POLICY_SUGGEST_ONLY = (
    "本结果为「建议分类」，不作事实或法律意义上的最终认定。"
    "工具不会自动移动、重命名或删除任何文件；所有操作须由您在本地确认后再执行。"
)

CONFIDENCE_NOTE_RELATIVE_SCORE = (
    "「置信度」为规则与模型融合、归一化后的相对得分，不是严格统计概率。"
    "主标签与备选得分接近时，请以下方证据与人工预览为准，勿单独依赖数值。"
)


def _wrap_action_suggest_only(base_action: str) -> str:
    return (
        f"{base_action.strip()} "
        f"【请勿自动执行】请先查看「证据」与预览文件，确认无误后再手动整理；"
        f"可随时忽略本建议或改选备选标签。"
    )


def _build_explainability_summary(
    primary_label: str,
    confidence: float,
    evidence: Sequence[str],
    sorted_cand: List[Tuple[str, float]],
) -> Tuple[str, Optional[float]]:
    """一两句话说明为何是主标签、与备选差距。"""
    margin: Optional[float] = None
    if len(sorted_cand) >= 2:
        margin = float(sorted_cand[0][1] - sorted_cand[1][1])
    parts: List[str] = [
        f"主标签「{primary_label}」在 {len(sorted_cand)} 个候选中得分最高，"
        f"当前融合相对得分（置信度）为 {confidence:.2%}。"
    ]
    if margin is not None:
        if margin < 0.05:
            parts.append(
                f"与第二名分差仅约 {margin:.4f}，结论不稳定，请结合证据人工复核。"
            )
        else:
            parts.append(f"与第二名分差约 {margin:.4f}。")
    if evidence:
        head = evidence[0].strip()
        if len(head) > 180:
            head = head[:180] + "…"
        parts.append(f"代表性依据：{head}")
    return (" ".join(parts), margin)


@dataclass
class PipelineOutput:
    scan: ScanRecord
    features: FeatureBundle
    primary_label: str
    coarse: str
    semantic: Optional[str]
    candidate_labels: List[Tuple[str, float]]
    confidence: float
    evidence: List[str]
    suggested_action: str
    rule_weight_used: float
    model_weight_used: float
    explainability_summary: str = ""
    confidence_note: str = CONFIDENCE_NOTE_RELATIVE_SCORE
    decision_policy: str = DECISION_POLICY_SUGGEST_ONLY
    score_margin_to_next: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        alts = [
            {"标签": a, "得分": round(b, 4), "排序": i + 1}
            for i, (a, b) in enumerate(self.candidate_labels)
        ]
        core = {
            "primary_label": self.primary_label,
            "coarse": self.coarse,
            "semantic": self.semantic,
            "candidate_labels": [{"label": a, "score": round(b, 4)} for a, b in self.candidate_labels],
            "confidence": round(self.confidence, 4),
            "evidence": list(self.evidence),
            "suggested_action": self.suggested_action,
            "explainability_summary": self.explainability_summary,
            "confidence_note": self.confidence_note,
            "decision_policy": self.decision_policy,
            "score_margin_to_next": self.score_margin_to_next,
            "rule_weight_used": self.rule_weight_used,
            "model_weight_used": self.model_weight_used,
            "scan": self.scan.to_dict(),
            "features": self.features.to_dict(),
            # 面向用户展示：主标签 / 备选 / 证据 / 置信度 / 建议（非绝对判断）
            "主标签": self.primary_label,
            "备选标签": alts,
            "证据": list(self.evidence),
            "置信度": round(self.confidence, 4),
            "置信度说明": self.confidence_note,
            "建议动作": self.suggested_action,
            "可解释摘要": self.explainability_summary,
            "决策策略": self.decision_policy,
            "与下一候选分差": self.score_margin_to_next,
        }
        return core


def _expand_pipeline_clip_five_to_full_image(five: Dict[str, float]) -> RuleScoreMap:
    """流水线 5 类 CLIP → 8 类业务标签（未出现的类保留小先验）。"""
    full: RuleScoreMap = {k: 0.04 for k in sem.IMAGE_SEMANTIC_LABELS}
    for k in sem.PIPELINE_IMAGE_CLIP_KEYS:
        if k in full:
            full[k] += five.get(k, 0.0)
    full["note_material"] += 0.2 * five.get("scanned_document", 0)
    full["wallpaper_artwork"] += 0.1 * five.get("camera_photo", 0)
    full["other_image"] += 0.06
    return full


def _merge_scores(
    rule: RuleScoreMap,
    model: Optional[RuleScoreMap],
    rule_weight: float,
) -> RuleScoreMap:
    rw = max(0.0, min(1.0, rule_weight))
    mw = 1.0 - rw
    rule_n = _normalize_scores(rule)
    model_n = _normalize_scores(model) if model else None
    keys = set(rule_n.keys())
    if model_n:
        keys |= set(model_n.keys())
    out: RuleScoreMap = {}
    for k in keys:
        rv = rule_n.get(k, 0.0)
        mv = model_n.get(k, 0.0) if model_n else 0.0
        out[k] = rw * rv + mw * mv
    return _normalize_scores(out)


def _model_scores_image(path: str) -> Tuple[Optional[RuleScoreMap], EvidenceList]:
    """CLIP 五提示：screenshot / scanned_document / camera_photo / meme / receipt，再展开到全标签。"""
    ev: EvidenceList = []
    try:
        five = sem.clip_image_probs_pipeline(path, prefer_open_clip=True)
        for k, p in five.items():
            ev.append(f"模型：CLIP[{k}]≈{p:.3f}")
        m = _expand_pipeline_clip_five_to_full_image(five)
        top = max(m, key=lambda x: m[x])
        ev.append(
            "模型：融合权重建议 0.65×规则+0.35×CLIP（图片默认 image_rule_weight=0.65）"
        )
        ev.append(f"模型：展开后 CLIP 主导项≈{top} (raw+先验合 {m[top]:.3f})")
        return m, ev
    except Exception as e:
        ev.append(f"模型：图像辅助失败 {type(e).__name__}: {e}")
        return None, ev


def _model_scores_video(path: str) -> Tuple[Optional[RuleScoreMap], EvidenceList]:
    ev: EvidenceList = []
    try:
        r = sem.classify_video_semantic(path, num_frames=3)
        m = {lbl: 0.02 for lbl in sem.VideoSemanticLabel.__args__}  # type: ignore[attr-defined]
        m[r.label] = r.confidence
        ev.append(f"模型：视频语义={r.label} conf={r.confidence:.2f} ({r.rationale})")
        for k, p in r.frame_probs.items():
            ev.append(f"模型：帧CLIP[{k}]≈{p:.2f}")
        return m, ev
    except Exception as e:
        ev.append(f"模型：视频辅助失败 {type(e).__name__}")
        return None, ev


def _model_scores_document(path: str) -> Tuple[Optional[RuleScoreMap], EvidenceList]:
    ev: EvidenceList = []
    try:
        r = sem.classify_document_semantic_full(path)
        m = {lbl: 0.02 for lbl in sem.DocumentSemanticLabel.__args__}  # type: ignore[attr-defined]
        m[r.label] = r.confidence
        ev.append(f"模型：文档语义={r.label} conf={r.confidence:.2f}")
        return m, ev
    except Exception as e:
        ev.append(f"模型：文档辅助失败 {type(e).__name__}")
        return None, ev


def _suggested_action_for(coarse: str, semantic: Optional[str]) -> str:
    if semantic:
        base = fc._suggested_action(coarse, semantic)  # type: ignore[arg-type]
    else:
        base = fc._suggested_action(coarse, "")  # type: ignore[arg-type]
    return _wrap_action_suggest_only(base)


def classify_file_full_pipeline(
    path: str,
    *,
    same_folder_filenames: Optional[Sequence[str]] = None,
    peer_mtimes: Optional[Sequence[Tuple[str, float]]] = None,
    compute_hash: bool = False,
    hash_max_bytes: int = 0,
    run_ocr_for_image: bool = True,
    include_clip_embedding: bool = False,
    rule_weight: float = 0.55,
    image_rule_weight: float = 0.65,
    top_k_candidates: int = 5,
) -> PipelineOutput:
    """
    完整 Step 1～5。
    - 图片：`image_rule_weight` 默认 0.65（0.65×规则 + 0.35×CLIP）；其它大类用 `rule_weight`。
    - `peer_mtimes`：同目录其它文件 (文件名, mtime) 用于「同时段多图→截屏」启发。
    """
    scan = scan_file(path, compute_hash=compute_hash, hash_max_bytes=hash_max_bytes)
    ff = fc.extract_file_features(scan.path)
    coarse, coarse_ev = rule_coarse_prior(scan, ff)
    fb = extract_features(
        scan,
        same_folder_filenames=same_folder_filenames,
        peer_mtimes=peer_mtimes,
        run_ocr_for_image=run_ocr_for_image,
        include_clip_embedding=include_clip_embedding,
    )
    fb = FeatureBundle(coarse=coarse, common=fb.common, image=fb.image, video=fb.video, document=fb.document)

    evidence: List[str] = list(coarse_ev)
    rule_map: RuleScoreMap = {}
    model_map: Optional[RuleScoreMap] = None
    semantic_key: Optional[str] = None

    if coarse == "image" and fb.image:
        rule_map, ev_r = rule_scores_for_image(fb)
        evidence.extend(ev_r)
        model_map, ev_m = _model_scores_image(scan.path)
        evidence.extend(ev_m)
        rw = max(0.0, min(1.0, image_rule_weight))
        merged = _merge_scores(rule_map, model_map, rw)
        semantic_key = max(merged, key=lambda k: merged[k])
        primary_sem = semantic_key
    elif coarse == "video" and fb.video:
        rule_map, ev_r = rule_scores_for_video(fb)
        evidence.extend(ev_r)
        model_map, ev_m = _model_scores_video(scan.path)
        evidence.extend(ev_m)
        rw = max(0.0, min(1.0, rule_weight))
        merged = _merge_scores(rule_map, model_map, rw)
        semantic_key = max(merged, key=lambda k: merged[k])
        primary_sem = semantic_key
    elif coarse == "document" and fb.document:
        rule_map, ev_r = rule_scores_for_document(fb)
        evidence.extend(ev_r)
        model_map, ev_m = _model_scores_document(scan.path)
        evidence.extend(ev_m)
        rw = max(0.0, min(1.0, rule_weight))
        merged = _merge_scores(rule_map, model_map, rw)
        semantic_key = max(merged, key=lambda k: merged[k])
        primary_sem = semantic_key
    else:
        merged = {coarse: 1.0}
        primary_sem = None
        semantic_key = None
        evidence.append(f"未做细语义：大类={coarse}（archive/audio/code/other 等）")

    sorted_cand = sorted(merged.items(), key=lambda x: -x[1])[: max(1, top_k_candidates)]
    primary_label = f"{coarse}/{primary_sem}" if primary_sem else coarse
    conf = sorted_cand[0][1] if sorted_cand else 0.5

    expl, margin = _build_explainability_summary(
        primary_label,
        float(min(1.0, max(0.0, conf))),
        evidence,
        sorted_cand,
    )
    action = _suggested_action_for(coarse, primary_sem)

    used_rw = (
        max(0.0, min(1.0, image_rule_weight))
        if coarse == "image"
        else max(0.0, min(1.0, rule_weight))
    )
    return PipelineOutput(
        scan=scan,
        features=fb,
        primary_label=primary_label,
        coarse=coarse,
        semantic=primary_sem,
        candidate_labels=sorted_cand,
        confidence=float(min(1.0, max(0.0, conf))),
        evidence=evidence,
        suggested_action=action,
        rule_weight_used=used_rw,
        model_weight_used=1.0 - used_rw,
        explainability_summary=expl,
        confidence_note=CONFIDENCE_NOTE_RELATIVE_SCORE,
        decision_policy=DECISION_POLICY_SUGGEST_ONLY,
        score_margin_to_next=margin,
    )


def cluster_images_by_clip_cosine(
    paths: List[str],
    *,
    min_similarity: float = 0.88,
) -> List[List[str]]:
    """
    用 OpenCLIP 图像向量余弦相似度做简单聚类（>= min_similarity 的传递闭包）。
    适合：连拍、同批截图、相似表情包、多页扫描预览等后续整理（需安装 open_clip）。
    """
    paths = [os.path.abspath(p) for p in paths if p]
    if len(paths) <= 1:
        return [paths] if paths else []
    if not sem._HAS_OPEN_CLIP:
        return [[p] for p in paths]

    try:
        import numpy as np
    except ImportError:
        return [[p] for p in paths]

    vecs: List[Any] = []
    for p in paths:
        try:
            v = np.asarray(sem.open_clip_image_embedding_normalized(p), dtype=np.float64)
            vecs.append(v)
        except Exception:
            vecs.append(None)

    n = len(paths)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(a: int, b: int) -> None:
        pa, pb = find(a), find(b)
        if pa != pb:
            parent[pb] = pa

    for i in range(n):
        if vecs[i] is None:
            continue
        for j in range(i + 1, n):
            if vecs[j] is None:
                continue
            sim = float(np.dot(vecs[i], vecs[j]))
            if sim >= min_similarity:
                union(i, j)

    buckets: Dict[int, List[str]] = {}
    for i in range(n):
        r = find(i)
        buckets.setdefault(r, []).append(paths[i])
    return [sorted(g) for g in buckets.values() if g]


def scan_directory_files(
    root: str,
    *,
    compute_hash: bool = False,
    hash_max_bytes: int = 0,
) -> List[ScanRecord]:
    """仅 Step 1：递归扫描目录下所有常规文件。"""
    root = os.path.abspath(root)
    out: List[ScanRecord] = []
    for dirpath, _dirs, files in os.walk(root, followlinks=False):
        for name in files:
            p = os.path.join(dirpath, name)
            if not os.path.isfile(p):
                continue
            out.append(
                scan_file(p, compute_hash=compute_hash, hash_max_bytes=hash_max_bytes)
            )
    return out
