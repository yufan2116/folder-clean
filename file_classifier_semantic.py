#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二层：语义子类（图片 / 视频 / 文档）。

- 图片：可选 PaddleOCR（关键词：PPT 截图、作业、扫描件等）+ 可选 OpenCLIP 零样本
  （screenshot / document / selfie / meme / landscape）→ 统一映射到业务子类。
- 视频：抽 1–3 帧 + CLIP（OpenCLIP 优先，否则 transformers CLIP）判断动漫 / 真人 / 游戏画面 (gameplay) / 录屏等；`gameplay` 为独立语义标签。
- 文档：从文本内容（或文件名回退）提取关键词 → 发票、简历、作业、课件等。

依赖（按需安装）：
  pip install paddleocr paddlepaddle  # 图片 OCR
  pip install open-clip-torch torch   # 图片 OpenCLIP + 可与视频共用
  pip install transformers torch pillow  # 无 open_clip 时回退
  pip install opencv-python-headless   # 视频抽帧
  pip install pypdf python-docx       # PDF/DOCX 文本（文档子类）
"""

from __future__ import annotations

import os
import re
import threading
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import file_classifier as fc

# ---------------------------------------------------------------------------
# 标签类型
# ---------------------------------------------------------------------------

ImageSemanticLabel = Literal[
    "screenshot",
    "camera_photo",
    "scanned_document",
    "meme_sticker",
    "note_material",
    "id_receipt",
    "wallpaper_artwork",
    "other_image",
]

IMAGE_SEMANTIC_LABELS: Tuple[ImageSemanticLabel, ...] = (
    "screenshot",
    "camera_photo",
    "scanned_document",
    "meme_sticker",
    "note_material",
    "id_receipt",
    "wallpaper_artwork",
    "other_image",
)

VideoSemanticLabel = Literal[
    "movie",
    "tv_series",
    "anime",
    "short_clip",
    "screen_recording",
    "course_recording",
    "downloaded_social_video",
    "gameplay",  # 游戏画面（CLIP「游戏实况/画面」）
    "other_video",
]

DocumentSemanticLabel = Literal[
    "invoice_receipt",
    "resume",
    "assignment",
    "lecture_notes",
    "report",
    "slide",
    "form",
    "other_document",
]

# ---------------------------------------------------------------------------
# 可选依赖探测
# ---------------------------------------------------------------------------

try:
    import numpy as np

    _HAS_NP = True
except ImportError:
    np = None  # type: ignore[assignment,misc]
    _HAS_NP = False

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment,misc]
    _HAS_TORCH = False

try:
    import open_clip

    _HAS_OPEN_CLIP = True
except ImportError:
    open_clip = None  # type: ignore[assignment,misc]
    _HAS_OPEN_CLIP = False

try:
    from PIL import Image

    _HAS_PIL = True
except ImportError:
    Image = None  # type: ignore[assignment,misc]
    _HAS_PIL = False

try:
    import cv2

    _HAS_CV2 = True
except ImportError:
    cv2 = None  # type: ignore[assignment,misc]
    _HAS_CV2 = False

try:
    from paddleocr import PaddleOCR

    _HAS_PADDLE_OCR = True
except ImportError:
    PaddleOCR = None  # type: ignore[assignment,misc]
    _HAS_PADDLE_OCR = False

try:
    from transformers import CLIPModel, CLIPProcessor

    _HAS_TF_CLIP = True
except ImportError:
    CLIPModel = None  # type: ignore[assignment,misc]
    CLIPProcessor = None  # type: ignore[assignment,misc]
    _HAS_TF_CLIP = False

_OPEN_CLIP_MODEL = "ViT-B-32"
_OPEN_CLIP_PRETRAINED = "laion2b_s34b_b79k"
_TF_CLIP_MODEL_ID = "openai/clip-vit-base-patch32"

_OPEN_CLIP_LOCK = threading.Lock()
_OPEN_CLIP_CACHE: List[Any] = [None, None, None, None]  # model, preprocess, tokenizer, device

_TF_CLIP_LOCK = threading.Lock()
_TF_CLIP_CACHE: List[Any] = [None, None, None]  # model, processor, device

_PADDLE_OCR_LOCK = threading.Lock()
_PADDLE_OCR_INSTANCE: List[Any] = [None]


def optional_deps_report() -> Dict[str, bool]:
    return {
        "numpy": _HAS_NP,
        "torch": _HAS_TORCH,
        "open_clip": _HAS_OPEN_CLIP,
        "pil": _HAS_PIL,
        "cv2": _HAS_CV2,
        "paddleocr": _HAS_PADDLE_OCR,
        "transformers_clip": _HAS_TF_CLIP,
    }


# ---------------------------------------------------------------------------
# OpenCLIP 与 Transformers CLIP 懒加载
# ---------------------------------------------------------------------------


def _get_open_clip_stack():
    if not (_HAS_OPEN_CLIP and _HAS_TORCH and _HAS_PIL):
        raise RuntimeError(
            "需要 open_clip + torch + pillow。安装：pip install open-clip-torch torch pillow"
        )
    with _OPEN_CLIP_LOCK:
        if _OPEN_CLIP_CACHE[0] is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            model, _, preprocess = open_clip.create_model_and_transforms(
                _OPEN_CLIP_MODEL,
                pretrained=_OPEN_CLIP_PRETRAINED,
                device=device,
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(_OPEN_CLIP_MODEL)
            _OPEN_CLIP_CACHE[0] = model
            _OPEN_CLIP_CACHE[1] = preprocess
            _OPEN_CLIP_CACHE[2] = tokenizer
            _OPEN_CLIP_CACHE[3] = device
        return _OPEN_CLIP_CACHE[0], _OPEN_CLIP_CACHE[1], _OPEN_CLIP_CACHE[2], _OPEN_CLIP_CACHE[3]


def _get_tf_clip_stack():
    if not (_HAS_TF_CLIP and _HAS_TORCH and _HAS_PIL):
        raise RuntimeError(
            "需要 transformers CLIP。安装：pip install transformers torch pillow"
        )
    with _TF_CLIP_LOCK:
        if _TF_CLIP_CACHE[0] is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            proc = CLIPProcessor.from_pretrained(_TF_CLIP_MODEL_ID)
            model = CLIPModel.from_pretrained(_TF_CLIP_MODEL_ID).to(device)
            model.eval()
            _TF_CLIP_CACHE[0] = model
            _TF_CLIP_CACHE[1] = proc
            _TF_CLIP_CACHE[2] = device
        return _TF_CLIP_CACHE[0], _TF_CLIP_CACHE[1], _TF_CLIP_CACHE[2]


def _softmax_np(x: Any) -> Any:
    assert np is not None
    x = np.asarray(x, dtype=np.float64)
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-12)


# ---------------------------------------------------------------------------
# PaddleOCR：文本 + 规则分 PPT 截图 / 作业 / 扫描件
# ---------------------------------------------------------------------------


def _get_paddle_ocr():
    if not _HAS_PADDLE_OCR:
        raise RuntimeError("需要 PaddleOCR。安装：pip install paddleocr paddlepaddle")
    with _PADDLE_OCR_LOCK:
        if _PADDLE_OCR_INSTANCE[0] is None:
            # PaddleOCR 3.x 仅保留 lang 等；2.x 的 use_angle_cls 会映射到内部参数
            try:
                _PADDLE_OCR_INSTANCE[0] = PaddleOCR(lang="ch")
            except TypeError:
                _PADDLE_OCR_INSTANCE[0] = PaddleOCR(
                    use_angle_cls=True,
                    lang="ch",
                    show_log=False,
                )
        return _PADDLE_OCR_INSTANCE[0]


def _ocr_flat_text(ocr_result: Any) -> str:
    """将 PaddleOCR 结果拼成单段文本（兼容 3.x predict 与 2.x ocr 嵌套结构）。"""
    if not ocr_result:
        return ""
    lines: List[str] = []

    def _append_rec_texts(txts: Any) -> None:
        if not txts:
            return
        for t in txts:
            if isinstance(t, (list, tuple)) and len(t) >= 1:
                lines.append(str(t[0]))
            else:
                lines.append(str(t))

    if not isinstance(ocr_result, list):
        return ""

    for page in ocr_result:
        if page is None:
            continue
        rec: Any = None
        if isinstance(page, dict):
            rec = page.get("rec_texts")
        else:
            try:
                rec = page["rec_texts"]  # type: ignore[index]
            except (TypeError, KeyError):
                rec = None
        if rec is not None:
            _append_rec_texts(rec)
            continue
        # 2.x：[[box, (text, score)], ...]
        if isinstance(page, (list, tuple)):
            for item in page:
                if item and len(item) >= 2 and item[1]:
                    inner = item[1]
                    lines.append(str(inner[0] if isinstance(inner, (list, tuple)) else inner))

    return "\n".join(lines)


def run_paddle_ocr_on_image(path: str) -> Tuple[str, List[str]]:
    """
    返回 (全文, 命中关键词列表)。
    失败时返回 ("", [])。
    """
    if not _HAS_PADDLE_OCR:
        return "", []
    try:
        ocr = _get_paddle_ocr()
        if hasattr(ocr, "predict"):
            res = ocr.predict(path)
        else:
            res = ocr.ocr(path, cls=True)
        text = _ocr_flat_text(res)
    except Exception:
        return "", []
    hits = ocr_keyword_hits(text)
    return text, hits


# 关键词规则：PPT 截图、作业、扫描/PDF 感、票据证件
_OCR_RULES: Tuple[Tuple[str, List[str]], ...] = (
    (
        "ppt_screenshot",
        [
            "幻灯片",
            "powerpoint",
            "单击此处",
            "单击添加",
            "演示文稿",
            "ppt",
            "第",
            "页",
            "播放",
            "slide",
            "microsoft powerpoint",
        ],
    ),
    (
        "homework",
        [
            "作业",
            "习题",
            "课后",
            "homework",
            "assignment",
            "练习册",
            "提交",
            "学号",
            "班级",
            "姓名",
            "实验报告",
            "答题",
            "problem",
        ],
    ),
    (
        "scan_like",
        [
            "扫描",
            "复印件",
            "合同编号",
            "甲方",
            "乙方",
            "盖章",
            "pdf",
            "共",
            "页",
        ],
    ),
    (
        "receipt_id",
        [
            "发票",
            "收据",
            "税号",
            "纳税人",
            "订单号",
            "身份证",
            "公民身份",
            "银行卡",
            "￥",
            "¥",
            "invoice",
            "receipt",
        ],
    ),
)


def ocr_keyword_hits(text: str) -> List[str]:
    t = (text or "").lower()
    hits: List[str] = []
    for tag, kws in _OCR_RULES:
        for kw in kws:
            if kw.lower() in t:
                hits.append(tag)
                break
    return hits


def _ocr_scores_for_image(text: str, hits: Sequence[str]) -> Dict[str, float]:
    """将 OCR 结果转为与图片子类相关的粗分数字典。"""
    s = {
        "ppt_screenshot": 0.0,
        "homework": 0.0,
        "scan": 0.0,
        "receipt": 0.0,
    }
    if "ppt_screenshot" in hits:
        s["ppt_screenshot"] += 0.85
    if "homework" in hits:
        s["homework"] += 0.8
    if "scan_like" in hits:
        s["scan"] += 0.55
        if len(text) > 120:
            s["scan"] += 0.15
    if "receipt_id" in hits:
        s["receipt"] += 0.9
    if len(text) > 400 and s["ppt_screenshot"] < 0.3:
        s["scan"] += 0.2
    return s


# ---------------------------------------------------------------------------
# OpenCLIP：screenshot / document / selfie / meme / landscape
# ---------------------------------------------------------------------------

_OPEN_CLIP_PROMPTS_EN = [
    "a screenshot of a computer or mobile phone user interface",
    "a photograph of a paper document or book page or scanned text",
    "a selfie or portrait photo of a person's face close up",
    "a funny internet meme image or sticker or emoji picture",
    "a landscape nature photo or city skyline wallpaper",
]

_CLIP_LABEL_KEYS = ("screenshot", "document", "selfie", "meme", "landscape")


def open_clip_image_probs(path: str) -> Dict[str, float]:
    """对单张图返回 5 类近似概率（OpenCLIP）。"""
    return open_clip_image_probs_custom(path, _OPEN_CLIP_PROMPTS_EN, _CLIP_LABEL_KEYS)


def open_clip_image_probs_custom(
    path: str,
    prompts: Sequence[str],
    label_keys: Sequence[str],
) -> Dict[str, float]:
    """OpenCLIP：自定义英文提示与标签键，返回 softmax 概率。"""
    model, preprocess, tokenizer, device = _get_open_clip_stack()
    assert Image is not None and torch is not None and np is not None
    im = Image.open(path).convert("RGB")
    image_input = preprocess(im).unsqueeze(0).to(device)
    text_tokens = tokenizer(list(prompts)).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_tokens)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = (100.0 * image_features @ text_features.T).squeeze(0).float().cpu().numpy()
    probs = _softmax_np(logits)
    return {label_keys[i]: float(probs[i]) for i in range(len(label_keys))}


# 流水线：规则 + 模型融合用（与「截图 / 扫描件 / 手机照 / 梗图 / 小票」对齐）
PIPELINE_IMAGE_CLIP_PROMPTS_EN: Tuple[str, ...] = (
    "a screenshot of a computer or phone display",
    "a scanned paper document or book page",
    "a casual photo taken with a smartphone camera",
    "an internet meme or funny social media image",
    "a receipt or invoice with text and numbers",
)
PIPELINE_IMAGE_CLIP_KEYS: Tuple[str, ...] = (
    "screenshot",
    "scanned_document",
    "camera_photo",
    "meme_sticker",
    "id_receipt",
)


def clip_image_probs_pipeline(path: str, prefer_open_clip: bool = True) -> Dict[str, float]:
    """CLIP 五类语义：screenshot / scanned_document / camera_photo / meme_sticker / id_receipt。"""
    if prefer_open_clip and _HAS_OPEN_CLIP:
        return open_clip_image_probs_custom(
            path, PIPELINE_IMAGE_CLIP_PROMPTS_EN, PIPELINE_IMAGE_CLIP_KEYS
        )
    probs = tf_clip_image_probs(path, list(PIPELINE_IMAGE_CLIP_PROMPTS_EN))
    return {
        PIPELINE_IMAGE_CLIP_KEYS[i]: float(probs[i])
        for i in range(len(PIPELINE_IMAGE_CLIP_KEYS))
    }


def open_clip_image_embedding_normalized(path: str) -> Any:
    """
    OpenCLIP 图像向量（L2 归一化），形状 (dim,)，numpy float32。
    用于相似聚类；未安装 open_clip 时抛错。
    """
    model, preprocess, _, device = _get_open_clip_stack()
    assert Image is not None and torch is not None and np is not None
    im = Image.open(path).convert("RGB")
    image_input = preprocess(im).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = model.encode_image(image_input)
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats.squeeze(0).float().cpu().numpy()


def tf_clip_image_probs(path: str, prompts: Sequence[str]) -> Any:
    """transformers CLIP：对 prompts 返回 softmax 概率向量 (np)。"""
    model, processor, device = _get_tf_clip_stack()
    assert Image is not None and torch is not None and np is not None
    im = Image.open(path).convert("RGB")
    inputs = processor(text=list(prompts), images=im, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits_per_image.squeeze(0).float().cpu().numpy()
    return _softmax_np(logits)


def clip_image_probs(path: str, prefer_open_clip: bool = True) -> Dict[str, float]:
    if prefer_open_clip and _HAS_OPEN_CLIP:
        return open_clip_image_probs(path)
    probs = tf_clip_image_probs(path, _OPEN_CLIP_PROMPTS_EN)
    return {k: float(probs[i]) for i, k in enumerate(_CLIP_LABEL_KEYS)}


def _map_clip_to_image_semantic(p: Dict[str, float]) -> Dict[ImageSemanticLabel, float]:
    """将 5 类 CLIP 概率展开到 8 类业务标签。"""
    out: Dict[ImageSemanticLabel, float] = {k: 0.0 for k in IMAGE_SEMANTIC_LABELS}
    out["screenshot"] += p["screenshot"] * 0.95
    out["scanned_document"] += p["document"] * 0.7
    out["note_material"] += p["document"] * 0.25
    out["camera_photo"] += p["selfie"] * 0.85
    out["wallpaper_artwork"] += p["landscape"] * 0.75
    out["camera_photo"] += p["landscape"] * 0.2
    out["meme_sticker"] += p["meme"] * 0.95
    out["other_image"] += 0.02
    return out


def _fuse_image_semantic(
    clip_vec: Dict[ImageSemanticLabel, float],
    ocr_s: Dict[str, float],
    ocr_text_len: int,
) -> Tuple[ImageSemanticLabel, float, str]:
    """融合 OCR 与 CLIP，返回 (标签, 置信度, 依据摘要)。"""
    scores: Dict[str, float] = {k: float(v) for k, v in clip_vec.items()}
    if ocr_s["ppt_screenshot"] >= 0.7:
        scores["screenshot"] = scores.get("screenshot", 0) + ocr_s["ppt_screenshot"]
    if ocr_s["homework"] >= 0.6:
        scores["note_material"] = scores.get("note_material", 0) + ocr_s["homework"]
    if ocr_s["receipt"] >= 0.65:
        scores["id_receipt"] = scores.get("id_receipt", 0) + ocr_s["receipt"]
    if ocr_s["scan"] >= 0.5:
        scores["scanned_document"] = scores.get("scanned_document", 0) + ocr_s["scan"] * 0.9

    best = max(scores, key=lambda k: scores[k])
    total = sum(scores.values()) or 1.0
    conf = scores[best] / total
    parts = [f"top={best}:{scores[best]:.2f}"]
    if ocr_text_len:
        parts.append(f"ocr_len={ocr_text_len}")
    return best, float(max(0.0, min(1.0, conf))), "; ".join(parts)


# ---------------------------------------------------------------------------
# 图片语义：对外 API
# ---------------------------------------------------------------------------


@dataclass
class SemanticImageResult:
    path: str
    label: ImageSemanticLabel
    confidence: float
    clip_probs: Dict[str, float] = field(default_factory=dict)
    ocr_text_preview: str = ""
    ocr_keyword_hits: List[str] = field(default_factory=list)
    ocr_rule_scores: Dict[str, float] = field(default_factory=dict)
    rationale: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "clip_probs": dict(self.clip_probs),
            "ocr_text_preview": self.ocr_text_preview,
            "ocr_keyword_hits": list(self.ocr_keyword_hits),
            "ocr_rule_scores": dict(self.ocr_rule_scores),
            "rationale": self.rationale,
            "notes": list(self.notes),
        }


def classify_image_semantic(
    path: str,
    *,
    use_paddle_ocr: bool = True,
    use_clip: bool = True,
    prefer_open_clip: bool = True,
) -> SemanticImageResult:
    """
    图片第二层语义：PaddleOCR 关键词 + OpenCLIP（或 transformers CLIP）融合。
    """
    notes: List[str] = []
    ocr_text = ""
    hits: List[str] = []
    ocr_s = {"ppt_screenshot": 0.0, "homework": 0.0, "scan": 0.0, "receipt": 0.0}

    if use_paddle_ocr and _HAS_PADDLE_OCR:
        ocr_text, hits = run_paddle_ocr_on_image(path)
        ocr_s = _ocr_scores_for_image(ocr_text, hits)
    elif use_paddle_ocr:
        notes.append("未安装 paddleocr，跳过 OCR")

    clip_probs: Dict[str, float] = {}
    clip_vec: Dict[ImageSemanticLabel, float] = {k: 0.0 for k in IMAGE_SEMANTIC_LABELS}
    clip_vec["other_image"] = 1.0

    if use_clip:
        try:
            if prefer_open_clip and not _HAS_OPEN_CLIP:
                notes.append("未安装 open_clip，回退 transformers CLIP")
            raw = clip_image_probs(path, prefer_open_clip=prefer_open_clip)
            clip_probs = raw
            clip_vec = _map_clip_to_image_semantic(raw)
        except Exception as e:
            notes.append(f"CLIP 失败: {type(e).__name__}: {e}")
    else:
        notes.append("已跳过 CLIP")

    label, conf, rationale = _fuse_image_semantic(clip_vec, ocr_s, len(ocr_text))
    preview = ocr_text[:500] + ("…" if len(ocr_text) > 500 else "")

    return SemanticImageResult(
        path=os.path.abspath(path),
        label=label,
        confidence=conf,
        clip_probs=clip_probs,
        ocr_text_preview=preview,
        ocr_keyword_hits=hits,
        ocr_rule_scores=ocr_s,
        rationale=rationale,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 视频：抽帧 + CLIP
# ---------------------------------------------------------------------------

_VIDEO_CLIP_PROMPTS_EN = [
    "anime or cartoon animation style video",
    "a live action Hollywood movie or realistic TV drama",
    "video game gameplay screen capture",
    "a screen recording of a computer desktop with windows and cursor",
]

_VIDEO_PRIMARY = ("anime", "live_action", "gameplay", "screen_recording")


def sample_video_frames(path: str, num_frames: int = 3) -> List[Any]:
    if not _HAS_CV2:
        raise RuntimeError("需要 OpenCV 抽帧。安装：pip install opencv-python-headless")
    assert cv2 is not None
    cap = cv2.VideoCapture(path)
    try:
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        frames: List[Any] = []
        if n_frames <= 0:
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            return frames
        num_frames = max(1, min(int(num_frames), 8))
        if n_frames <= num_frames:
            idxs = list(range(n_frames))
        else:
            idxs = [int((i + 0.5) * n_frames / num_frames) for i in range(num_frames)]
        seen: set = set()
        for idx in idxs:
            if idx in seen:
                continue
            seen.add(idx)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return frames
    finally:
        cap.release()


def _open_clip_frame_probs_rgb(rgb: Any) -> Any:
    assert np is not None and Image is not None and torch is not None
    model, preprocess, tokenizer, device = _get_open_clip_stack()
    im = Image.fromarray(rgb)
    image_input = preprocess(im).unsqueeze(0).to(device)
    text_tokens = tokenizer(list(_VIDEO_CLIP_PROMPTS_EN)).to(device)
    with torch.no_grad():
        image_features = model.encode_image(image_input)
        text_features = model.encode_text(text_tokens)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        logits = (100.0 * image_features @ text_features.T).squeeze(0).float().cpu().numpy()
    return _softmax_np(logits)


def _tf_clip_frame_probs_rgb(rgb: Any) -> Any:
    assert Image is not None
    im = Image.fromarray(rgb)
    return tf_clip_image_probs_from_pil(im, list(_VIDEO_CLIP_PROMPTS_EN))


def tf_clip_image_probs_from_pil(im: Any, prompts: Sequence[str]) -> Any:
    model, processor, device = _get_tf_clip_stack()
    assert torch is not None and np is not None
    inputs = processor(text=list(prompts), images=im, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs)
        logits = out.logits_per_image.squeeze(0).float().cpu().numpy()
    return _softmax_np(logits)


def average_video_clip_probs(
    path: str,
    num_frames: int = 3,
    prefer_open_clip: bool = True,
) -> Dict[str, float]:
    frames = sample_video_frames(path, num_frames=num_frames)
    if not frames:
        return {k: 0.25 for k in _VIDEO_PRIMARY}
    probs_list: List[Any] = []
    for rgb in frames:
        if prefer_open_clip and _HAS_OPEN_CLIP:
            probs_list.append(_open_clip_frame_probs_rgb(rgb))
        else:
            probs_list.append(_tf_clip_frame_probs_rgb(rgb))
    assert np is not None
    stacked = np.stack(probs_list, axis=0)
    mean_p = np.mean(stacked, axis=0)
    return {k: float(mean_p[i]) for i, k in enumerate(_VIDEO_PRIMARY)}


def _video_duration_and_size(path: str) -> Tuple[float, int, Tuple[int, int]]:
    if not _HAS_CV2:
        return 0.0, 0, (0, 0)
    assert cv2 is not None
    cap = cv2.VideoCapture(path)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 0
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 0
        dur = (n / fps) if fps > 1e-3 else 0.0
        return dur, n, (w, h)
    finally:
        cap.release()


def _map_video_clip_to_label(
    p: Dict[str, float],
    duration_sec: float,
    width: int,
    height: int,
) -> Tuple[VideoSemanticLabel, float, str]:
    anime = p["anime"]
    live = p["live_action"]
    game = p["gameplay"]
    scr = p["screen_recording"]
    top = max(p, key=lambda k: p[k])
    aspect = (width / height) if height else 1.0

    if scr >= max(anime, live, game) and scr >= 0.28:
        label: VideoSemanticLabel = "screen_recording"
        if duration_sec > 600 and scr > 0.35:
            label = "course_recording"
        conf = scr / (sum(p.values()) + 1e-6)
        return label, float(min(1.0, conf)), f"clip_top=screen_recording:{scr:.2f}"

    if anime >= live and anime >= game and anime >= 0.28:
        return "anime", float(min(1.0, anime)), f"clip_top=anime:{anime:.2f}"

    if game >= live and game >= 0.26:
        return "gameplay", float(min(1.0, game)), f"clip_top=gameplay:{game:.2f}"

    if live >= 0.28:
        if duration_sec > 3600 * 0.75:
            return "tv_series", float(min(1.0, live)), f"live_long:{live:.2f};dur={duration_sec:.0f}s"
        return "movie", float(min(1.0, live)), f"live_action:{live:.2f}"

    if duration_sec > 0 and duration_sec < 120 and aspect < 0.85:
        return "downloaded_social_video", 0.55, f"heuristic_vertical_short;dur={duration_sec:.0f}s;ar={aspect:.2f}"

    if duration_sec > 0 and duration_sec < 180:
        return "short_clip", 0.5, f"heuristic_short;dur={duration_sec:.0f}s"

    return "other_video", 0.45, f"clip_flat;top={top}:{p[top]:.2f}"


@dataclass
class SemanticVideoResult:
    path: str
    label: VideoSemanticLabel
    confidence: float
    frame_probs: Dict[str, float] = field(default_factory=dict)
    duration_sec: float = 0.0
    resolution: Tuple[int, int] = (0, 0)
    rationale: str = ""
    notes: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "frame_probs": dict(self.frame_probs),
            "duration_sec": round(self.duration_sec, 3),
            "resolution": list(self.resolution),
            "rationale": self.rationale,
            "notes": list(self.notes),
        }


def classify_video_semantic(
    path: str,
    *,
    num_frames: int = 3,
    prefer_open_clip: bool = True,
) -> SemanticVideoResult:
    notes: List[str] = []
    dur, _n, (w, h) = _video_duration_and_size(path)
    try:
        p = average_video_clip_probs(
            path,
            num_frames=num_frames,
            prefer_open_clip=prefer_open_clip,
        )
    except Exception as e:
        notes.append(f"CLIP 抽帧失败: {type(e).__name__}: {e}")
        return SemanticVideoResult(
            path=os.path.abspath(path),
            label="other_video",
            confidence=0.3,
            frame_probs={},
            duration_sec=dur,
            resolution=(w, h),
            rationale="分类失败",
            notes=notes,
        )

    label, conf, rationale = _map_video_clip_to_label(p, dur, w, h)
    if prefer_open_clip and not _HAS_OPEN_CLIP:
        notes.append("未安装 open_clip，已用 transformers CLIP")
    return SemanticVideoResult(
        path=os.path.abspath(path),
        label=label,
        confidence=conf,
        frame_probs=p,
        duration_sec=dur,
        resolution=(w, h),
        rationale=rationale,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# 文档：关键词
# ---------------------------------------------------------------------------

_DOC_RULES: Tuple[Tuple[DocumentSemanticLabel, List[str]], ...] = (
    ("invoice_receipt", ["发票", "收据", "税号", "纳税人识别", "invoice", "receipt", "订单金额"]),
    ("resume", ["简历", "curriculum", "cv", "求职", "个人简介", "工作经历"]),
    ("assignment", ["作业", "assignment", "实验报告", "课程设计", "习题", "提交日期", "学号"]),
    ("lecture_notes", ["课件", "讲义", "lecture", "第", "章", "知识点", "复习提纲"]),
    ("report", ["报告", "report", "摘要", "abstract", "结论", "论文"]),
    ("slide", ["幻灯片", "slide", "演示", "ppt", "目录"]),
    ("form", ["申请表", "登记表", "form", "填表说明", "签名"]),
)


def extract_document_text(path: str, max_chars: int = 80_000) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext in (".txt", ".md", ".csv", ".rtf"):
        try:
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                return f.read(max_chars)
        except OSError:
            return ""
    if ext == ".pdf":
        try:
            from pypdf import PdfReader

            r = PdfReader(path)
            parts: List[str] = []
            for page in r.pages[:80]:
                t = page.extract_text() or ""
                parts.append(t)
                if sum(len(x) for x in parts) > max_chars:
                    break
            return "\n".join(parts)[:max_chars]
        except Exception:
            return ""
    if ext in (".docx",):
        try:
            import docx  # type: ignore

            d = docx.Document(path)
            return "\n".join(p.text for p in d.paragraphs)[:max_chars]
        except Exception:
            return ""
    return ""


def classify_document_semantic(path: str) -> Tuple[DocumentSemanticLabel, float, List[str]]:
    text = extract_document_text(path)
    low = (text or "").lower()
    name_low = os.path.basename(path).lower()
    hits: List[str] = []
    scores: Dict[str, float] = {}

    for label, kws in _DOC_RULES:
        sc = 0.0
        for kw in kws:
            if kw.lower() in low or kw.lower() in name_low:
                sc += 1.0
                hits.append(f"{label}:{kw}")
        if sc:
            scores[label] = sc

    feat = fc.extract_file_features(path)
    if feat.extension in (".ppt", ".pptx"):
        scores["slide"] = scores.get("slide", 0) + 2.0
        hits.append("ext:slide")

    if not scores:
        return "other_document", 0.4, hits

    best = max(scores, key=lambda k: scores[k])
    tot = sum(scores.values())
    conf = min(1.0, 0.45 + 0.2 * scores[best] / (tot + 1e-6))
    return best, float(conf), hits  # type: ignore[return-value]


@dataclass
class SemanticDocumentResult:
    path: str
    label: DocumentSemanticLabel
    confidence: float
    keyword_hits: List[str] = field(default_factory=list)
    text_preview: str = ""

    def to_dict(self) -> Dict[str, object]:
        return {
            "path": self.path,
            "label": self.label,
            "confidence": round(self.confidence, 4),
            "keyword_hits": list(self.keyword_hits),
            "text_preview": self.text_preview,
        }


def classify_document_semantic_full(path: str) -> SemanticDocumentResult:
    label, conf, hits = classify_document_semantic(path)
    preview = extract_document_text(path, max_chars=2000)[:800]
    return SemanticDocumentResult(
        path=os.path.abspath(path),
        label=label,
        confidence=conf,
        keyword_hits=hits,
        text_preview=preview,
    )


# ---------------------------------------------------------------------------
# 全文件：第一层 + 第二层
# ---------------------------------------------------------------------------


@dataclass
class FullClassificationResult:
    layer1: fc.ClassificationResult
    image_semantic: Optional[SemanticImageResult] = None
    video_semantic: Optional[SemanticVideoResult] = None
    document_semantic: Optional[SemanticDocumentResult] = None

    def to_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {
            "layer1": self.layer1.to_dict(),
        }
        if self.image_semantic:
            d["image_semantic"] = self.image_semantic.to_dict()
        if self.video_semantic:
            d["video_semantic"] = self.video_semantic.to_dict()
        if self.document_semantic:
            d["document_semantic"] = self.document_semantic.to_dict()
        return d


def classify_file_with_semantics(
    path: str,
    *,
    run_image_semantic: bool = True,
    run_video_semantic: bool = True,
    run_document_semantic: bool = True,
    video_num_frames: int = 3,
    prefer_open_clip: bool = True,
    use_paddle_for_image: bool = True,
) -> FullClassificationResult:
    layer1 = fc.classify_file(path)
    img_sem: Optional[SemanticImageResult] = None
    vid_sem: Optional[SemanticVideoResult] = None
    doc_sem: Optional[SemanticDocumentResult] = None

    if layer1.coarse == "image" and run_image_semantic:
        img_sem = classify_image_semantic(
            path,
            use_paddle_ocr=use_paddle_for_image,
            use_clip=True,
            prefer_open_clip=prefer_open_clip,
        )
    elif layer1.coarse == "video" and run_video_semantic:
        vid_sem = classify_video_semantic(
            path,
            num_frames=video_num_frames,
            prefer_open_clip=prefer_open_clip,
        )
    elif layer1.coarse == "document" and run_document_semantic:
        doc_sem = classify_document_semantic_full(path)

    return FullClassificationResult(
        layer1=layer1,
        image_semantic=img_sem,
        video_semantic=vid_sem,
        document_semantic=doc_sem,
    )
