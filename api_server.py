#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件夹清理 Web API（前后端分离）。
- SSE：空目录 + 重复文件扫描进度
- REST：大文件 / 最近 / 未使用 / 垃圾 / 相似图片（感知哈希）/ 自动归类
- 统一错误抛出：detail 包含 message/type/trace
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from file_classification_pipeline import classify_file_full_pipeline
from folder_cleaner_logic import (
    _DEFAULT_DUP_EXTENSIONS,
    collect_similar_image_paths,
    collect_similar_image_paths_continue,
    duplicate_preview_jpeg,
    find_duplicate_groups,
    find_empty_dirs,
    find_top_n_largest_files,
    find_top_n_recent_files,
    find_top_n_unused_files,
    format_local_timestamp,
    normalize_extension,
    open_folder_in_file_manager,
    relpath_display,
    run_perceptual_hash_similar_groups,
    scan_junk_files,
    try_remove_empty_dir,
    try_remove_file,
)

app = FastAPI(title="文件夹清理 API", version="2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = Path(__file__).resolve().parent / "web"


def _path_under_root(root: str, path: str) -> bool:
    try:
        r = os.path.realpath(root)
        p = os.path.realpath(path)
        return os.path.commonpath([r, p]) == r
    except (ValueError, OSError):
        return False


def _clean_abs_path(raw: str) -> str:
    return os.path.abspath((raw or "").strip().strip('"').strip("'"))


def _existing_files_under_root(root: str, paths: Sequence[str]) -> List[str]:
    """去重并保持顺序，仅保留根目录下仍存在的文件路径。"""
    out: List[str] = []
    seen: Set[str] = set()
    for raw in paths:
        ap = _clean_abs_path(raw)
        if ap in seen:
            continue
        if not _path_under_root(root, ap) or not os.path.isfile(ap):
            continue
        seen.add(ap)
        out.append(ap)
    return out


def _error_detail(e: BaseException) -> Dict[str, str]:
    return {
        "message": str(e),
        "type": type(e).__name__,
        "trace": traceback.format_exc(),
    }


def _must_root(path_raw: str) -> str:
    root = _clean_abs_path(path_raw)
    if not os.path.isdir(root):
        raise HTTPException(
            status_code=400,
            detail={
                "message": "根目录不存在或不是文件夹",
                "type": "InvalidRoot",
                "path": root,
            },
        )
    return root


def _parse_extensions_param(raw: str) -> Optional[Set[str]]:
    if not raw or not raw.strip():
        return None
    parts = [normalize_extension(x) for x in raw.split(",")]
    s = {p for p in parts if p}
    return s if s else None


class DeleteEmptyBody(BaseModel):
    root: str
    paths: List[str] = Field(default_factory=list)


class DeleteFilesBody(BaseModel):
    root: str
    paths: List[str] = Field(default_factory=list)


class TopNBody(BaseModel):
    root: str
    top_n: int = 200


class OpenFolderOfFileBody(BaseModel):
    root: str
    path: str


class ClassifyMoveItem(BaseModel):
    src: str
    dest_dir: str


class ClassifyMoveBody(BaseModel):
    root: str
    items: List[ClassifyMoveItem] = Field(default_factory=list)
    create_dirs: bool = True


class JunkBody(BaseModel):
    root: str
    include_browser_cache: bool = False


class ClipBody(BaseModel):
    root: str
    threshold: float = 0.88
    max_files: int = 120
    batch_size: int = 8
    continue_mode: bool = False
    previous_input_paths: List[str] = Field(default_factory=list)
    seed_paths: List[str] = Field(default_factory=list)


class ClassifyBody(BaseModel):
    root: str
    limit: int = 120
    run_ocr_for_image: bool = True
    include_clip_embedding: bool = False
    compute_hash: bool = False
    hash_max_bytes: int = 0
    rule_weight: float = 0.55
    image_rule_weight: float = 0.65
    top_k_candidates: int = 5


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.get("/api/default-extensions")
def default_extensions() -> Dict[str, List[str]]:
    return {"extensions": list(_DEFAULT_DUP_EXTENSIONS)}


@app.post("/api/analyze/large-files")
def analyze_large_files(body: TopNBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        rows = find_top_n_largest_files(root, body.top_n, progress=None)
        return {"items": [{"path": p, "size": s} for p, s in rows]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


@app.post("/api/analyze/recent-files")
def analyze_recent_files(body: TopNBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        rows = find_top_n_recent_files(root, body.top_n, progress=None)
        return {
            "items": [
                {"path": p, "size": s, "ts": t, "ts_text": format_local_timestamp(t)}
                for p, s, t in rows
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


@app.post("/api/analyze/unused-files")
def analyze_unused_files(body: TopNBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        rows = find_top_n_unused_files(root, body.top_n, progress=None)
        return {
            "items": [
                {"path": p, "size": s, "ts": t, "ts_text": format_local_timestamp(t)}
                for p, s, t in rows
            ]
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


@app.post("/api/open-folder-of-file")
def open_folder_of_file(body: OpenFolderOfFileBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        ap = _clean_abs_path(body.path)
        if not _path_under_root(root, ap):
            raise HTTPException(status_code=400, detail="路径不在扫描根目录下")
        if not os.path.exists(ap):
            raise HTTPException(status_code=404, detail="文件不存在")
        folder = ap if os.path.isdir(ap) else os.path.dirname(ap)
        ok, err = open_folder_in_file_manager(folder)
        if not ok:
            raise HTTPException(status_code=500, detail=err or "无法打开文件夹")
        return {"ok": True, "folder": folder}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


def _unique_target_path(dest_dir: str, filename: str) -> str:
    target = os.path.join(dest_dir, filename)
    if not os.path.exists(target):
        return target
    stem, ext = os.path.splitext(filename)
    idx = 1
    while idx < 10000:
        cand = os.path.join(dest_dir, f"{stem} ({idx}){ext}")
        if not os.path.exists(cand):
            return cand
        idx += 1
    raise RuntimeError("目标目录重名冲突过多，无法自动生成可用文件名")


@app.post("/api/classify/apply-plan")
def classify_apply_plan(body: ClassifyMoveBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        moved = 0
        skipped: List[str] = []
        errors: List[str] = []
        for it in body.items:
            src = _clean_abs_path(it.src)
            dest_dir = _clean_abs_path(it.dest_dir)
            if not _path_under_root(root, src) or not _path_under_root(root, dest_dir):
                errors.append(f"路径不在扫描根目录下：{src} -> {dest_dir}")
                continue
            if not os.path.isfile(src):
                skipped.append(f"源文件不存在或不是文件：{src}")
                continue
            if not os.path.isdir(dest_dir):
                if body.create_dirs:
                    os.makedirs(dest_dir, exist_ok=True)
                else:
                    skipped.append(f"目标目录不存在：{dest_dir}")
                    continue
            try:
                target = _unique_target_path(dest_dir, os.path.basename(src))
                shutil.move(src, target)
                moved += 1
            except Exception as e:
                errors.append(f"{src} -> {dest_dir}: {e}")
        return {"moved": moved, "skipped": skipped, "errors": errors}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


@app.post("/api/analyze/junk-files")
def analyze_junk_files(body: JunkBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        rows = scan_junk_files(root, body.include_browser_cache, progress=None)
        return {"items": [{"path": p, "size": s} for p, s in rows]}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


@app.post("/api/analyze/clip-similar")
def analyze_clip_similar(body: ClipBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        seeds: List[str] = []
        if body.continue_mode:
            if not body.previous_input_paths:
                raise HTTPException(
                    status_code=400,
                    detail="继续查找需要上一轮的候选列表。请先执行一次「分析相似图片」，再点「继续查找」。",
                )
            seeds = _existing_files_under_root(root, body.seed_paths)
            if not seeds:
                raise HTTPException(
                    status_code=400,
                    detail="请先在相似组里勾选要保留的图片，作为与「余下图片」合并的种子。",
                )
            prev = _existing_files_under_root(root, body.previous_input_paths)
            paths = collect_similar_image_paths_continue(
                root,
                max_files=body.max_files,
                previous_input_paths=prev,
                seed_paths=seeds,
                progress=None,
            )
        else:
            paths = collect_similar_image_paths(root, max_files=body.max_files, progress=None)
        groups, analyzed_paths = run_perceptual_hash_similar_groups(
            paths=paths,
            threshold=float(max(0.75, min(body.threshold, 0.995))),
            batch_size=max(1, min(int(body.batch_size), 64)),
            progress=None,
        )
        analyzed_set = set(analyzed_paths)
        skipped_paths = [p for p in paths if p not in analyzed_set]
        seed_set = set(seeds)
        fresh_in_batch = [p for p in paths if p not in seed_set]
        out: Dict[str, Any] = {
            "groups": groups,
            "input_count": len(paths),
            "input_paths": paths,
            "analyzed_count": len(analyzed_paths),
            "analyzed_paths": analyzed_paths,
            "skipped_count": len(skipped_paths),
            "skipped_paths": skipped_paths,
            "continue_mode": bool(body.continue_mode),
            "seed_paths_used": seeds,
            "seed_in_batch_count": sum(1 for p in paths if p in seed_set),
            "fresh_in_batch_count": len(fresh_in_batch),
        }
        return out
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


def _list_files_limited(root: str, limit: int) -> List[str]:
    out: List[str] = []
    lim = max(1, min(int(limit), 2000))
    for dirpath, _dirs, files in os.walk(root, topdown=True, followlinks=False):
        for name in files:
            p = os.path.join(dirpath, name)
            if not os.path.isfile(p):
                continue
            out.append(os.path.abspath(p))
            if len(out) >= lim:
                return out
    return out


def _folder_context(path: str, siblings: Sequence[str]) -> Tuple[List[str], List[Tuple[str, float]]]:
    my_dir = os.path.dirname(path)
    names: List[str] = []
    mts: List[Tuple[str, float]] = []
    for s in siblings:
        if os.path.dirname(s) != my_dir:
            continue
        bn = os.path.basename(s)
        names.append(bn)
        try:
            mts.append((bn, float(os.path.getmtime(s))))
        except OSError:
            continue
    return names, mts


@app.post("/api/analyze/classify")
def analyze_classify(body: ClassifyBody) -> Dict[str, Any]:
    try:
        root = _must_root(body.root)
        files = _list_files_limited(root, body.limit)
        results: List[Dict[str, Any]] = []
        errors: List[Dict[str, str]] = []
        for p in files:
            try:
                sib_names, sib_mts = _folder_context(p, files)
                out = classify_file_full_pipeline(
                    p,
                    same_folder_filenames=sib_names,
                    peer_mtimes=sib_mts,
                    compute_hash=body.compute_hash,
                    hash_max_bytes=max(0, int(body.hash_max_bytes)),
                    run_ocr_for_image=body.run_ocr_for_image,
                    include_clip_embedding=body.include_clip_embedding,
                    rule_weight=float(body.rule_weight),
                    image_rule_weight=float(body.image_rule_weight),
                    top_k_candidates=max(1, min(int(body.top_k_candidates), 10)),
                )
                d = out.to_dict()
                results.append(
                    {
                        "path": d["scan"]["path"],
                        "size": d["scan"]["size"],
                        "coarse": d["coarse"],
                        "primary_label": d["primary_label"],
                        "confidence": d["confidence"],
                        "suggested_action": d["suggested_action"],
                        "top_candidates": d["candidate_labels"],
                        "summary": d["explainability_summary"],
                        "confidence_note": d.get("confidence_note", ""),
                        "decision_policy": d.get("decision_policy", ""),
                        "classification_disclaimer": d.get("classification_disclaimer", ""),
                    }
                )
            except Exception as e:
                errors.append(
                    {
                        "path": p,
                        "type": type(e).__name__,
                        "message": str(e),
                        "trace": traceback.format_exc(),
                    }
                )
        return {
            "items": results,
            "errors": errors,
            "scanned": len(files),
            "ok_count": len(results),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=_error_detail(e)) from e


@app.get("/api/thumbnail")
def thumbnail(
    path: str = Query(..., description="文件绝对路径"),
    root: str = Query(..., description="扫描根目录，用于校验"),
) -> Response:
    ap = _clean_abs_path(path)
    rr = _clean_abs_path(root)
    if not os.path.isfile(ap) or not _path_under_root(rr, ap):
        raise HTTPException(status_code=404, detail="文件不可访问或不在根目录下")
    data = duplicate_preview_jpeg(ap)
    if not data:
        raise HTTPException(status_code=404, detail="无可用缩略图")
    return Response(content=data, media_type="image/jpeg")


def _native_pick_folder() -> str:
    """在运行服务的本机上弹出系统「选择文件夹」对话框，返回绝对路径或空字符串。"""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except tk.TclError:
        pass
    try:
        path = filedialog.askdirectory(title="选择要扫描的文件夹", mustexist=True)
    finally:
        root.destroy()
    return (path or "").strip()


@app.post("/api/pick-folder")
async def pick_folder() -> Dict[str, Any]:
    """
    打开本机原生文件夹选择对话框（tkinter）。
    浏览器无法把完整磁盘路径交给服务器，因此由后端在「运行 api_server 的电脑」上弹窗。
    """
    try:
        path = await asyncio.to_thread(_native_pick_folder)
    except Exception as e:
        raise HTTPException(
            status_code=501,
            detail={
                "message": "无法打开文件夹对话框（常见原因：无图形界面 / 未安装 tkinter）",
                "type": type(e).__name__,
                "trace": traceback.format_exc(),
            },
        ) from e
    if not path:
        return {"cancelled": True, "path": ""}
    abs_path = os.path.abspath(path)
    if not os.path.isdir(abs_path):
        raise HTTPException(status_code=400, detail="所选路径不是有效文件夹")
    return {"cancelled": False, "path": abs_path}


@app.post("/api/delete/empty-dirs")
def delete_empty_dirs(body: DeleteEmptyBody) -> Dict[str, Any]:
    root = _must_root(body.root)
    paths_abs = [os.path.abspath(p) for p in body.paths]
    for p in paths_abs:
        if not _path_under_root(root, p):
            raise HTTPException(status_code=400, detail=f"路径不在扫描根目录下：{p}")
    paths_sorted = sorted(paths_abs, key=lambda p: (-p.count(os.sep), -len(p)))
    errors: List[str] = []
    removed = 0
    for p in paths_sorted:
        ok, err = try_remove_empty_dir(p)
        if ok:
            removed += 1
        else:
            errors.append(f"{relpath_display(root, p)}: {err}")
    return {"removed": removed, "errors": errors}


@app.post("/api/delete/files")
def delete_files(body: DeleteFilesBody) -> Dict[str, Any]:
    root = _must_root(body.root)
    errors: List[str] = []
    removed = 0
    for p in body.paths:
        ap = _clean_abs_path(p)
        if not _path_under_root(root, ap):
            raise HTTPException(status_code=400, detail=f"路径不在扫描根目录下：{ap}")
        if not os.path.isfile(ap):
            errors.append(f"{relpath_display(root, ap)}: 不是文件或不存在")
            continue
        ok, err = try_remove_file(ap)
        if ok:
            removed += 1
        else:
            errors.append(f"{relpath_display(root, ap)}: {err}")
    return {"removed": removed, "errors": errors}


def _sse(data: Dict[str, Any]) -> str:
    return f"data: {json.dumps(data, ensure_ascii=False)}\n\n"


@app.get("/api/scan/stream")
async def scan_stream(
    root: str = Query(..., description="要扫描的根目录绝对路径"),
    extensions: str = Query("", description="逗号分隔扩展名，留空表示全部类型"),
) -> StreamingResponse:
    scan_root = _must_root(root)

    ext_set = _parse_extensions_param(extensions)
    loop = asyncio.get_running_loop()
    q: asyncio.Queue = asyncio.Queue()

    def push(item: Dict[str, Any]) -> None:
        loop.call_soon_threadsafe(q.put_nowait, item)

    def work() -> None:
        try:
            ph1 = "阶段 1/2：空文件夹"

            def throttle_put(phase: str):
                last_t = [-1.0]

                def _cb(
                    processed_files: int,
                    total_files: Optional[int],
                    processed_bytes: int,
                    total_bytes: Optional[int],
                ) -> None:
                    now = time.time()
                    done_items = total_files is not None and processed_files >= total_files
                    done_bytes = (
                        total_bytes is not None
                        and total_bytes > 0
                        and processed_bytes >= total_bytes
                    )
                    done = done_items or done_bytes
                    if not done and (now - last_t[0] < 0.12):
                        return
                    last_t[0] = now
                    push(
                        {
                            "event": "progress",
                            "phase": phase,
                            "processed": processed_files,
                            "total": total_files,
                            "processed_bytes": processed_bytes,
                            "total_bytes": total_bytes,
                        }
                    )

                return _cb

            push({"event": "start", "root": scan_root, "job_id": str(uuid.uuid4())})
            push(
                {
                    "event": "progress",
                    "phase": ph1,
                    "processed": 0,
                    "total": None,
                    "processed_bytes": 0,
                    "total_bytes": None,
                }
            )
            ed = find_empty_dirs(scan_root, progress=throttle_put(ph1))
            ph2 = "阶段 2/2：重复文件（遍历与 MD5）"
            push(
                {
                    "event": "progress",
                    "phase": ph2,
                    "processed": 0,
                    "total": None,
                    "processed_bytes": 0,
                    "total_bytes": None,
                }
            )
            dg = find_duplicate_groups(scan_root, progress=throttle_put(ph2), extensions=ext_set)
            dup_out = [
                {"digest": digest, "size": size, "paths": paths} for digest, size, paths in dg
            ]
            push(
                {
                    "event": "result",
                    "empty_dirs": ed,
                    "dup_groups": dup_out,
                }
            )
        except Exception as e:
            push(
                {
                    "event": "error",
                    "message": str(e),
                    "trace": traceback.format_exc(),
                }
            )
        finally:
            push({"event": "end"})

    threading.Thread(target=work, daemon=True).start()

    async def event_gen():
        while True:
            item = await q.get()
            yield _sse(item)
            if item.get("event") == "end":
                break

    return StreamingResponse(
        event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if WEB_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")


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
