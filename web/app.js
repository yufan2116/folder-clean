(() => {
  const $ = (id) => document.getElementById(id);
  const THUMB_EXTS = new Set([
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".tif", ".tiff",
    ".mp4", ".mkv", ".avi", ".mov", ".m4v", ".wmv", ".flv", ".webm", ".mpeg", ".mpg", ".3gp",
  ]);

  /** @type {AbortController | null} */
  let scanAbort = null;
  let scanRoot = "";
  let emptyDirs = [];
  let dupGroups = [];
  let junkItems = [];
  let clipGroups = [];
  /** 上一轮相似分析的候选路径（用于「继续查找」排除已扫描过的候选） */
  let lastClipInputPaths = [];
  let classifyItems = [];
  let classifyPlan = [];
  /** 当前阶段开始时间（用于 ETA） */
  let phaseStart = 0;
  let phaseKey = "";

  function formatEta(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "—";
    if (sec < 1) return "不到 1 秒";
    if (sec < 60) return `约 ${Math.floor(sec)} 秒`;
    const m = Math.floor(sec / 60);
    const s = Math.floor(sec % 60);
    if (m < 60) return `约 ${m} 分 ${String(s).padStart(2, "0")} 秒`;
    const h = Math.floor(m / 60);
    const mm = m % 60;
    return `约 ${h} 小时 ${mm} 分`;
  }

  function formatSpeedBytes(bps) {
    if (bps >= 1024 * 1024 * 1024) return `${(bps / (1024 * 1024 * 1024)).toFixed(2)} GB/s`;
    if (bps >= 1024 * 1024) return `${(bps / (1024 * 1024)).toFixed(2)} MB/s`;
    if (bps >= 1024) return `${(bps / 1024).toFixed(1)} KB/s`;
    return `${bps.toFixed(0)} B/s`;
  }

  function getErrorDetail(data) {
    if (!data) return "未知错误";
    if (typeof data.detail === "string") return data.detail;
    if (data.detail && typeof data.detail.message === "string") return data.detail.message;
    if (typeof data.message === "string") return data.message;
    return JSON.stringify(data);
  }

  async function postJson(url, body) {
    const r = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    let data = null;
    try {
      data = await r.json();
    } catch {
      data = null;
    }
    if (!r.ok) {
      const msg = getErrorDetail(data) || `HTTP ${r.status}`;
      const trace = data?.detail?.trace || data?.trace;
      if (trace) console.error(trace);
      throw new Error(msg);
    }
    return data || {};
  }

  async function openParentFolder(absPath) {
    const root = ensureRootOrNotify();
    if (!root) return;
    try {
      await postJson("/api/open-folder-of-file", { root, path: absPath });
      $("statusLine").textContent = "已在资源管理器打开文件所在文件夹。";
      showToast("已打开所在文件夹");
    } catch (e) {
      $("statusLine").textContent = `打开文件夹失败：${e.message || e}`;
      alert(e.message || String(e));
    }
  }

  let floatingProgressHideTimer = null;

  function syncFloatingProgress() {
    const dock = $("floatingProgress");
    const dockFill = $("floatingProgressFill");
    const dockText = $("floatingProgressText");
    const fill = $("progressFill");
    const statusLine = $("statusLine");
    if (!dock || !dockFill || !dockText || !fill || !statusLine) return;
    dockFill.style.width = fill.style.width || "0%";
    dockText.textContent = statusLine.textContent || "";
  }

  function showFloatingProgress(persist = false) {
    const dock = $("floatingProgress");
    if (!dock) return;
    syncFloatingProgress();
    dock.hidden = false;
    if (persist) {
      clearTimeout(floatingProgressHideTimer);
      return;
    }
    clearTimeout(floatingProgressHideTimer);
    floatingProgressHideTimer = setTimeout(() => {
      if (!$("btnScan")?.disabled) dock.hidden = true;
    }, 4000);
  }

  function updateEtaLine(phase, processed, total, processedBytes, totalBytes) {
    const statusLine = $("statusLine");
    const fill = $("progressFill");
    if (phase !== phaseKey) {
      phaseKey = phase;
      phaseStart = performance.now() / 1000;
    }
    const elapsed = performance.now() / 1000 - phaseStart;
    let text = `${phase} · 已处理 ${processed}`;
    if (total != null) text += ` / ${total}`;
    if (totalBytes != null && totalBytes > 0) {
      text += ` · 已读 ${formatSize(processedBytes)} / ${formatSize(totalBytes)}`;
    }

    if (
      totalBytes != null &&
      totalBytes > 0 &&
      processedBytes < totalBytes &&
      elapsed >= 0.5
    ) {
      const speed = processedBytes / elapsed;
      const remaining = totalBytes - processedBytes;
      if (speed > 1e-9) {
        const eta = remaining / speed;
        text += ` · 剩余 ${formatEta(eta)} · ${formatSpeedBytes(speed)}`;
      }
    } else if (total != null && total > 0 && processed < total && elapsed >= 0.5) {
      const speed = processed / elapsed;
      const remaining = total - processed;
      if (speed > 1e-9) {
        const eta = remaining / speed;
        text += ` · 剩余 ${formatEta(eta)} · ${speed.toFixed(1)} 项/秒`;
      }
    }
    statusLine.textContent = text;

    if (totalBytes != null && totalBytes > 0) {
      const pct = Math.min(100, (100 * processedBytes) / totalBytes);
      fill.style.width = `${pct}%`;
    } else if (total != null && total > 0) {
      const pct = Math.min(100, (100 * processed) / total);
      fill.style.width = `${pct}%`;
    } else {
      fill.style.width = "0%";
    }
    syncFloatingProgress();
    showFloatingProgress(true);
  }

  function setScanning(busy) {
    $("btnScan").disabled = busy;
    $("btnStop").disabled = !busy;
    if (busy) {
      showFloatingProgress(true);
    } else {
      showFloatingProgress(false);
    }
  }

  function renderEmptyList() {
    const box = $("emptyList");
    $("emptyCount").textContent = String(emptyDirs.length);
    box.innerHTML = "";
    const base = scanRoot;
    emptyDirs.forEach((abs, i) => {
      const rel = abs.startsWith(base) ? abs.slice(base.length).replace(/^[/\\]/, "") : abs;
      const lab = document.createElement("label");
      lab.innerHTML = `<input type="checkbox" data-i="${i}" /><span>${rel || abs}</span>`;
      box.appendChild(lab);
    });
  }

  function thumbSrc(absPath) {
    if (!scanRoot) return "";
    const i = absPath.lastIndexOf(".");
    const ext = i >= 0 ? absPath.slice(i).toLowerCase() : "";
    if (!THUMB_EXTS.has(ext)) return "";
    const u = `/api/thumbnail?root=${encodeURIComponent(scanRoot)}&path=${encodeURIComponent(absPath)}`;
    return u;
  }

  function renderDupGroups() {
    const box = $("dupGroups");
    $("dupCount").textContent = String(dupGroups.length);
    box.innerHTML = "";
    dupGroups.forEach((g, gi) => {
      const wrap = document.createElement("div");
      wrap.className = "dup-group";
      const h = document.createElement("h3");
      const d = (g.digest || "").slice(0, 12);
      h.textContent = `组 ${gi + 1} · ${d}${d ? "…" : ""} · ${formatSize(g.size)} · ${g.paths.length} 个文件`;
      wrap.appendChild(h);
      g.paths.forEach((p, pi) => {
        const rel = p.startsWith(scanRoot) ? p.slice(scanRoot.length).replace(/^[/\\]/, "") : p;
        const row = document.createElement("div");
        row.className = "dup-path";
        const checked = pi === 0 ? "checked" : "";
        const src = thumbSrc(p);
        const imgHtml = src
          ? `<div class="dup-thumb-wrap"><img class="dup-thumb" src="${src}" alt="" loading="lazy" decoding="async" onerror="this.classList.add('dup-thumb--missing')" /></div>`
          : `<div class="dup-thumb-wrap"></div>`;
        row.innerHTML = `${imgHtml}<input type="checkbox" class="dup-keep" data-g="${gi}" value="${encodeURIComponent(p)}" ${checked} title="保留" /><span class="dup-path-text">${rel || p}</span>`;
        wrap.appendChild(row);
      });
      box.appendChild(wrap);
    });
  }

  function renderSimpleFileList(id, items, withTime = false, options = {}) {
    const { withThumb = false, enableOpenFolder = false } = options;
    const box = $(id);
    box.innerHTML = "";
    const base = scanRoot;
    items.forEach((it) => {
      const p = it.path || "";
      const rel = p.startsWith(base) ? p.slice(base.length).replace(/^[/\\]/, "") : p;
      const line = document.createElement("label");
      line.className = withThumb ? "list-item list-item--with-thumb" : "list-item";
      const tm = withTime ? ` | ${it.ts_text || ""}` : "";
      const src = withThumb ? thumbSrc(p) : "";
      const thumbHtml = src
        ? `<div class="dup-thumb-wrap"><img class="dup-thumb" src="${src}" alt="" loading="lazy" decoding="async" onerror="this.classList.add('dup-thumb--missing')" /></div>`
        : "";
      line.innerHTML = `${thumbHtml}<span>${formatSize(it.size || 0)} | ${rel || p}${tm}</span>`;
      if (enableOpenFolder) {
        line.title = "双击打开所在文件夹";
        line.addEventListener("dblclick", () => {
          openParentFolder(p);
        });
      }
      box.appendChild(line);
    });
  }

  function renderJunk() {
    const box = $("junkList");
    box.innerHTML = "";
    junkItems.forEach((it, i) => {
      const rel = it.path.startsWith(scanRoot)
        ? it.path.slice(scanRoot.length).replace(/^[/\\]/, "")
        : it.path;
      const line = document.createElement("label");
      line.innerHTML = `<input type="checkbox" data-j="${i}" /><span>${formatSize(it.size)} | ${rel || it.path}</span>`;
      box.appendChild(line);
    });
  }

  function renderClipPathList(elementId, paths) {
    const box = $(elementId);
    if (!box) return;
    box.innerHTML = "";
    const base = scanRoot;
    const list = paths || [];
    if (!list.length) {
      const empty = document.createElement("div");
      empty.className = "clip-scope-line";
      empty.textContent = "（无）";
      box.appendChild(empty);
      return;
    }
    list.forEach((p) => {
      const rel = p.startsWith(base) ? p.slice(base.length).replace(/^[/\\]/, "") : p;
      const line = document.createElement("div");
      line.className = "clip-scope-line";
      line.textContent = rel || p;
      line.title = `${p}\n双击打开所在文件夹`;
      line.addEventListener("dblclick", () => openParentFolder(p));
      box.appendChild(line);
    });
  }

  function collectClipSeedPathsFromUI() {
    const box = $("clipGroups");
    if (!box) return [];
    const ordered = [];
    const seen = new Set();
    box.querySelectorAll(".clip-keep:checked").forEach((el) => {
      const p = decodeURIComponent(el.value);
      if (!p || seen.has(p)) return;
      seen.add(p);
      ordered.push(p);
    });
    return ordered;
  }

  function applyClipResult(data, opts = {}) {
    const continued = Boolean(opts.continued);
    clipGroups = data.groups || [];
    renderClipGroups();
    const cand = data.input_count ?? (data.input_paths || []).length;
    const okN = data.analyzed_count ?? (data.analyzed_paths || []).length;
    const skipN = data.skipped_count ?? (data.skipped_paths || []).length;
    const det = $("clipScopeDetails");
    if (det) det.hidden = false;
    const cc = $("clipCandCount");
    const co = $("clipOkCount");
    const cs = $("clipSkipCount");
    if (cc) cc.textContent = String(cand);
    if (co) co.textContent = String(okN);
    if (cs) cs.textContent = String(skipN);
    renderClipPathList("clipAnalyzedList", data.analyzed_paths || []);
    renderClipPathList("clipSkippedList", data.skipped_paths || []);
    let msg = `相似图（dHash+pHash）完成：候选 ${cand} 张，成功计算 ${okN} 张，跳过 ${skipN} 张；相似组 ${clipGroups.length} 个。展开「本次分析范围」可查看具体路径。`;
    if (continued) {
      const sn = data.seed_in_batch_count ?? 0;
      const fn = data.fresh_in_batch_count ?? 0;
      msg = `继续查找完成：本轮候选 ${cand} 张（种子 ${sn} 张 + 新纳入 ${fn} 张），成功计算 ${okN} 张，跳过 ${skipN} 张；相似组 ${clipGroups.length} 个。`;
    }
    $("statusLine").textContent = msg;
  }

  function renderClipGroups() {
    const box = $("clipGroups");
    box.innerHTML = "";
    clipGroups.forEach((g, gi) => {
      const wrap = document.createElement("div");
      wrap.className = "dup-group";
      const h = document.createElement("h3");
      h.textContent = `相似组 ${gi + 1} · ${g.length} 个文件`;
      wrap.appendChild(h);
      g.forEach((p, pi) => {
        const rel = p.startsWith(scanRoot) ? p.slice(scanRoot.length).replace(/^[/\\]/, "") : p;
        const src = thumbSrc(p);
        const row = document.createElement("div");
        row.className = "dup-path";
        row.innerHTML = `<div class="dup-thumb-wrap"><img class="dup-thumb" src="${src}" alt="" loading="lazy" decoding="async" onerror="this.classList.add('dup-thumb--missing')" /></div><input type="checkbox" class="clip-keep" data-g="${gi}" value="${encodeURIComponent(p)}" ${pi === 0 ? "checked" : ""} /><span class="dup-path-text">${rel || p}</span>`;
        wrap.appendChild(row);
      });
      box.appendChild(wrap);
    });
  }

  function classifyActionText(action) {
    const a = String(action || "").toLowerCase();
    if (a.includes("archive") || a.includes("归档")) return "建议归档到对应类别文件夹（手动确认）";
    if (a.includes("review") || a.includes("复核")) return "建议人工复核后再决定是否移动";
    if (a.includes("delete") || a.includes("删除")) return "建议人工确认后再删除";
    return "建议人工确认后再整理";
  }

  function formatCandidateText(cands) {
    if (!Array.isArray(cands) || !cands.length) return "无";
    return cands
      .slice(0, 3)
      .map((x) => {
        const label = x?.label || x?.name || "";
        const score = Number(x?.score ?? x?.probability ?? x?.confidence);
        if (!label) return "";
        if (Number.isFinite(score)) return `${label} (${score.toFixed(3)})`;
        return String(label);
      })
      .filter(Boolean)
      .join(" | ") || "无";
  }

  function renderClassifyResults(items) {
    const box = $("classifyList");
    box.innerHTML = "";
    const base = scanRoot;
    items.forEach((it) => {
      const p = it.path || "";
      const rel = p.startsWith(base) ? p.slice(base.length).replace(/^[/\\]/, "") : p;
      const conf = Number(it.confidence || 0);
      const line = document.createElement("label");
      line.className = "list-item";
      line.title = "双击打开该文件所在文件夹";
      line.innerHTML = `<span>
文件：${rel || p}
 | 归类：${it.primary_label || "unknown"}（粗分类：${it.coarse || "-"}）
 | 置信度：${conf.toFixed(3)}
 | 候选：${formatCandidateText(it.top_candidates)}
 | 建议：${classifyActionText(it.suggested_action)}
 | 说明：${it.summary || it.confidence_note || "无"}
</span>`;
      line.addEventListener("dblclick", () => openParentFolder(p));
      box.appendChild(line);
    });
  }

  function buildClassifyPlan(items) {
    const root = currentRoot();
    const safe = (s) => String(s || "other").trim().replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_");
    return (items || []).map((it) => {
      const label = safe(it.primary_label || "other");
      const destDir = `${root}\\分类建议\\${label}`;
      return {
        src: it.path || "",
        label,
        destDir,
      };
    }).filter((x) => x.src && x.destDir);
  }

  function renderClassifyPlan() {
    const box = $("classifyPlanList");
    const countEl = $("classifyPlanCount");
    if (!box || !countEl) return;
    box.innerHTML = "";
    countEl.textContent = String(classifyPlan.length);
    const base = scanRoot;
    classifyPlan.forEach((row, i) => {
      const rel = row.src.startsWith(base) ? row.src.slice(base.length).replace(/^[/\\]/, "") : row.src;
      const line = document.createElement("label");
      line.className = "list-item";
      line.innerHTML = `<input type="checkbox" data-cp="${i}" checked />
<span>文件：${rel || row.src} | 建议标签：${row.label} | 目标目录：${row.destDir}</span>`;
      line.title = "双击打开源文件所在目录";
      line.addEventListener("dblclick", () => openParentFolder(row.src));
      box.appendChild(line);
    });
  }

  function selectedClassifyPlanItems() {
    const out = [];
    $("classifyPlanList").querySelectorAll("input[data-cp]:checked").forEach((el) => {
      const idx = Number(el.dataset.cp);
      const row = classifyPlan[idx];
      if (row) out.push({ src: row.src, dest_dir: row.destDir });
    });
    return out;
  }

  async function genClassifyPlan() {
    if (!classifyItems.length) {
      alert("请先执行一次“开始自动归类”，再生成待办清单。");
      return;
    }
    classifyPlan = buildClassifyPlan(classifyItems);
    renderClassifyPlan();
    $("statusLine").textContent = `已生成分类待办清单 ${classifyPlan.length} 条。仅生成计划，不执行移动。`;
  }

  function csvEscape(v) {
    const s = String(v ?? "");
    if (/[",\r\n]/.test(s)) return `"${s.replace(/"/g, '""')}"`;
    return s;
  }

  function exportClassifyPlanCsv() {
    if (!classifyPlan.length) {
      alert("请先生成分类待办清单，再导出 CSV。");
      return;
    }
    const rows = [["src", "label", "dest_dir"]];
    classifyPlan.forEach((x) => {
      rows.push([x.src || "", x.label || "", x.destDir || ""]);
    });
    const csv = rows.map((r) => r.map(csvEscape).join(",")).join("\r\n");
    const blob = new Blob(["\ufeff", csv], { type: "text/csv;charset=utf-8;" });
    const ts = new Date().toISOString().replace(/[:.]/g, "-");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `classify-plan-${ts}.csv`;
    document.body.appendChild(a);
    a.click();
    setTimeout(() => {
      URL.revokeObjectURL(a.href);
      a.remove();
    }, 0);
    $("statusLine").textContent = `已导出分类待办 CSV：${classifyPlan.length} 条（仅导出，不执行）。`;
    showToast("CSV 导出成功");
  }

  async function applyClassifyPlan() {
    const root = ensureRootOrNotify();
    if (!root) return;
    const items = selectedClassifyPlanItems();
    if (!items.length) return alert("请先勾选要执行的待办项。");
    if (!confirm(`将按计划移动 ${items.length} 个文件（可自动创建目标目录），是否继续？`)) return;
    $("statusLine").textContent = `正在按待办清单移动文件（${items.length}）…`;
    try {
      const data = await postJson("/api/classify/apply-plan", {
        root,
        items,
        create_dirs: true,
      });
      const errN = (data.errors || []).length;
      const skipN = (data.skipped || []).length;
      $("statusLine").textContent = `分类执行完成：成功 ${data.moved || 0}，跳过 ${skipN}，失败 ${errN}。`;
      if (errN || skipN) {
        console.error("分类执行详情", data);
        alert(`执行完成：成功 ${data.moved || 0}，跳过 ${skipN}，失败 ${errN}。详情见控制台。`);
      } else {
        alert(`执行完成：成功移动 ${data.moved || 0} 个文件。`);
      }
      await runClassify();
      await startScan();
    } catch (e) {
      $("statusLine").textContent = `分类执行失败：${e.message || e}`;
      alert(e.message || String(e));
    }
  }

  function formatSize(n) {
    let x = Math.max(0, n);
    const u = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    while (i < u.length - 1 && x >= 1024) {
      x /= 1024;
      i++;
    }
    if (i === 0) return `${n} B`;
    return `${x.toFixed(2)} ${u[i]}`;
  }

  /** 点击按钮后的即时反馈（Toast + 短暂高亮） */
  let toastHideTimer = null;

  function showToast(msg) {
    const el = $("toast");
    if (!el) return;
    el.hidden = false;
    el.textContent = msg;
    el.classList.add("toast--visible");
    clearTimeout(toastHideTimer);
    toastHideTimer = setTimeout(() => {
      el.classList.remove("toast--visible");
      el.hidden = true;
    }, 2000);
  }

  function ackButtonClick(btn, label) {
    if (!btn || btn.disabled) return;
    showToast(`已点击：${label}`);
    btn.classList.remove("btn--ack");
    void btn.offsetWidth;
    btn.classList.add("btn--ack");
    setTimeout(() => btn.classList.remove("btn--ack"), 500);
  }

  function wireButton(id, label, fn) {
    const el = $(id);
    if (!el) return;
    el.addEventListener("click", () => {
      if (el.disabled) return;
      ackButtonClick(el, label);
      showFloatingProgress(false);
      const out = fn();
      if (out && typeof out.then === "function") {
        out.catch((e) => console.error(e));
      }
    });
  }

  function selectedExtensions() {
    const boxes = document.querySelectorAll("#extChecks input:checked");
    return Array.from(boxes).map((el) => el.value);
  }

  async function pickFolder() {
    $("statusLine").textContent = "正在打开本机文件夹选择窗口…";
    try {
      const r = await fetch("/api/pick-folder", { method: "POST" });
      let data;
      try {
        data = await r.json();
      } catch {
        $("statusLine").textContent = "服务器返回异常，请检查控制台。";
        return;
      }
      if (!r.ok) {
        const detail =
          typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail || "");
        $("statusLine").textContent = `选择文件夹失败：${detail}`;
        alert(detail || "选择文件夹失败");
        return;
      }
      if (data.cancelled) {
        $("statusLine").textContent = "已取消选择文件夹。";
        return;
      }
      $("scanRoot").value = data.path || "";
      $("statusLine").textContent = `已选择：${data.path}`;
    } catch (e) {
      $("statusLine").textContent = `请求失败：${e.message || e}`;
      console.error(e);
    }
  }

  function currentRoot() {
    return $("scanRoot").value.trim().replace(/^[\"']|[\"']$/g, "");
  }

  function ensureRootOrNotify() {
    const r = currentRoot();
    if (!r) {
      $("statusLine").textContent = "请先填写或选择根目录路径。";
      return "";
    }
    return r;
  }

  async function loadDefaultExtensions() {
    try {
      const r = await fetch("/api/default-extensions");
      const data = await r.json();
      const grid = $("extChecks");
      grid.innerHTML = "";
      (data.extensions || []).forEach((ext) => {
        const lab = document.createElement("label");
        lab.innerHTML = `<input type="checkbox" value="${ext}" checked /> ${ext}`;
        grid.appendChild(lab);
      });
    } catch {
      $("extChecks").textContent = "无法加载扩展名列表";
    }
  }

  function stopStream() {
    if (scanAbort) {
      scanAbort.abort();
      scanAbort = null;
    }
    setScanning(false);
  }

  function handleScanEvent(msg) {
    if (msg.event === "progress") {
      updateEtaLine(
        msg.phase,
        msg.processed,
        msg.total,
        msg.processed_bytes ?? 0,
        msg.total_bytes ?? null
      );
    } else if (msg.event === "result") {
      emptyDirs = msg.empty_dirs || [];
      dupGroups = msg.dup_groups || [];
      renderEmptyList();
      renderDupGroups();
      $("statusLine").textContent = `完成：空文件夹 ${emptyDirs.length} 个；重复组 ${dupGroups.length}。`;
      $("progressFill").style.width = "100%";
    } else if (msg.event === "error") {
      $("statusLine").textContent = `错误：${msg.message}`;
      console.error(msg.trace);
      alert(`扫描失败：${msg.message}`);
    }
  }

  async function startScan() {
    const root = $("scanRoot").value.trim();
    if (!root) {
      $("statusLine").textContent = "请填写根目录路径。";
      return;
    }
    stopStream();
    scanRoot = root
      .replace(/^["']|["']$/g, "")
      .trim()
      .replace(/[/\\]+$/, "");
    emptyDirs = [];
    dupGroups = [];
    renderEmptyList();
    renderDupGroups();
    $("progressFill").style.width = "0%";
    phaseKey = "";
    $("statusLine").textContent = "正在连接…";
    setScanning(true);

    const exts = selectedExtensions();
    const allSelected =
      document.querySelectorAll("#extChecks input").length === exts.length;
    const extParam = allSelected || exts.length === 0 ? "" : exts.join(",");

    const url =
      `/api/scan/stream?root=${encodeURIComponent(scanRoot)}` +
      (extParam ? `&extensions=${encodeURIComponent(extParam)}` : "");

    scanAbort = new AbortController();

    try {
      const res = await fetch(url, {
        signal: scanAbort.signal,
        cache: "no-store",
        headers: { Accept: "text/event-stream" },
      });
      if (!res.ok) {
        let detail = res.statusText;
        try {
          const j = await res.json();
          if (j.detail) detail = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail);
        } catch {
          /* ignore */
        }
        $("statusLine").textContent = `请求失败：${detail}`;
        alert(`无法开始扫描：${detail}`);
        return;
      }
      if (!res.body) {
        $("statusLine").textContent = "浏览器不支持流式响应。";
        return;
      }
      const reader = res.body.getReader();
      const dec = new TextDecoder();
      let buffer = "";
      outer: for (;;) {
        const { done, value } = await reader.read();
        if (value) {
          buffer += dec.decode(value, { stream: !done });
        }
        if (done) {
          buffer += dec.decode();
        }
        buffer = buffer.replace(/\r\n/g, "\n");
        let sep;
        while ((sep = buffer.indexOf("\n\n")) !== -1) {
          const rawEvent = buffer.slice(0, sep);
          buffer = buffer.slice(sep + 2);
          for (const line of rawEvent.split("\n")) {
            if (line.startsWith("data: ")) {
              const payload = line.slice(6).trimStart();
              try {
                const msg = JSON.parse(payload);
                handleScanEvent(msg);
                if (msg.event === "end") break outer;
              } catch {
                /* 忽略非 JSON */
              }
            }
          }
        }
        if (done) break;
      }
      try {
        await reader.cancel();
      } catch {
        /* ignore */
      }
    } catch (e) {
      if (e.name === "AbortError") {
        $("statusLine").textContent = "已停止扫描。";
      } else {
        $("statusLine").textContent = `连接失败：${e.message || String(e)}`;
        console.error(e);
      }
    } finally {
      scanAbort = null;
      setScanning(false);
    }
  }

  function emptySelectionIndices() {
    return Array.from($("emptyList").querySelectorAll("input:checked")).map((el) =>
      Number(el.dataset.i)
    );
  }

  async function deleteEmpty() {
    const idx = emptySelectionIndices();
    if (!idx.length) {
      alert("请先勾选要删除的空文件夹。");
      return;
    }
    const paths = idx.map((i) => emptyDirs[i]);
    if (!confirm(`将永久删除 ${paths.length} 个空文件夹，是否继续？`)) return;
    try {
      const data = await postJson("/api/delete/empty-dirs", { root: scanRoot, paths });
      if (data.errors?.length) {
        alert(`删除完成：成功 ${data.removed}，失败 ${data.errors.length}\n${data.errors.slice(0, 8).join("\n")}`);
      } else {
        alert(`已删除 ${data.removed} 个空文件夹。`);
      }
      $("statusLine").textContent = `空文件夹删除完成：成功 ${data.removed}，失败 ${(data.errors || []).length}。`;
      startScan();
    } catch (e) {
      $("statusLine").textContent = `删除空文件夹失败：${e.message || e}`;
      alert(e.message || String(e));
    }
  }

  function collectDupDeletes() {
    const toDelete = [];
    for (let gi = 0; gi < dupGroups.length; gi++) {
      const g = dupGroups[gi];
      const groupEl = $("dupGroups").children[gi];
      if (!groupEl) continue;
      const keep = new Set();
      groupEl.querySelectorAll(".dup-keep:checked").forEach((el) => {
        keep.add(decodeURIComponent(el.value));
      });
      if (keep.size === 0) continue;
      g.paths.forEach((p) => {
        if (!keep.has(p)) toDelete.push(p);
      });
    }
    return toDelete;
  }

  async function deleteDup() {
    if (!dupGroups.length) {
      alert("没有重复组。");
      return;
    }
    for (let gi = 0; gi < dupGroups.length; gi++) {
      const groupEl = $("dupGroups").children[gi];
      if (!groupEl) continue;
      const n = groupEl.querySelectorAll(".dup-keep:checked").length;
      if (n === 0) {
        alert(`第 ${gi + 1} 组未勾选任何要保留的文件，请至少保留一个。`);
        return;
      }
    }
    const toDelete = collectDupDeletes();
    if (!toDelete.length) {
      $("statusLine").textContent = "没有需要删除的文件（当前全部为保留）。";
      return;
    }
    if (!confirm(`将删除 ${toDelete.length} 个重复文件，是否继续？`)) return;
    $("statusLine").textContent = `正在删除重复文件（${toDelete.length}）…`;
    try {
      const data = await postJson("/api/delete/files", { root: scanRoot, paths: toDelete });
      if (data.errors?.length) {
        alert(`删除完成：成功 ${data.removed}，失败 ${data.errors.length}\n${data.errors.slice(0, 8).join("\n")}`);
      } else {
        alert(`已删除 ${data.removed} 个文件。`);
      }
      $("statusLine").textContent = `重复文件删除完成：成功 ${data.removed}，失败 ${(data.errors || []).length}。`;
      startScan();
    } catch (e) {
      $("statusLine").textContent = `删除重复文件失败：${e.message || e}`;
      alert(e.message || String(e));
    }
  }

  async function runLarge() {
    const root = ensureRootOrNotify();
    if (!root) return;
    $("statusLine").textContent = "正在分析大文件（目录很大时可能需较长时间，请稍候）…";
    $("progressFill").style.width = "0%";
    showFloatingProgress(true);
    try {
      const data = await postJson("/api/analyze/large-files", {
        root,
        top_n: Number($("topLarge").value) || 200,
      });
      renderSimpleFileList("largeList", data.items || [], false, {
        withThumb: true,
        enableOpenFolder: true,
      });
      $("statusLine").textContent = `大文件分析完成：${(data.items || []).length} 条。`;
    } catch (e) {
      $("statusLine").textContent = `大文件分析失败：${e.message}`;
      alert(e.message);
    }
  }

  async function runRecent() {
    const root = ensureRootOrNotify();
    if (!root) return;
    $("statusLine").textContent = "正在分析最近修改的文件（请稍候）…";
    $("progressFill").style.width = "0%";
    showFloatingProgress(true);
    try {
      const data = await postJson("/api/analyze/recent-files", {
        root,
        top_n: Number($("topTime").value) || 200,
      });
      renderSimpleFileList("recentList", data.items || [], true, {
        withThumb: true,
      });
      $("statusLine").textContent = `最近文件分析完成：${(data.items || []).length} 条。`;
    } catch (e) {
      $("statusLine").textContent = `最近文件分析失败：${e.message}`;
      alert(e.message);
    }
  }

  async function runUnused() {
    const root = ensureRootOrNotify();
    if (!root) return;
    $("statusLine").textContent = "正在分析长期未访问文件（请稍候）…";
    $("progressFill").style.width = "0%";
    showFloatingProgress(true);
    try {
      const data = await postJson("/api/analyze/unused-files", {
        root,
        top_n: Number($("topTime").value) || 200,
      });
      renderSimpleFileList("unusedList", data.items || [], true, {
        withThumb: true,
      });
      $("statusLine").textContent = `未使用文件分析完成：${(data.items || []).length} 条。`;
    } catch (e) {
      $("statusLine").textContent = `未使用文件分析失败：${e.message}`;
      alert(e.message);
    }
  }

  async function runJunk() {
    const root = ensureRootOrNotify();
    if (!root) return;
    $("statusLine").textContent = "正在扫描垃圾文件（若勾选浏览器缓存可能较慢）…";
    $("progressFill").style.width = "0%";
    showFloatingProgress(true);
    try {
      const data = await postJson("/api/analyze/junk-files", {
        root,
        include_browser_cache: $("chkBrowserCache").checked,
      });
      junkItems = data.items || [];
      renderJunk();
      $("statusLine").textContent = `垃圾文件扫描完成：${junkItems.length} 条。`;
    } catch (e) {
      $("statusLine").textContent = `垃圾扫描失败：${e.message}`;
      alert(e.message);
    }
  }

  async function deleteJunk() {
    const sel = Array.from($("junkList").querySelectorAll("input:checked")).map(
      (el) => junkItems[Number(el.dataset.j)]?.path
    ).filter(Boolean);
    if (!sel.length) return alert("请先勾选要删除的垃圾文件。");
    if (!confirm(`将删除 ${sel.length} 个文件，是否继续？`)) return;
    try {
      const data = await postJson("/api/delete/files", { root: currentRoot(), paths: sel });
      alert(`删除完成：成功 ${data.removed}，失败 ${(data.errors || []).length}`);
      await runJunk();
    } catch (e) {
      alert(e.message);
    }
  }

  async function runClip() {
    const root = ensureRootOrNotify();
    if (!root) return;
    scanRoot = root
      .replace(/^["']|["']$/g, "")
      .trim()
      .replace(/[/\\]+$/, "");
    $("statusLine").textContent = "正在分析相似图片（感知哈希）…";
    $("btnClip").disabled = true;
    $("btnClipContinue").disabled = true;
    try {
      const data = await postJson("/api/analyze/clip-similar", {
        root,
        threshold: Number($("clipThr").value) || 0.88,
        max_files: Number($("clipMax").value) || 120,
        batch_size: Number($("clipBatch").value) || 8,
      });
      lastClipInputPaths = data.input_paths || [];
      applyClipResult(data, { continued: false });
    } catch (e) {
      $("statusLine").textContent = `相似图分析失败：${e.message}`;
      alert(e.message);
    } finally {
      $("btnClip").disabled = false;
      $("btnClipContinue").disabled = false;
    }
  }

  async function runClipContinue() {
    const root = ensureRootOrNotify();
    if (!root) return;
    if (!lastClipInputPaths.length) {
      alert("请先点击「分析相似图片」完成至少一轮，再使用「继续查找」。");
      return;
    }
    const seeds = collectClipSeedPathsFromUI();
    if (!seeds.length) {
      alert("请在各相似组中勾选要保留的图片（可多选），它们会作为种子与其余未进入上一轮候选的图片合并后再分析。");
      return;
    }
    scanRoot = root
      .replace(/^["']|["']$/g, "")
      .trim()
      .replace(/[/\\]+$/, "");
    $("statusLine").textContent = "继续查找相似图片（感知哈希）…";
    $("btnClip").disabled = true;
    $("btnClipContinue").disabled = true;
    try {
      const data = await postJson("/api/analyze/clip-similar", {
        root,
        threshold: Number($("clipThr").value) || 0.88,
        max_files: Number($("clipMax").value) || 120,
        batch_size: Number($("clipBatch").value) || 8,
        continue_mode: true,
        previous_input_paths: lastClipInputPaths,
        seed_paths: seeds,
      });
      lastClipInputPaths = data.input_paths || [];
      applyClipResult(data, { continued: true });
    } catch (e) {
      $("statusLine").textContent = `继续查找失败：${e.message}`;
      alert(e.message);
    } finally {
      $("btnClip").disabled = false;
      $("btnClipContinue").disabled = false;
    }
  }

  async function deleteClip() {
    if (!clipGroups.length) return alert("暂无相似组。");
    const toDelete = [];
    for (let gi = 0; gi < clipGroups.length; gi++) {
      const groupEl = $("clipGroups").children[gi];
      if (!groupEl) continue;
      const keep = new Set();
      groupEl.querySelectorAll(".clip-keep:checked").forEach((el) => {
        keep.add(decodeURIComponent(el.value));
      });
      if (keep.size === 0) return alert(`第 ${gi + 1} 组至少保留一个文件。`);
      clipGroups[gi].forEach((p) => {
        if (!keep.has(p)) toDelete.push(p);
      });
    }
    if (!toDelete.length) return alert("没有可删除文件。");
    if (!confirm(`将删除 ${toDelete.length} 个相似文件，是否继续？`)) return;
    try {
      const data = await postJson("/api/delete/files", { root: currentRoot(), paths: toDelete });
      alert(`删除完成：成功 ${data.removed}，失败 ${(data.errors || []).length}`);
      await runClip();
      await startScan();
    } catch (e) {
      alert(e.message);
    }
  }

  async function runClassify() {
    const root = ensureRootOrNotify();
    if (!root) return;
    $("statusLine").textContent = "自动归类进行中（可能较慢）…";
    try {
      const data = await postJson("/api/analyze/classify", {
        root,
        limit: Number($("clsLimit").value) || 120,
        run_ocr_for_image: $("clsOcr").checked,
        include_clip_embedding: $("clsEmbed").checked,
      });
      const items = data.items || [];
      classifyItems = items;
      renderClassifyResults(items);
      classifyPlan = [];
      renderClassifyPlan();
      const errN = (data.errors || []).length;
      $("statusLine").textContent = `自动归类完成：成功 ${items.length} / 扫描 ${data.scanned || 0}，失败 ${errN}。说明：当前仅给出建议，不会自动创建或移动文件夹。`;
      if (errN) {
        console.error("分类失败明细", data.errors);
        alert(`自动归类有 ${errN} 条失败，详情已输出到浏览器控制台。`);
      }
    } catch (e) {
      $("statusLine").textContent = `自动归类失败：${e.message}`;
      alert(e.message);
    }
  }

  wireButton("btnScan", "开始扫描", () => startScan());
  wireButton("btnStop", "停止监听", () => stopStream());
  wireButton("btnPickFolder", "选择文件夹…", () => pickFolder());
  wireButton("btnEmptyAll", "全选空文件夹", () => {
    $("emptyList").querySelectorAll("input").forEach((el) => {
      el.checked = true;
    });
    $("statusLine").textContent = "已全选当前空文件夹列表。";
  });
  wireButton("btnEmptyNone", "取消全选空文件夹", () => {
    $("emptyList").querySelectorAll("input").forEach((el) => {
      el.checked = false;
    });
    $("statusLine").textContent = "已取消全选空文件夹。";
  });
  wireButton("btnDelEmpty", "删除所选空文件夹…", () => deleteEmpty());
  wireButton("btnDelDup", "删除重复文件…", () => deleteDup());
  wireButton("btnLarge", "分析大文件", () => runLarge());
  wireButton("btnRecent", "分析最近文件", () => runRecent());
  wireButton("btnUnused", "分析未使用文件", () => runUnused());
  wireButton("btnJunk", "扫描垃圾文件", () => runJunk());
  wireButton("btnDelJunk", "删除勾选垃圾文件", () => deleteJunk());
  wireButton("btnClip", "分析相似图片（感知哈希）", () => runClip());
  wireButton("btnClipContinue", "继续查找", () => runClipContinue());
  wireButton("btnClipKeepAll", "全选保留", () => {
    $("clipGroups").querySelectorAll(".clip-keep").forEach((el) => {
      el.checked = true;
    });
    $("statusLine").textContent = "已全选相似图中的保留项。";
  });
  wireButton("btnClipKeepNone", "取消全选保留", () => {
    $("clipGroups").querySelectorAll(".clip-keep").forEach((el) => {
      el.checked = false;
    });
    $("statusLine").textContent = "已取消全选相似图中的保留项。";
  });
  wireButton("btnDelClip", "删除未保留相似图", () => deleteClip());
  wireButton("btnClassify", "开始自动归类", () => runClassify());
  wireButton("btnClassifyPlan", "生成分类待办清单", () => genClassifyPlan());
  wireButton("btnClassifyExport", "导出待办 CSV（不执行）", () => exportClassifyPlanCsv());
  wireButton("btnClassifyApply", "执行勾选待办（移动）", () => applyClassifyPlan());

  loadDefaultExtensions();
  const statusObserverTarget = $("statusLine");
  if (statusObserverTarget) {
    const obs = new MutationObserver(() => {
      syncFloatingProgress();
    });
    obs.observe(statusObserverTarget, { childList: true, subtree: true, characterData: true });
  }
})();
