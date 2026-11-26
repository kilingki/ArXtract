(() => {
  const articleEl = document.getElementById("paper-article");
  const bodyEl = document.body;
  const paperId = bodyEl.dataset.paperId || "";
  const versionId = bodyEl.dataset.versionId || "";
  const mode = bodyEl.dataset.mode || "interactive";

  const versionSwitcher = document.getElementById("version-switcher");
  if (versionSwitcher && paperId) {
    versionSwitcher.addEventListener("change", () => {
      const nextVer = versionSwitcher.value;
      if (nextVer) {
        window.location.href = `/papers/${encodeURIComponent(paperId)}?version=${encodeURIComponent(nextVer)}`;
      }
    });
  }

  function renderMath(target) {
    if (!target || typeof window.renderMathInElement !== "function") {
      return;
    }
    window.renderMathInElement(target, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
      strict: false,
    });
  }

  renderMath(articleEl);
  window.__arxtractMathReady = true;

  function revealNode(el) {
    let cur = el;
    while (cur && cur !== articleEl) {
      if (cur.tagName === "DETAILS") {
        cur.open = true;
      }
      cur = cur.parentElement;
    }
  }

  // ---- Tree Depth & Citation ID Toolbar ----
  const collapseAllBtn = document.getElementById("tree-collapse-all");
  const expandSubBtn = document.getElementById("tree-expand-sub");
  const expandAllBtn = document.getElementById("tree-expand-all");
  const toggleLocIdsBtn = document.getElementById("toggle-loc-ids");
  const depthBtns = [collapseAllBtn, expandSubBtn, expandAllBtn].filter(Boolean);

  function setActiveDepthBtn(activeBtn) {
    for (const btn of depthBtns) {
      btn.classList.toggle("active", btn === activeBtn);
    }
  }

  if (collapseAllBtn && articleEl) {
    collapseAllBtn.addEventListener("click", () => {
      for (const d of articleEl.querySelectorAll("details.tree-node")) d.open = false;
      setActiveDepthBtn(collapseAllBtn);
    });
  }
  if (expandSubBtn && articleEl) {
    expandSubBtn.addEventListener("click", () => {
      for (const d of articleEl.querySelectorAll("details.tree-meta, details.tree-sub")) d.open = false;
      for (const d of articleEl.querySelectorAll("details.tree-unit")) d.open = true;
      setActiveDepthBtn(expandSubBtn);
    });
  }
  if (expandAllBtn && articleEl) {
    expandAllBtn.addEventListener("click", () => {
      for (const d of articleEl.querySelectorAll("details.tree-node")) d.open = true;
      setActiveDepthBtn(expandAllBtn);
    });
  }
  if (toggleLocIdsBtn && articleEl) {
    toggleLocIdsBtn.addEventListener("click", () => {
      const shown = articleEl.classList.toggle("show-loc-ids");
      toggleLocIdsBtn.classList.toggle("active", shown);
      toggleLocIdsBtn.setAttribute("aria-pressed", shown ? "true" : "false");
    });
  }

  // ---- TOC Drawer ----
  const tocToggle = document.getElementById("toc-toggle");
  const tocClose = document.getElementById("toc-close");
  const tocDrawer = document.getElementById("toc-drawer");
  const tocBackdrop = document.getElementById("toc-backdrop");

  function openToc() {
    if (!tocDrawer) return;
    tocDrawer.hidden = false;
    if (tocBackdrop) tocBackdrop.hidden = false;
    if (tocToggle) tocToggle.setAttribute("aria-expanded", "true");
    if (tocClose) tocClose.focus();
  }

  function closeToc() {
    if (!tocDrawer) return;
    tocDrawer.hidden = true;
    if (tocBackdrop) tocBackdrop.hidden = true;
    if (tocToggle) {
      tocToggle.setAttribute("aria-expanded", "false");
    }
  }

  if (tocToggle) {
    tocToggle.addEventListener("click", () => {
      if (tocDrawer && tocDrawer.hidden) openToc();
      else closeToc();
    });
  }
  if (tocClose) tocClose.addEventListener("click", closeToc);
  if (tocBackdrop) tocBackdrop.addEventListener("click", closeToc);
  if (tocDrawer) {
    tocDrawer.addEventListener("click", (ev) => {
      const link = ev.target && ev.target.closest("a");
      if (!link) return;
      const href = link.getAttribute("href") || "";
      if (href.startsWith("#")) {
        const target = document.getElementById(href.slice(1));
        if (target) {
          ev.preventDefault();
          revealNode(target);
          if (target.tagName === "DETAILS") {
            target.open = true;
          }
          closeToc();
          target.scrollIntoView({ behavior: "smooth", block: "start" });
          return;
        }
      }
      closeToc();
    });
  }

  // ---- In-page Search ----
  const searchToggle = document.getElementById("search-toggle");
  const searchPanel = document.getElementById("search-panel");
  const searchInput = document.getElementById("reader-search");
  const searchPrev = document.getElementById("search-prev");
  const searchNext = document.getElementById("search-next");
  const searchStatus = document.getElementById("search-status");

  let searchHits = [];
  let hitIndex = -1;

  function clearHighlights() {
    if (!articleEl) return;
    const marks = articleEl.querySelectorAll("mark.search-hit");
    for (const mark of marks) {
      const parent = mark.parentNode;
      if (!parent) continue;
      parent.replaceChild(document.createTextNode(mark.textContent || ""), mark);
      parent.normalize();
    }
    searchHits = [];
    hitIndex = -1;
    if (searchStatus) searchStatus.textContent = "";
  }

  function activateHit(idx) {
    if (!searchHits.length) return;
    for (const m of searchHits) m.classList.remove("search-hit-active");
    hitIndex = ((idx % searchHits.length) + searchHits.length) % searchHits.length;
    const active = searchHits[hitIndex];
    revealNode(active);
    active.classList.add("search-hit-active");
    active.scrollIntoView({ behavior: "smooth", block: "center" });
    if (searchStatus) searchStatus.textContent = `${hitIndex + 1} / ${searchHits.length}`;
  }

  function runSearch() {
    clearHighlights();
    if (!articleEl || !searchInput) return;
    const query = searchInput.value.trim();
    if (query.length < 2) {
      if (query.length === 1 && searchStatus) searchStatus.textContent = "2자 이상 입력";
      return;
    }

    const qLower = query.toLowerCase();
    const walker = document.createTreeWalker(articleEl, NodeFilter.SHOW_TEXT, {
      acceptNode(node) {
        if (!node.nodeValue || !node.nodeValue.trim()) return NodeFilter.FILTER_REJECT;
        const parent = node.parentElement;
        if (!parent) return NodeFilter.FILTER_REJECT;
        if (parent.closest(".katex, script, style, button.loc-ref")) {
          return NodeFilter.FILTER_REJECT;
        }
        return node.nodeValue.toLowerCase().includes(qLower)
          ? NodeFilter.FILTER_ACCEPT
          : NodeFilter.FILTER_REJECT;
      },
    });

    const nodes = [];
    let current;
    while ((current = walker.nextNode())) {
      nodes.push(current);
    }

    for (const textNode of nodes) {
      const text = textNode.nodeValue || "";
      const lower = text.toLowerCase();
      let pos = 0;
      const frag = document.createDocumentFragment();
      while (true) {
        const found = lower.indexOf(qLower, pos);
        if (found === -1) break;
        if (found > pos) {
          frag.appendChild(document.createTextNode(text.slice(pos, found)));
        }
        const mark = document.createElement("mark");
        mark.className = "search-hit";
        mark.textContent = text.slice(found, found + query.length);
        frag.appendChild(mark);
        searchHits.push(mark);
        pos = found + query.length;
      }
      if (pos < text.length) {
        frag.appendChild(document.createTextNode(text.slice(pos)));
      }
      if (textNode.parentNode) {
        textNode.parentNode.replaceChild(frag, textNode);
      }
    }

    if (searchHits.length) {
      activateHit(0);
    } else if (searchStatus) {
      searchStatus.textContent = "일치 항목 없음";
    }
  }

  if (searchToggle && searchPanel) {
    searchToggle.addEventListener("click", () => {
      const willOpen = searchPanel.hidden;
      searchPanel.hidden = !willOpen;
      searchToggle.setAttribute("aria-expanded", willOpen ? "true" : "false");
      if (willOpen && searchInput) {
        searchInput.focus();
      } else {
        clearHighlights();
      }
    });
  }
  if (searchInput) {
    searchInput.addEventListener("input", runSearch);
    searchInput.addEventListener("keydown", (ev) => {
      if (ev.key === "Enter" && searchHits.length) {
        ev.preventDefault();
        activateHit(ev.shiftKey ? hitIndex - 1 : hitIndex + 1);
      }
    });
  }
  if (searchPrev) searchPrev.addEventListener("click", () => activateHit(hitIndex - 1));
  if (searchNext) searchNext.addEventListener("click", () => activateHit(hitIndex + 1));

  // ---- [loc_id] Source Bottom Sheet ----
  const sourceSheet = document.getElementById("source-sheet");
  const sourceBackdrop = document.getElementById("source-backdrop");
  const sourceClose = document.getElementById("source-close");
  const sourceTitle = document.getElementById("source-sheet-title");
  const sourcePath = document.getElementById("source-sheet-path");
  const sourceBody = document.getElementById("source-sheet-body");

  let lastTriggerBtn = null;
  let offlineSources = null;
  const offlineEl = document.getElementById("arxtract-offline-sources");
  if (offlineEl) {
    try {
      offlineSources = JSON.parse(offlineEl.textContent || "{}");
    } catch (_err) {
      offlineSources = {};
    }
  }

  function closeSourceSheet() {
    if (!sourceSheet) return;
    sourceSheet.hidden = true;
    if (sourceBackdrop) sourceBackdrop.hidden = true;
    if (lastTriggerBtn && typeof lastTriggerBtn.focus === "function") {
      lastTriggerBtn.focus();
    }
    lastTriggerBtn = null;
  }

  function renderSourcePayload(locId, payload) {
    if (!sourceTitle || !sourcePath || !sourceBody) return;
    sourcePath.textContent = payload.section_path || "";
    sourceTitle.textContent = `원문 출처 · ${locId}`;
    sourceBody.textContent = "";

    const badge = document.createElement("span");
    badge.className = "source-kind";
    const kindLabels = {
      paragraph: payload.block_type || "paragraph",
      equation: payload.number ? `Equation (${payload.number})` : "Equation",
      figure: payload.label || "Figure",
      table: payload.label || "Table",
      section: "Section",
    };
    badge.textContent = kindLabels[payload.kind] || payload.kind || "Source";
    sourceBody.appendChild(badge);

    if (payload.kind === "equation") {
      const mathEl = document.createElement("div");
      mathEl.className = "math-display";
      mathEl.textContent = `$$${payload.latex || ""}$$`;
      sourceBody.appendChild(mathEl);
    } else if (payload.kind === "table") {
      if (payload.caption) {
        const cap = document.createElement("p");
        cap.textContent = payload.caption;
        sourceBody.appendChild(cap);
      }
      if (payload.markdown_table) {
        const pre = document.createElement("pre");
        pre.textContent = payload.markdown_table;
        sourceBody.appendChild(pre);
      }
    } else if (payload.kind === "figure") {
      const cap = document.createElement("p");
      cap.textContent = payload.caption || "(캡션 없음)";
      sourceBody.appendChild(cap);
    } else {
      const p = document.createElement("p");
      p.textContent = payload.text || "(원문 텍스트 없음)";
      sourceBody.appendChild(p);
    }
    renderMath(sourceBody);
  }

  async function openSourceLoc(locId, triggerBtn) {
    if (!sourceSheet || !sourceBody || !sourceTitle || !sourcePath) return;
    lastTriggerBtn = triggerBtn;
    sourcePath.textContent = "";
    sourceTitle.textContent = `원문 출처 · ${locId}`;
    sourceBody.textContent = "원문을 불러오는 중...";
    sourceSheet.hidden = false;
    if (sourceBackdrop) sourceBackdrop.hidden = false;
    if (sourceClose) sourceClose.focus();

    if (mode === "offline") {
      const payload = offlineSources && offlineSources[locId];
      if (payload) {
        renderSourcePayload(locId, payload);
      } else {
        sourceBody.textContent = "오프라인 파일에 해당 원문 정보가 포함되지 않았습니다.";
      }
      return;
    }

    try {
      const vq = versionId ? `?version=${encodeURIComponent(versionId)}` : "";
      const url = `/api/papers/${encodeURIComponent(paperId)}/source/${encodeURIComponent(locId)}${vq}`;
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const payload = await res.json();
      renderSourcePayload(locId, payload);
    } catch (err) {
      sourceBody.textContent = `원문을 불러오지 못했습니다 (${err.message}).`;
    }
  }

  if (articleEl) {
    articleEl.addEventListener("click", (ev) => {
      const btn = ev.target && ev.target.closest("button.loc-ref");
      if (!btn) return;
      ev.preventDefault();
      ev.stopPropagation();
      const locId = btn.getAttribute("data-loc");
      if (locId) {
        openSourceLoc(locId, btn);
      }
    });
  }

  if (sourceClose) sourceClose.addEventListener("click", closeSourceSheet);
  if (sourceBackdrop) sourceBackdrop.addEventListener("click", closeSourceSheet);

  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (sourceSheet && !sourceSheet.hidden) closeSourceSheet();
      if (tocDrawer && !tocDrawer.hidden) closeToc();
    }
  });
})();
