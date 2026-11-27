(() => {
  const listEl = document.getElementById("papers-list");
  const statusEl = document.getElementById("library-status");
  const filterEl = document.getElementById("paper-filter");
  const refreshBtn = document.getElementById("refresh");

  const tabButtons = [...document.querySelectorAll("[data-tab]")];
  const tabPanels = [...document.querySelectorAll("[data-tab-panel]")];

  const searchForm = document.getElementById("search-form");
  const searchQueryInput = document.getElementById("search-query-input");
  const searchSubmitBtn = document.getElementById("search-submit");
  const searchSortSelect = document.getElementById("search-sort");
  const searchUseLlmInput = document.getElementById("search-use-llm");
  const searchFeedbackEl = document.getElementById("search-feedback");
  const searchQueryMetaEl = document.getElementById("search-query-meta");
  const searchEffectiveQueryEl = document.getElementById("search-effective-query");
  const searchEditQueryBtn = document.getElementById("search-edit-query-btn");
  const searchResultsWrap = document.getElementById("search-results-wrap");
  const searchResultsCountEl = document.getElementById("search-results-count");
  const searchClearBtn = document.getElementById("search-clear-btn");
  const searchResultsListEl = document.getElementById("search-results-list");

  const analyzeForm = document.getElementById("analyze-form");
  const arxivUrlInput = document.getElementById("arxiv-url-input");
  const analyzeSubmitBtn = document.getElementById("analyze-submit");
  const newVersionInput = document.getElementById("analyze-new-version");
  const labelInput = document.getElementById("analyze-label");
  const forceInput = document.getElementById("analyze-force");
  const feedbackEl = document.getElementById("analyze-feedback");
  const jobsSection = document.getElementById("jobs-section");
  const jobsCountEl = document.getElementById("jobs-active-count");
  const jobsClearBtn = document.getElementById("jobs-clear-btn");
  const jobsListEl = document.getElementById("jobs-list");

  const STAGE_LABELS = [
    ["parse", "파싱"],
    ["extract", "추출"],
    ["integrate", "통합"],
    ["plan", "설계"],
    ["write", "집필"],
    ["review", "리뷰"],
  ];

  let allPapers = [];
  let allJobs = [];
  let activeJobIds = new Set();
  let pollTimer = null;

  let searchResults = [];
  let searchRequestSeq = 0;
  let searchEffectiveQuery = "";
  let htmlCheckPending = false;
  const htmlStatusMap = new Map();

  function setStatusLine(el, text, kind) {
    if (!el) return;
    el.textContent = text || "";
    el.className = kind ? `status-line status-${kind}` : "status-line";
  }

  function setFeedback(text, kind) {
    setStatusLine(feedbackEl, text, kind);
  }

  function setSearchFeedback(text, kind) {
    setStatusLine(searchFeedbackEl, text, kind);
  }

  function activateTab(tabName) {
    for (const btn of tabButtons) {
      const active = btn.dataset.tab === tabName;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const panel of tabPanels) {
      panel.hidden = panel.dataset.tabPanel !== tabName;
    }
  }

  function jobStatusBadge(status) {
    if (status === "running") return { text: "분석 중", cls: "badge-running" };
    if (status === "queued") return { text: "대기 중", cls: "badge-queued" };
    if (status === "completed") return { text: "완료", cls: "badge-pass" };
    if (status === "failed") return { text: "실패", cls: "badge-fail" };
    if (status === "cancelled") return { text: "취소됨", cls: "badge-muted" };
    return { text: status || "-", cls: "badge-muted" };
  }

  function livePaperStatus(paper) {
    const activeJob = allJobs.find(
      (j) => j.paper_id === paper.paper_id && (j.status === "running" || j.status === "queued")
    );
    const savedPaper = allPapers.find((p) => p.paper_id === paper.paper_id && p.readable);
    if (activeJob) {
      return {
        status: activeJob.status,
        versionId: savedPaper ? savedPaper.version_id : paper.saved_version_id,
      };
    }
    if (savedPaper) {
      return { status: "saved", versionId: savedPaper.version_id };
    }
    return {
      status: paper.library_status || "none",
      versionId: paper.saved_version_id || null,
    };
  }

  function htmlStatusBadge(htmlAvailable) {
    if (htmlAvailable === true) {
      return { text: "HTML 가능", cls: "badge-pass" };
    }
    if (htmlAvailable === false) {
      return { text: "HTML 미지원", cls: "badge-fail" };
    }
    if (htmlCheckPending) {
      return { text: "HTML 확인 중...", cls: "badge-muted" };
    }
    return { text: "HTML 미확인", cls: "badge-muted" };
  }

  function formatAuthorsPreview(authors, maxCount) {
    if (!Array.isArray(authors) || !authors.length) return "";
    const preview = authors.slice(0, maxCount).join(", ");
    return authors.length > maxCount ? `${preview} 외 ${authors.length - maxCount}명` : preview;
  }

  async function submitPaperAnalysis(payload, triggerBtn, onFeedback) {
    if (triggerBtn) triggerBtn.disabled = true;
    if (onFeedback) onFeedback("분석 작업을 등록하는 중...", "");
    try {
      const res = await fetch("/api/jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
        body: JSON.stringify(payload),
      });
      const body = await res.json().catch(() => ({}));
      if (res.status === 202 && body.job) {
        const j = body.job;
        if (onFeedback) {
          onFeedback(
            `분석 큐에 등록했습니다 (arXiv:${j.arxiv_id} · ${j.version_id}). 순차 실행되며 진행률이 아래에 표시됩니다.`,
            "ok"
          );
        }
        await loadJobs();
        return j;
      }
      if (res.status === 409) {
        if (onFeedback) {
          onFeedback("이미 대기 중이거나 실행 중인 작업이 있습니다.", "error");
        }
        await loadJobs();
        return null;
      }
      if (onFeedback) {
        onFeedback(body.detail || `요청을 처리하지 못했습니다 (HTTP ${res.status}).`, "error");
      }
      return null;
    } catch (err) {
      if (onFeedback) {
        onFeedback(`분석 요청 실패 (${err.message}).`, "error");
      }
      return null;
    } finally {
      if (triggerBtn) triggerBtn.disabled = false;
    }
  }

  function renderDiscoveryCard(paper) {
    const li = document.createElement("li");
    li.className = "discovery-card";

    const live = livePaperStatus(paper);
    const htmlAvailable = htmlStatusMap.has(paper.arxiv_id)
      ? htmlStatusMap.get(paper.arxiv_id)
      : paper.html_available;

    const metaRow = document.createElement("div");
    metaRow.className = "card-meta-row";

    const arxivPill = document.createElement("span");
    arxivPill.className = "arxiv-pill";
    arxivPill.textContent = `arXiv:${paper.arxiv_id}`;
    metaRow.appendChild(arxivPill);

    if (paper.published) {
      const datePill = document.createElement("span");
      datePill.className = "version-pill";
      datePill.textContent = paper.published;
      metaRow.appendChild(datePill);
    }

    if (paper.primary_category) {
      const catPill = document.createElement("span");
      catPill.className = "review-badge badge-muted";
      catPill.textContent = paper.primary_category;
      metaRow.appendChild(catPill);
    }

    const htmlBadge = htmlStatusBadge(htmlAvailable);
    const htmlBadgeEl = document.createElement("span");
    htmlBadgeEl.className = `review-badge ${htmlBadge.cls}`;
    htmlBadgeEl.textContent = htmlBadge.text;
    metaRow.appendChild(htmlBadgeEl);

    if (live.status === "saved") {
      const savedBadge = document.createElement("span");
      savedBadge.className = "review-badge badge-pass";
      savedBadge.textContent = "저장됨";
      metaRow.appendChild(savedBadge);
    } else if (live.status === "running" || live.status === "queued") {
      const jobBadge = jobStatusBadge(live.status);
      const jobBadgeEl = document.createElement("span");
      jobBadgeEl.className = `review-badge ${jobBadge.cls}`;
      jobBadgeEl.textContent = jobBadge.text;
      metaRow.appendChild(jobBadgeEl);
    }

    li.appendChild(metaRow);

    const title = document.createElement("h3");
    title.className = "paper-card-title";
    title.textContent = paper.title || paper.arxiv_id;
    li.appendChild(title);

    const authorLine = formatAuthorsPreview(paper.authors, 3);
    if (authorLine) {
      const authorsEl = document.createElement("p");
      authorsEl.className = "paper-card-authors";
      authorsEl.textContent = authorLine;
      li.appendChild(authorsEl);
    }

    if (paper.summary) {
      const absEl = document.createElement("p");
      absEl.className = "discovery-abstract";
      absEl.textContent = paper.summary;
      li.appendChild(absEl);

      if (paper.summary.length > 180) {
        const toggleBtn = document.createElement("button");
        toggleBtn.type = "button";
        toggleBtn.className = "abstract-toggle-btn";
        toggleBtn.textContent = "초록 더보기";
        toggleBtn.setAttribute("aria-expanded", "false");
        toggleBtn.addEventListener("click", () => {
          const expanded = absEl.classList.toggle("expanded");
          toggleBtn.textContent = expanded ? "접기" : "초록 더보기";
          toggleBtn.setAttribute("aria-expanded", expanded ? "true" : "false");
        });
        li.appendChild(toggleBtn);
      }
    }

    const actions = document.createElement("div");
    actions.className = "card-actions";

    if (live.status === "saved") {
      const pid = encodeURIComponent(paper.paper_id);
      const vq = live.versionId ? `?version=${encodeURIComponent(live.versionId)}` : "";
      const readLink = document.createElement("a");
      readLink.className = "action-btn primary";
      readLink.href = `/papers/${pid}${vq}`;
      readLink.textContent = "읽기";
      actions.appendChild(readLink);

      if (htmlAvailable === false) {
        const disabledBtn = document.createElement("button");
        disabledBtn.type = "button";
        disabledBtn.className = "btn-html-unsupported";
        disabledBtn.disabled = true;
        disabledBtn.textContent = "HTML 미지원";
        actions.appendChild(disabledBtn);
      } else {
        const reRunBtn = document.createElement("button");
        reRunBtn.type = "button";
        reRunBtn.textContent = "새 버전 분석";
        reRunBtn.addEventListener("click", () =>
          submitPaperAnalysis(
            { arxiv_url: paper.arxiv_id, new_version: true },
            reRunBtn,
            setSearchFeedback
          )
        );
        actions.appendChild(reRunBtn);
      }
    } else if (live.status === "running" || live.status === "queued") {
      const busyBtn = document.createElement("button");
      busyBtn.type = "button";
      busyBtn.disabled = true;
      busyBtn.textContent = live.status === "running" ? "분석 중" : "대기 중";
      actions.appendChild(busyBtn);
    } else if (htmlAvailable === false) {
      const unsupportedBtn = document.createElement("button");
      unsupportedBtn.type = "button";
      unsupportedBtn.className = "btn-html-unsupported";
      unsupportedBtn.disabled = true;
      unsupportedBtn.textContent = "HTML 미지원";
      actions.appendChild(unsupportedBtn);
    } else {
      const analyzeBtn = document.createElement("button");
      analyzeBtn.type = "button";
      analyzeBtn.className = "primary";
      analyzeBtn.textContent = "분석 요청";
      analyzeBtn.addEventListener("click", () =>
        submitPaperAnalysis(
          { arxiv_url: paper.arxiv_id },
          analyzeBtn,
          setSearchFeedback
        )
      );
      actions.appendChild(analyzeBtn);
    }

    const absLink = document.createElement("a");
    absLink.className = "action-btn";
    absLink.href = paper.abs_url;
    absLink.target = "_blank";
    absLink.rel = "noopener noreferrer";
    absLink.textContent = "arXiv 원문";
    actions.appendChild(absLink);

    li.appendChild(actions);
    return li;
  }

  function renderSearchResults() {
    if (!searchResultsWrap || !searchResultsListEl || !searchResultsCountEl) return;

    if (searchQueryMetaEl && searchEffectiveQueryEl) {
      if (searchEffectiveQuery) {
        searchQueryMetaEl.hidden = false;
        searchEffectiveQueryEl.textContent = searchEffectiveQuery;
      } else {
        searchQueryMetaEl.hidden = true;
        searchEffectiveQueryEl.textContent = "";
      }
    }

    if (!searchResults.length) {
      searchResultsWrap.hidden = true;
      searchResultsListEl.textContent = "";
      searchResultsCountEl.textContent = "";
      return;
    }

    searchResultsWrap.hidden = false;
    searchResultsCountEl.textContent = `검색 결과 ${searchResults.length}편`;
    searchResultsListEl.textContent = "";
    for (const paper of searchResults) {
      searchResultsListEl.appendChild(renderDiscoveryCard(paper));
    }
  }

  function clearSearchResults() {
    searchRequestSeq += 1;
    searchResults = [];
    searchEffectiveQuery = "";
    htmlCheckPending = false;
    setSearchFeedback("", "");
    renderSearchResults();
  }

  async function fetchHtmlStatuses(arxivIds, seq) {
    const missing = arxivIds.filter((id) => {
      const val = htmlStatusMap.get(id);
      return val !== true && val !== false;
    });
    if (!missing.length) {
      htmlCheckPending = false;
      renderSearchResults();
      return;
    }

    htmlCheckPending = true;
    renderSearchResults();
    try {
      const res = await fetch("/api/search/html-status", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        cache: "no-store",
        body: JSON.stringify({ arxiv_ids: missing }),
      });
      if (seq !== searchRequestSeq) return;
      if (res.ok) {
        const data = await res.json();
        const statuses = data && typeof data.statuses === "object" ? data.statuses : {};
        for (const [id, avail] of Object.entries(statuses)) {
          if (avail === true || avail === false) {
            htmlStatusMap.set(id, avail);
          }
        }
      }
    } catch (_err) {
      // Non-fatal: card remains actionable with "HTML 미확인".
    } finally {
      if (seq === searchRequestSeq) {
        htmlCheckPending = false;
        renderSearchResults();
      }
    }
  }

  async function runPaperSearch(event) {
    event.preventDefault();
    if (!searchQueryInput || !searchSubmitBtn) return;

    const query = searchQueryInput.value.trim();
    if (!query) {
      setSearchFeedback("검색어 또는 arXiv ID를 입력해 주세요.", "error");
      return;
    }

    const seq = ++searchRequestSeq;
    const sort = searchSortSelect ? searchSortSelect.value : "relevance";
    const useLlm = !searchUseLlmInput || searchUseLlmInput.checked ? "auto" : "off";

    searchSubmitBtn.disabled = true;
    htmlCheckPending = false;
    setSearchFeedback(
      "논문을 검색하는 중... (자연어 AI 변환 시 로컬 모델 로드로 최대 1분 정도 걸릴 수 있습니다)",
      ""
    );

    try {
      const params = new URLSearchParams({
        q: query,
        sort,
        limit: "8",
        use_llm: useLlm,
      });
      const res = await fetch(`/api/search?${params.toString()}`, { cache: "no-store" });
      if (seq !== searchRequestSeq) return;

      const body = await res.json().catch(() => ({}));
      if (!res.ok) {
        searchResults = [];
        searchEffectiveQuery = "";
        renderSearchResults();
        setSearchFeedback(body.detail || `검색하지 못했습니다 (HTTP ${res.status}).`, "error");
        return;
      }

      searchResults = Array.isArray(body.results) ? body.results : [];
      searchEffectiveQuery = body.effective_query || "";
      for (const item of searchResults) {
        if (item.html_available === true || item.html_available === false) {
          htmlStatusMap.set(item.arxiv_id, item.html_available);
        }
      }

      if (!searchResults.length) {
        if (body.llm_skipped_reason === "job_running" && !searchEffectiveQuery) {
          setSearchFeedback(
            "현재 논문 분석 작업이 GPU를 사용 중이라 한국어 자동 변환을 건너뛰었습니다. 영문 키워드로 검색하거나 분석 완료 후 다시 시도해 주세요.",
            "error"
          );
        } else if (body.llm_skipped_reason === "llm_unavailable" && !searchEffectiveQuery) {
          setSearchFeedback(
            "로컬 LLM에 연결할 수 없어 한국어 쿼리를 변환하지 못했습니다. 영문 키워드로 검색해 주세요.",
            "error"
          );
        } else {
          setSearchFeedback("일치하는 arXiv 논문을 찾지 못했습니다. 키워드를 조금 넓혀 보세요.", "");
        }
        renderSearchResults();
        return;
      }

      let msg = `${searchResults.length}편의 논문을 찾았습니다.`;
      if (body.llm_skipped_reason === "job_running") {
        msg += " (분석 작업 실행 중으로 AI 쿼리 변환은 생략됨)";
      } else if (body.llm_skipped_reason === "llm_unavailable") {
        msg += " (로컬 LLM 미연결로 키워드 직접 검색 수행)";
      } else if (body.fallback_used) {
        msg += " (완화된 검색식으로 재조회)";
      }
      setSearchFeedback(msg, "ok");
      renderSearchResults();

      const idsToCheck = searchResults
        .filter((item) => {
          const cached = htmlStatusMap.has(item.arxiv_id)
            ? htmlStatusMap.get(item.arxiv_id)
            : item.html_available;
          return cached !== true && cached !== false;
        })
        .map((item) => item.arxiv_id);
      if (idsToCheck.length) {
        fetchHtmlStatuses(idsToCheck, seq);
      }
    } catch (err) {
      if (seq !== searchRequestSeq) return;
      searchResults = [];
      searchEffectiveQuery = "";
      renderSearchResults();
      setSearchFeedback(`검색 요청 실패 (${err.message}).`, "error");
    } finally {
      if (seq === searchRequestSeq) {
        searchSubmitBtn.disabled = false;
      }
    }
  }

  function renderJobs() {
    if (!jobsSection || !jobsListEl) return;
    const activeOrCompletedKeys = new Set(
      allJobs
        .filter((j) => j.status === "queued" || j.status === "running" || j.status === "completed")
        .map((j) => `${j.paper_id}:${j.version_id}`)
    );
    const visibleJobs = allJobs.filter(
      (j) =>
        !(
          (j.status === "failed" || j.status === "cancelled") &&
          activeOrCompletedKeys.has(`${j.paper_id}:${j.version_id}`)
        )
    );
    if (!visibleJobs.length) {
      jobsSection.hidden = true;
      jobsListEl.textContent = "";
      if (jobsCountEl) jobsCountEl.hidden = true;
      if (jobsClearBtn) jobsClearBtn.hidden = true;
      return;
    }

    jobsSection.hidden = false;
    const activeCount = visibleJobs.filter((j) => j.status === "queued" || j.status === "running").length;
    if (jobsCountEl) {
      if (activeCount > 0) {
        jobsCountEl.hidden = false;
        jobsCountEl.textContent = `진행·대기 ${activeCount}건`;
      } else {
        jobsCountEl.hidden = true;
      }
    }
    if (jobsClearBtn) {
      jobsClearBtn.hidden = !visibleJobs.some(
        (j) => j.status !== "queued" && j.status !== "running"
      );
    }

    const activePaperIds = new Set(
      visibleJobs.filter((j) => j.status === "queued" || j.status === "running").map((j) => j.paper_id)
    );
    jobsListEl.textContent = "";
    for (const job of visibleJobs) {
      const li = document.createElement("li");
      li.className = "job-card";

      const metaRow = document.createElement("div");
      metaRow.className = "card-meta-row";

      const arxivPill = document.createElement("span");
      arxivPill.className = "arxiv-pill";
      arxivPill.textContent = `arXiv:${job.arxiv_id}`;
      metaRow.appendChild(arxivPill);

      const verPill = document.createElement("span");
      verPill.className = "version-pill";
      verPill.textContent = job.label ? `${job.version_id} · ${job.label}` : job.version_id;
      metaRow.appendChild(verPill);

      const badge = jobStatusBadge(job.status);
      const badgeEl = document.createElement("span");
      badgeEl.className = `review-badge ${badge.cls}`;
      badgeEl.textContent = badge.text;
      metaRow.appendChild(badgeEl);

      li.appendChild(metaRow);

      const title = document.createElement("p");
      title.className = "job-title";
      title.textContent = job.paper_title || job.arxiv_input;
      li.appendChild(title);

      const track = document.createElement("div");
      track.className = "stage-track";
      const stages = job.stages || {};
      for (const [key, label] of STAGE_LABELS) {
        const st = stages[key] || "pending";
        const chip = document.createElement("span");
        chip.className = `stage-chip stage-${st}`;
        chip.textContent = label;
        track.appendChild(chip);
      }
      li.appendChild(track);

      if (job.status === "failed" && job.error_message) {
        const errEl = document.createElement("p");
        errEl.className = "job-error";
        errEl.textContent = job.error_type ? `${job.error_type}: ${job.error_message}` : job.error_message;
        li.appendChild(errEl);
      }

      const actions = document.createElement("div");
      actions.className = "card-actions";
      if (job.status === "queued") {
        const cancelBtn = document.createElement("button");
        cancelBtn.type = "button";
        cancelBtn.textContent = "대기 취소";
        cancelBtn.addEventListener("click", () => cancelJob(job.job_id, cancelBtn));
        actions.appendChild(cancelBtn);
      } else if (job.status === "failed" || job.status === "cancelled") {
        const retryBtn = document.createElement("button");
        retryBtn.type = "button";
        retryBtn.className = "primary";
        retryBtn.textContent = "다시 시도";
        retryBtn.disabled = activePaperIds.has(job.paper_id);
        retryBtn.addEventListener("click", () => retryJob(job.job_id, retryBtn));
        actions.appendChild(retryBtn);

        const delBtn = document.createElement("button");
        delBtn.type = "button";
        delBtn.textContent = "삭제";
        delBtn.addEventListener("click", () => deleteJob(job.job_id, delBtn));
        actions.appendChild(delBtn);
      } else if (job.status === "completed") {
        if (job.readable) {
          const pid = encodeURIComponent(job.paper_id);
          const vq = `?version=${encodeURIComponent(job.version_id)}`;
          const readLink = document.createElement("a");
          readLink.className = "action-btn primary";
          readLink.href = `/papers/${pid}${vq}`;
          readLink.textContent = "읽기";
          actions.appendChild(readLink);
        }
        const closeBtn = document.createElement("button");
        closeBtn.type = "button";
        closeBtn.textContent = "닫기";
        closeBtn.addEventListener("click", () => deleteJob(job.job_id, closeBtn));
        actions.appendChild(closeBtn);
      }
      if (actions.childElementCount > 0) {
        li.appendChild(actions);
      }

      jobsListEl.appendChild(li);
    }
  }

  function scheduleJobPoll() {
    if (pollTimer !== null) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    const hasActive = allJobs.some((j) => j.status === "queued" || j.status === "running");
    if (hasActive && document.visibilityState === "visible") {
      pollTimer = setTimeout(() => {
        pollTimer = null;
        loadJobs();
      }, 3000);
    }
  }

  async function loadJobs() {
    if (!jobsSection) return;
    try {
      const res = await fetch("/api/jobs", { cache: "no-store" });
      if (!res.ok) return;
      const data = await res.json();
      const nextJobs = Array.isArray(data.jobs) ? data.jobs : [];
      const nextActive = new Set(
        nextJobs.filter((j) => j.status === "queued" || j.status === "running").map((j) => j.job_id)
      );
      const finishedJob = [...activeJobIds].some((id) => !nextActive.has(id));
      allJobs = nextJobs;
      activeJobIds = nextActive;
      renderJobs();
      if (searchResults.length) {
        renderSearchResults();
      }
      scheduleJobPoll();
      if (finishedJob) {
        loadPapers();
      }
    } catch (_err) {
      scheduleJobPoll();
    }
  }

  async function cancelJob(jobId, btnEl) {
    if (btnEl) btnEl.disabled = true;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, {
        method: "POST",
        cache: "no-store",
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        setFeedback(`취소하지 못했습니다 (${body.detail || res.status}).`, "error");
      } else {
        setFeedback("대기 중인 작업을 취소했습니다.", "ok");
      }
    } catch (err) {
      setFeedback(`취소 요청 실패 (${err.message}).`, "error");
    } finally {
      await loadJobs();
    }
  }

  async function retryJob(jobId, btnEl) {
    if (btnEl) btnEl.disabled = true;
    setFeedback("재시도 작업을 등록하는 중...", "");
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}/retry`, {
        method: "POST",
        cache: "no-store",
      });
      const body = await res.json().catch(() => ({}));
      if (res.status === 202 && body.job) {
        const j = body.job;
        setFeedback(
          `재시도 작업을 큐에 등록했습니다 (arXiv:${j.arxiv_id} · ${j.version_id}).`,
          "ok"
        );
      } else if (res.status === 409) {
        setFeedback(
          body.detail === "duplicate_active_job"
            ? "이미 대기 중이거나 실행 중인 작업이 있습니다."
            : "현재 상태에서는 다시 시도할 수 없습니다.",
          "error"
        );
      } else {
        setFeedback(body.detail || `다시 시도하지 못했습니다 (HTTP ${res.status}).`, "error");
      }
    } catch (err) {
      setFeedback(`재시도 요청 실패 (${err.message}).`, "error");
    } finally {
      await loadJobs();
    }
  }

  async function deleteJob(jobId, btnEl) {
    if (btnEl) btnEl.disabled = true;
    try {
      const res = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, {
        method: "DELETE",
        cache: "no-store",
      });
      if (res.status === 405) {
        setFeedback("삭제 기능을 쓰려면 진행 중인 작업 완료 후 서버를 재시작해 주세요.", "error");
      } else if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        setFeedback(body.detail || `삭제하지 못했습니다 (HTTP ${res.status}).`, "error");
      } else {
        setFeedback("작업 기록을 정리했습니다.", "ok");
      }
    } catch (err) {
      setFeedback(`삭제 요청 실패 (${err.message}).`, "error");
    } finally {
      await loadJobs();
    }
  }

  async function clearFinishedJobs() {
    if (!jobsClearBtn) return;
    jobsClearBtn.disabled = true;
    try {
      const res = await fetch("/api/jobs/clear", { method: "POST", cache: "no-store" });
      if (res.status === 404 || res.status === 405) {
        setFeedback("정리 기능을 쓰려면 진행 중인 작업 완료 후 서버를 재시작해 주세요.", "error");
      } else if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        setFeedback(body.detail || `정리하지 못했습니다 (HTTP ${res.status}).`, "error");
      } else {
        setFeedback("완료·실패한 작업 기록을 비웠습니다.", "ok");
      }
    } catch (err) {
      setFeedback(`정리 요청 실패 (${err.message}).`, "error");
    } finally {
      jobsClearBtn.disabled = false;
      await loadJobs();
    }
  }

  async function submitJob(event) {
    event.preventDefault();
    if (!arxivUrlInput || !analyzeSubmitBtn) return;
    const rawUrl = arxivUrlInput.value.trim();
    if (!rawUrl) {
      setFeedback("arXiv URL 또는 ID를 입력해 주세요.", "error");
      return;
    }

    const payload = {
      arxiv_url: rawUrl,
      new_version: Boolean(newVersionInput && newVersionInput.checked),
      label: labelInput ? labelInput.value.trim() || null : null,
      force: Boolean(forceInput && forceInput.checked),
    };
    const job = await submitPaperAnalysis(payload, analyzeSubmitBtn, setFeedback);
    if (job) {
      arxivUrlInput.value = "";
      if (labelInput) labelInput.value = "";
    }
  }

  function reviewBadge(ver) {
    if (!ver.readable) {
      return { text: ver.corrupted ? "손상됨" : "미완료", cls: "badge-muted" };
    }
    if (ver.review_status === "passed") {
      return { text: "검증 통과", cls: "badge-pass" };
    }
    if (ver.review_status === "passed_with_warnings") {
      return { text: "경고 있음", cls: "badge-warn" };
    }
    if (ver.review_status === "issues_remaining") {
      const n = ver.remaining_error_count ?? 0;
      return { text: `검토 필요 (${n})`, cls: "badge-fail" };
    }
    return { text: "리뷰 미실행", cls: "badge-muted" };
  }

  function formatDate(iso) {
    if (!iso) return "-";
    const dt = new Date(iso);
    if (Number.isNaN(dt.getTime())) return iso;
    return dt.toLocaleString("ko-KR", {
      year: "numeric",
      month: "2-digit",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function render() {
    const q = (filterEl.value || "").trim().toLowerCase();
    const visible = q
      ? allPapers.filter((p) => {
          const hay = `${p.title} ${p.arxiv_id} ${p.paper_id} ${(p.authors || []).join(" ")}`.toLowerCase();
          return hay.includes(q);
        })
      : allPapers;

    listEl.textContent = "";
    if (!visible.length) {
      const empty = document.createElement("li");
      empty.className = "paper-card";
      empty.textContent = allPapers.length
        ? "검색 조건에 맞는 논문이 없습니다."
        : "저장된 논문이 없습니다. 위에서 논문을 검색하거나 arXiv URL을 입력해 주세요.";
      listEl.appendChild(empty);
      return;
    }

    for (const paper of visible) {
      const versions =
        Array.isArray(paper.versions) && paper.versions.length
          ? paper.versions
          : [
              {
                version_id: paper.version_id || "v1",
                label: paper.version_label || null,
                unit_count: paper.unit_count,
                review_status: paper.review_status,
                remaining_error_count: paper.remaining_error_count,
                readable: paper.readable,
                updated_at: paper.updated_at,
                corrupted: paper.corrupted,
              },
            ];
      let selectedVer =
        versions.find((v) => v.version_id === paper.version_id) || versions[0];

      const li = document.createElement("li");
      li.className = "paper-card";

      const metaRow = document.createElement("div");
      metaRow.className = "card-meta-row";

      const arxivPill = document.createElement("span");
      arxivPill.className = "arxiv-pill";
      arxivPill.textContent = `arXiv:${paper.arxiv_id}`;
      metaRow.appendChild(arxivPill);

      const verPill = document.createElement("span");
      verPill.className = "version-pill";
      metaRow.appendChild(verPill);

      const badgeEl = document.createElement("span");
      metaRow.appendChild(badgeEl);

      let verSelect = null;
      if (versions.length > 1) {
        verSelect = document.createElement("select");
        verSelect.className = "version-select";
        verSelect.setAttribute("aria-label", `${paper.title || paper.paper_id} 버전 선택`);
        for (const v of versions) {
          const opt = document.createElement("option");
          opt.value = v.version_id;
          opt.textContent = v.label ? `${v.version_id} · ${v.label}` : v.version_id;
          if (v.version_id === selectedVer.version_id) {
            opt.selected = true;
          }
          verSelect.appendChild(opt);
        }
        metaRow.appendChild(verSelect);
      }

      li.appendChild(metaRow);

      const title = document.createElement("h3");
      title.className = "paper-card-title";
      title.textContent = paper.title || paper.paper_id;
      li.appendChild(title);

      if (paper.authors && paper.authors.length) {
        const authors = document.createElement("p");
        authors.className = "paper-card-authors";
        authors.textContent = formatAuthorsPreview(paper.authors, 4);
        li.appendChild(authors);
      }

      const stats = document.createElement("p");
      stats.className = "paper-card-stats";
      li.appendChild(stats);

      const actions = document.createElement("div");
      actions.className = "card-actions";
      li.appendChild(actions);

      function updateCardForVersion(ver) {
        selectedVer = ver;
        verPill.textContent = ver.label ? `${ver.version_id} · ${ver.label}` : ver.version_id;
        const badge = reviewBadge(ver);
        badgeEl.className = `review-badge ${badge.cls}`;
        badgeEl.textContent = badge.text;

        const unitInfo = ver.unit_count ? `${ver.unit_count}개 학습 단원` : "단원 정보 없음";
        stats.textContent = `${unitInfo} · 갱신: ${formatDate(ver.updated_at)}`;

        actions.textContent = "";
        if (ver.readable) {
          const pid = encodeURIComponent(paper.paper_id);
          const vq = `?version=${encodeURIComponent(ver.version_id)}`;

          const readLink = document.createElement("a");
          readLink.className = "action-btn primary";
          readLink.href = `/papers/${pid}${vq}`;
          readLink.textContent = "읽기";
          actions.appendChild(readLink);

          const pdfLink = document.createElement("a");
          pdfLink.className = "action-btn";
          pdfLink.href = `/api/papers/${pid}/export/pdf${vq}`;
          pdfLink.setAttribute("download", "");
          pdfLink.textContent = "PDF";
          actions.appendChild(pdfLink);

          const htmlLink = document.createElement("a");
          htmlLink.className = "action-btn";
          htmlLink.href = `/api/papers/${pid}/export/html${vq}`;
          htmlLink.setAttribute("download", "");
          htmlLink.textContent = "오프라인 HTML";
          actions.appendChild(htmlLink);

          const mdLink = document.createElement("a");
          mdLink.className = "action-btn";
          mdLink.href = `/api/papers/${pid}/export/md${vq}`;
          mdLink.setAttribute("download", "");
          mdLink.textContent = "MD";
          actions.appendChild(mdLink);
        } else {
          const note = document.createElement("span");
          note.className = "paper-card-stats";
          note.textContent = "아직 읽기 가능한 최종 노트가 생성되지 않았습니다.";
          actions.appendChild(note);
        }
      }

      if (verSelect) {
        verSelect.addEventListener("change", () => {
          const chosen = versions.find((v) => v.version_id === verSelect.value);
          if (chosen) {
            updateCardForVersion(chosen);
          }
        });
      }

      updateCardForVersion(selectedVer);
      listEl.appendChild(li);
    }
  }

  async function loadPapers() {
    refreshBtn.disabled = true;
    statusEl.textContent = "논문 목록을 불러오는 중...";
    try {
      const res = await fetch("/api/papers", { cache: "no-store" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      allPapers = Array.isArray(data.papers) ? data.papers : [];
      statusEl.textContent = `총 ${allPapers.length}편`;
      render();
      if (searchResults.length) {
        renderSearchResults();
      }
    } catch (err) {
      statusEl.textContent = `목록을 불러오지 못했습니다 (${err.message}). 서버 연결을 확인해 주세요.`;
    } finally {
      refreshBtn.disabled = false;
    }
  }

  for (const btn of tabButtons) {
    btn.addEventListener("click", () => {
      if (btn.dataset.tab) {
        activateTab(btn.dataset.tab);
      }
    });
  }
  if (searchForm) {
    searchForm.addEventListener("submit", runPaperSearch);
  }
  if (searchEditQueryBtn && searchQueryInput) {
    searchEditQueryBtn.addEventListener("click", () => {
      if (!searchEffectiveQuery) return;
      searchQueryInput.value = searchEffectiveQuery;
      searchQueryInput.focus();
    });
  }
  if (searchClearBtn) {
    searchClearBtn.addEventListener("click", clearSearchResults);
  }
  if (analyzeForm) {
    analyzeForm.addEventListener("submit", submitJob);
  }
  if (jobsClearBtn) {
    jobsClearBtn.addEventListener("click", clearFinishedJobs);
  }
  filterEl.addEventListener("input", render);
  refreshBtn.addEventListener("click", () => {
    loadPapers();
    loadJobs();
  });
  window.addEventListener("online", () => {
    loadPapers();
    loadJobs();
  });
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      loadPapers();
      loadJobs();
    } else if (pollTimer !== null) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
  });

  loadPapers();
  loadJobs();
})();
