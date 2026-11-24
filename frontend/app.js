(() => {
  const listEl = document.getElementById("papers-list");
  const statusEl = document.getElementById("library-status");
  const filterEl = document.getElementById("paper-filter");
  const refreshBtn = document.getElementById("refresh");

  let allPapers = [];

  function reviewBadge(paper) {
    if (!paper.readable) {
      return { text: paper.corrupted ? "손상됨" : "미완료", cls: "badge-muted" };
    }
    if (paper.review_status === "passed") {
      return { text: "검증 통과", cls: "badge-pass" };
    }
    if (paper.review_status === "passed_with_warnings") {
      return { text: "경고 있음", cls: "badge-warn" };
    }
    if (paper.review_status === "issues_remaining") {
      const n = paper.remaining_error_count ?? 0;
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
        : "저장된 논문이 없습니다. PC에서 arxtract run으로 논문을 먼저 분석해 주세요.";
      listEl.appendChild(empty);
      return;
    }

    for (const paper of visible) {
      const li = document.createElement("li");
      li.className = "paper-card";

      const metaRow = document.createElement("div");
      metaRow.className = "card-meta-row";

      const arxivPill = document.createElement("span");
      arxivPill.className = "arxiv-pill";
      arxivPill.textContent = `arXiv:${paper.arxiv_id}`;
      metaRow.appendChild(arxivPill);

      const badge = reviewBadge(paper);
      const badgeEl = document.createElement("span");
      badgeEl.className = `review-badge ${badge.cls}`;
      badgeEl.textContent = badge.text;
      metaRow.appendChild(badgeEl);
      li.appendChild(metaRow);

      const title = document.createElement("h3");
      title.className = "paper-card-title";
      title.textContent = paper.title || paper.paper_id;
      li.appendChild(title);

      if (paper.authors && paper.authors.length) {
        const authors = document.createElement("p");
        authors.className = "paper-card-authors";
        const preview = paper.authors.slice(0, 4).join(", ");
        authors.textContent = paper.authors.length > 4 ? `${preview} 외 ${paper.authors.length - 4}명` : preview;
        li.appendChild(authors);
      }

      const stats = document.createElement("p");
      stats.className = "paper-card-stats";
      const unitInfo = paper.unit_count ? `${paper.unit_count}개 학습 단원` : "단원 정보 없음";
      stats.textContent = `${unitInfo} · 갱신: ${formatDate(paper.updated_at)}`;
      li.appendChild(stats);

      const actions = document.createElement("div");
      actions.className = "card-actions";
      if (paper.readable) {
        const pid = encodeURIComponent(paper.paper_id);
        const readLink = document.createElement("a");
        readLink.className = "action-btn primary";
        readLink.href = `/papers/${pid}`;
        readLink.textContent = "읽기";
        actions.appendChild(readLink);

        const pdfLink = document.createElement("a");
        pdfLink.className = "action-btn";
        pdfLink.href = `/api/papers/${pid}/export/pdf`;
        pdfLink.setAttribute("download", "");
        pdfLink.textContent = "PDF";
        actions.appendChild(pdfLink);

        const htmlLink = document.createElement("a");
        htmlLink.className = "action-btn";
        htmlLink.href = `/api/papers/${pid}/export/html`;
        htmlLink.setAttribute("download", "");
        htmlLink.textContent = "오프라인 HTML";
        actions.appendChild(htmlLink);

        const mdLink = document.createElement("a");
        mdLink.className = "action-btn";
        mdLink.href = `/api/papers/${pid}/export/md`;
        mdLink.setAttribute("download", "");
        mdLink.textContent = "MD";
        actions.appendChild(mdLink);
      } else {
        const note = document.createElement("span");
        note.className = "paper-card-stats";
        note.textContent = "아직 읽기 가능한 최종 노트가 생성되지 않았습니다.";
        actions.appendChild(note);
      }
      li.appendChild(actions);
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
    } catch (err) {
      statusEl.textContent = `목록을 불러오지 못했습니다 (${err.message}). 서버 연결을 확인해 주세요.`;
    } finally {
      refreshBtn.disabled = false;
    }
  }

  filterEl.addEventListener("input", render);
  refreshBtn.addEventListener("click", loadPapers);
  window.addEventListener("online", loadPapers);
  document.addEventListener("visibilitychange", () => {
    if (document.visibilityState === "visible") {
      loadPapers();
    }
  });

  loadPapers();
})();
