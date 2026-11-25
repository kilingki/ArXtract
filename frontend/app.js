(() => {
  const listEl = document.getElementById("papers-list");
  const statusEl = document.getElementById("library-status");
  const filterEl = document.getElementById("paper-filter");
  const refreshBtn = document.getElementById("refresh");

  let allPapers = [];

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
        : "저장된 논문이 없습니다. PC에서 arxtract run으로 논문을 먼저 분석해 주세요.";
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
        const preview = paper.authors.slice(0, 4).join(", ");
        authors.textContent = paper.authors.length > 4 ? `${preview} 외 ${paper.authors.length - 4}명` : preview;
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
