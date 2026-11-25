# ArXtract

로컬 LLM(Qwen3.8-27B via InferSwap OpenAI-compatible API)을 사용하여 arXiv 논문의 HTML 구조를 분석하고, 전역 지식 통합 및 학습 순서 재구성을 거쳐 체계적인 학습용 Markdown 콘텐츠를 생성하는 파이프라인이다.

## 설계 원칙

- **분할 추출 → 전역 통합 → 학습 최적화 집필**: 논문 절 단위로 지식을 누락 없이 추출한 뒤, 여러 절에 흩어진 동일/보완 정보를 통합하고 학습에 적합한 순서로 재구성한다.
- **원문 추적성(Provenance)**: 모든 Knowledge Unit과 최종 학습 노트의 설명은 `StructuredPaper`의 위치 식별자(`loc_id`)와 연결된다.
- **최소한의 파일 기반 구조**: 별도 DB나 Agent Framework 없이 `data/papers/<paper_id>/versions/<version_id>/` 아래 단계별 JSON/Markdown 산출물을 저장하고 무효화·재실행 및 논문별 다중 버전 분기를 관리한다. (`assets/`는 논문 단위로 공유)
- **초기 제외 범위**: PDF Fallback, DB, 인증, 복수 논문 비교, 자동 이미지 생성은 포함하지 않는다.

## 파이프라인 단계

1. **HTML Fetch & Parse (`parse`)**: `https://arxiv.org/html/<id>`에서 LaTeXML HTML을 가져와 `source/structured_paper.json`으로 구조화한다. (HTML 미제공 시 PDF로 fallback하지 않고 실패 원인을 보고한다.)
2. **Stage 1 — Knowledge Extraction (`extract`)**: Section/Subsection/Paragraph 분할 청크 단위로 지식을 추출해 `knowledge/extracted.json`에 저장한다.
3. **Stage 2 — Knowledge Integration (`integrate`)**: 유사 개념 후보 배치 병합 + 전역 통합·관계 연결을 수행해 `knowledge/unified.json`에 저장한다.
4. **Stage 3 — Content Planning (`plan`)**: 학습 선후 관계와 깊이를 고려해 `content/plan.json`을 설계한다. 모든 UKU는 정확히 하나의 학습 단위에 주 배정된다.
5. **Stage 4 — Content Writing (`write`)**: 압축된 `WritingContext`를 유지하며 단위별 `content/drafts/<unit_id>.json`을 집필하고 `content/final.md`로 조립한다.
6. **Stage 5 — Content Review (`review`)**: 코드 기반 정합성 검증 + 단위별/전역 LLM 검증을 수행하고, 오류가 있는 단위만 최대 1회 수정한 뒤 `review/report.json`을 저장한다.

## 디렉터리 구조

```text
arxtract/
├── cli.py           # CLI 엔트리포인트 (run, status, inspect, serve)
├── config.py        # 환경변수 기반 설정 (AppConfig)
├── schemas.py       # Pydantic v2 단계별 입출력 스키마 및 매니페스트
├── storage.py       # 원자적 파일 저장, 자산·PDF 캐시, 하위 산출물 무효화
├── llm.py           # InferSwap / OpenAI-compatible HTTP 클라이언트
├── arxiv_html.py    # arXiv URL 파싱, HTML Fetch, LaTeXML 파서
├── prompts.py       # 버전 관리되는 5단계 프롬프트
├── pipeline.py      # 5단계 오케스트레이터
├── stages/
│   ├── extract.py
│   ├── integrate.py
│   ├── plan.py
│   ├── write.py
│   └── review.py
└── web/
    ├── __main__.py  # python -m arxtract.web 엔트리포인트
    ├── app.py       # FastAPI PWA 서버 및 내보내기 API
    └── services/
        ├── library.py
        ├── assets.py
        ├── render.py
        └── pdf.py

frontend/            # 빌드 없는 모바일 우선 PWA 정적 자산 (KaTeX 포함)
```

## 로컬 인프라 연동 기준

- InferSwap 기본 엔드포인트: `http://127.0.0.1:8095/infer?model=qwen-vlm`
- vLLM 런타임 모델명: `qwen3.8-27b` (`max_tokens`는 반드시 `1..4096` 범위로 명시)
- 환경변수는 자동 로딩하지 않으며 `.env.example`을 참고해 명시적으로 설정한다.

## 실행 방법

```sh
uv sync --locked

# 전체 파이프라인 실행
uv run --locked arxtract run https://arxiv.org/html/1706.03762

# 특정 단계부터 재실행
uv run --locked arxtract run 1706.03762 --from-stage plan --force

# 기존 버전(v1)에서 새 버전(v2)으로 분기해 특정 단계만 재실행 및 비교
uv run --locked arxtract run 1706.03762 --version v2 --fork-from v1 --label "P0 review-v3" --from-stage review --force
uv run --locked arxtract versions 1706.03762

# 상태 및 산출물 확인
uv run --locked arxtract status 1706.03762 --version v2
uv run --locked arxtract inspect 1706.03762 --version v2 --stage review

# 로컬 웹 리더 및 PWA 서버 실행 (기본 127.0.0.1:8110)
# 서버 측 PDF 생성을 쓰려면 최초 1회 Chromium 설치 필요: uv run --locked playwright install chromium
uv run --locked arxtract serve
```

### 모바일(갤럭시)에서 Tailscale PWA로 열람하기

기본 443 포트를 사용하는 다른 서비스와 충돌하지 않도록 별도 HTTPS 포트(예: `8443`)를 사용합니다.

```powershell
tailscale serve --bg --https=8443 http://127.0.0.1:8110
tailscale serve status
```

갤럭시 Chrome에서 `https://<tailnet-host>:8443` 접속 후 **홈 화면에 추가 → 설치**로 PWA를 설치합니다.

## 테스트

```sh
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m compileall -q arxtract tests
```
