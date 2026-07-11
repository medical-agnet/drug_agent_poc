# Drug Descriptor Agent POC

문헌 근거와 통계 필터를 함께 사용해 분자 descriptor를 유지, 제거, 생성하는 LangGraph 기반 Agent POC입니다.

## 목적

이 프로젝트는 SMILES 기반 descriptor 중 endpoint 예측에 의미 있는 변수만 남기기 위한 workflow를 제공합니다. 기존의 단순 threshold 또는 사람이 직접 고르는 방식 대신, 다음 흐름을 사용합니다.

1. Europe PMC 문헌을 수집해 ChromaDB VDB에 적재
2. descriptor별 통계 신호를 먼저 계산해 명확한 keep/eliminate 후보를 결정
3. 애매하거나 중복 가능성이 있는 descriptor만 RAG 검색과 OpenAI LLM 리뷰로 판단
4. 필요하면 파생 descriptor 수식을 제안하고 실제 descriptor matrix에 계산
5. 최종 active descriptor set을 학습/MLOps 파이프라인에 전달

## 폴더 구조

```text
drug_agent/
├── descriptors/      # RDKit descriptor 계산, 파생 descriptor 수식 평가
├── ingestion/        # Europe PMC 수집, ChromaDB 적재, RAG 검색
├── workflow/         # LangGraph StateGraph, 노드, 상태 관리, CLI
├── mcp/              # MCP server tool entrypoint
├── mlops/            # 모델 학습, MLflow registry, 재학습 트리거
├── models/           # 학습 모델/MLflow 산출물 저장 위치
├── requirements.txt
└── .env              # 로컬 API key 파일, git commit 제외
```

## 환경 설정

`drug_agent` 폴더에서 실행합니다.

```powershell
cd c:\workspace\AI\drug_agent
pip install -r requirements.txt
```

`.env` 파일에 OpenAI key를 넣습니다.

```env
OPENAI_API_KEY=sk-...
```

`.env`, `chroma_db/`, `raw_corpus.jsonl`, state 파일, 캐시 파일은 `.gitignore`에 의해 커밋되지 않습니다.

## 실행 순서

### 1. 문헌 VDB 생성

Agent의 RAG 검색은 `chroma_db/`가 필요합니다. 처음 한 번은 아래 명령으로 Europe PMC 문헌을 수집해 ChromaDB를 생성합니다.

```powershell
python -m ingestion.pipeline --max_per_query 100 --batch_size 64
```

더 크게 수집하려면 `--max_per_query`를 올립니다.

### 2. Agent 실행

```powershell
python -m workflow.agent --drug_class small_molecule --endpoint hepatotoxicity --rounds 1 --model gpt-4o-mini
```

VDB가 없을 때 자동으로 먼저 적재하려면 다음 옵션을 붙입니다.

```powershell
python -m workflow.agent --drug_class small_molecule --endpoint hepatotoxicity --rounds 1 --model gpt-4o-mini --ingest_if_missing
```

### 3. MCP 서버 실행

```powershell
python -m mcp.server
```

MCP tool:

- `search_literature`: Chroma VDB에서 descriptor-endpoint 문헌 검색
- `ingest_literature`: Europe PMC 문헌 수집 및 Chroma 적재
- `run_descriptor_agent`: LangGraph Agent 전체 실행
- `compute_descriptors`: SMILES에서 RDKit descriptor 계산
- `run_prefilter`: LLM 없이 통계 사전필터만 실행
- `run_graph_round`: Agent round를 한 번만 실행

## Workflow 개요

`workflow/graph.py`는 LangGraph `StateGraph`로 다음 노드를 연결합니다.

```text
check_refresh
  -> stat_prefilter
  -> route_by_confidence
     -> apply_decision       # strong_keep / strong_eliminate
     -> vdb_search
        -> llm_review        # borderline / redundant_pair
        -> generate_descriptor
        -> apply_decision
  -> route_next_round
```

핵심 원칙은 모든 descriptor를 매번 LLM에게 맡기지 않는 것입니다. near-zero variance나 endpoint correlation처럼 데이터상 명확한 결정은 deterministic node가 처리하고, 애매한 descriptor만 문헌 검색과 LLM 리뷰로 넘깁니다.

## DOCX 전략 문서 반영 내역

`descriptor_elimination_agent_strategy.docx`의 주요 요구사항을 다음처럼 반영했습니다.

- VDB 적재 파이프라인: `ingestion/pipeline.py`가 Europe PMC 문헌을 수집하고 ChromaDB에 적재합니다.
- RAG 검색: `ingestion/retriever.py`가 descriptor, endpoint, drug_class 기반 semantic search를 수행합니다.
- State 기반 Agent: `workflow/state.py`가 descriptor 상태, evidence, TTL, decision log를 저장합니다.
- LLM 판단: `workflow/nodes/llm_review_node.py`가 OpenAI `gpt-4o-mini`로 borderline descriptor만 리뷰합니다.
- LangGraph 전환: `workflow/graph.py`가 `AgentExecutor` for-loop 대신 명시적인 `StateGraph`를 사용합니다.
- 통계 사전필터: `stats/prefilter.py`가 variance, endpoint correlation, VIF 기반으로 strong/borderline 분류를 수행합니다.
- 파생 descriptor 실제 계산: `descriptors/generate.py`가 LLM이 제안한 수식을 안전 검증 후 `DataFrame`에 계산합니다.
- SMILES descriptor 계산: `descriptors/compute.py`가 RDKit descriptor 계산 API를 제공합니다.
- 모델 학습/MLOps: `mlops/train_model.py`, `mlops/pipeline.py`가 active descriptor set 기반 학습, MLflow logging, registry promotion 흐름을 담당합니다.

## 출력 형태

Agent 실행 결과는 state JSON에 누적됩니다. 주요 정보는 다음과 같습니다.

- `active_descriptors`: 현재 유지 중인 descriptor
- `generated_descriptors`: Agent가 생성한 파생 descriptor
- `decision_log`: keep/eliminate/generate 결정 이유와 evidence PMID
- descriptor별 `best_relevance`, `valid_evidence`, `elimination_reason`

## 자주 발생하는 오류

### ChromaDB path does not exist

`chroma_db/`가 아직 없는 상태입니다. 아래 둘 중 하나를 실행합니다.

```powershell
python -m ingestion.pipeline --max_per_query 100 --batch_size 64
```

또는

```powershell
python -m workflow.agent --drug_class small_molecule --endpoint hepatotoxicity --rounds 1 --ingest_if_missing
```

### OPENAI_API_KEY 오류

`.env`의 `OPENAI_API_KEY` 값을 확인합니다.

### Python 3.14 LangChain 경고

Python 3.14 환경에서는 LangChain/Pydantic v1 호환 경고가 출력될 수 있습니다. 실행 자체가 실패하지 않으면 무시해도 됩니다. 안정성을 위해서는 Python 3.11 또는 3.12 환경을 권장합니다.

