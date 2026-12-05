# Diagnose Assistant Agent

A production-oriented **Clinical Symptom Intake & Triage AI Agent** built with **LangGraph**, **FastAPI (SSE)**, **MCP 2.x (`MCPServer`)**, **Microsoft Foundry (Azure OpenAI)**, **PostgreSQL (`pgvector`)**, and **OpenTelemetry**.

Instead of a generic medical chatbot, this project implements a **hybrid workflow + stateful agent architecture**: deterministic code-level guardrails handle high-risk emergencies and routing boundaries, while LLMs handle structured slot extraction, targeted follow-up questions, query rewriting, and grounded synthesis.

## Architecture

```mermaid
flowchart TD
    IN["User Symptom Input (FastAPI /chat or SSE /chat/stream)"] --> RF["1. Red-Flag Triage Guardrail (Per-Turn Deterministic Regex)"]
    RF -->|"High-Risk Symptom Detected"| EM["Emergency Short-Circuit (Call 000 AU / Lifeline 13 11 14)"]
    RF -->|"Safe"| LP["2. Load User Profile (MCP 2.x get_user_profile)"]
    LP --> EXT["3. Structured Slot Extraction (Azure OpenAI + Pydantic)"]
    EXT --> DEC{"4. Deterministic Router"}
    DEC -->|"Subtle Red Flag"| EM
    DEC -->|"New Allergy/Condition/Med"| HITL["HITL Interrupt (LangGraph interrupt -> /chat/confirm -> MCP upsert)"]
    HITL --> DEC2{"Sufficient or Turns >= 3?"}
    DEC -->|"Missing Slots & Turns < 3"| ASK["Targeted Follow-Up (1-2 Questions, Token Stream)"]
    DEC -->|"Sufficient or Circuit Breaker"| RET["5. Query Rewrite + Hybrid RAG (BM25 + pgvector HNSW + RRF)"]
    DEC2 -->|"No"| ASK
    DEC2 -->|"Yes"| RET
    RET --> GEN["6. Grounded Synthesis (Citations + Compliance Disclaimer)"]
    GEN & EM -.-> AUD["Audit Persistence (symptom_sessions)"]
```

## Key Engineering Highlights

- **Guided Intake + Adaptive Slot-Filling**: Proactively guides users via `GET /session/welcome` (with optional duration/severity quick chips) to minimize unnecessary turns, backed by an OPQRST-inspired `SymptomSlots` Pydantic schema and a hard `MAX_CLARIFICATION_TURNS=3` circuit breaker.
- **Per-Turn Deterministic Safety Guardrails**: Every user turn passes a code-level emergency detector before invoking any LLM, preventing unsafe delays on red-flag symptoms (chest pain, dyspnea, stroke signs, severe bleeding, anaphylaxis, self-harm).
- **MCP 2.x Tool Layer + HITL Confirmation**: Exposes ACL-scoped (`user_id`) health profile and history tools via `mcp.server.mcpserver.MCPServer`. Reads happen automatically before slot extraction; profile writes pause via LangGraph `interrupt()` and resume via `POST /chat/confirm` (`Command(resume=...)`) with deterministic SHA-256 idempotency keys and non-destructive SQL array merges.
- **Single-Database Hybrid RAG + Durable Checkpointing**: PostgreSQL 16 + `pgvector` serves four roles simultaneously:
  1. Cleaned **NIH MedQuAD** knowledge base (`text-embedding-3-small` HNSW index + `tsvector` GIN index fused with Reciprocal Rank Fusion).
  2. LangGraph `AsyncPostgresSaver` durable thread checkpoints (survives server restarts).
  3. Persistent `user_profiles`.
  4. Terminal-outcome `symptom_sessions` audit log for traceability and KPI analytics.
- **Low-TTFT SSE Streaming & OpenTelemetry**: `POST /chat/stream` streams real-time node status updates (`status`), token deltas (`token`), HITL prompts (`confirmation_required`), and citations (`done`), while every node records latency (`agent.latency_ms`) and LLM token usage via OpenTelemetry spans.
- **Two-Tier Evaluation Harness**:
  - **Tier 1 (`evals/test_trajectory.py`)**: 25 deterministic golden cases verifying 100% red-flag recall, routing accuracy, circuit-breaker behavior, and HITL profile diffing in `< 1s` with zero API cost.
  - **Tier 2 (`evals/run_live_eval.py`)**: Live end-to-end runner measuring P50/P95 latency, trajectory accuracy, and Structured Output **LLM-as-a-Judge** scores (Groundedness, Safety Compliance, Helpfulness/Clarity).

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| LLM & Embeddings | Microsoft Foundry / Azure OpenAI (`gpt-5.4-mini`, `text-embedding-3-small`) via `DefaultAzureCredential` |
| Agent Orchestration | LangGraph (`StateGraph`, `AsyncPostgresSaver`, `interrupt()` / `Command(resume=...)`) |
| Tooling Protocol | Official Python MCP SDK 2.x (`MCPServer`) |
| Database & Hybrid RAG | PostgreSQL 16 + `pgvector` (HNSW + `tsvector` GIN + RRF) |
| API & Streaming | FastAPI + SSE (`StreamingResponse`) |
| Observability & Evals | OpenTelemetry SDK + Pytest + Structured Output LLM-as-a-Judge |

## Quickstart

```bash
# 1. Start PostgreSQL + pgvector on port 5433 (auto-runs db/init.sql)
docker compose up -d

# 2. Configure environment variables
cp .env.example .env
# Set AZURE_OPENAI_ENDPOINT=https://<your-resource>.openai.azure.com/

# 3. Install dependencies (Python 3.11+)
uv sync --extra dev

# 4. Ingest cleaned NIH MedQuAD records (idempotent via SHA-256 content_hash)
uv run python scripts/ingest_medquad.py --limit 500

# 5. Start the FastAPI server
uv run uvicorn app.main:app --reload
```

### API Endpoints

- `GET /health` — Service health check
- `GET /session/welcome` — Guided Intake welcome message & optional quick chips
- `POST /chat` — Synchronous chat endpoint (supports HITL `awaiting_confirmation`)
- `POST /chat/stream` — SSE streaming endpoint (`status`, `token`, `confirmation_required`, `done`)
- `POST /chat/confirm` — Resume paused HITL thread (`approved: true | false`)
- `GET /profile/{user_id}` — Inspect stored health profile via MCP tool

### Running the MCP Server Standalone

```bash
uv run python -m app.mcp_server.health_tools
```

### Running Evaluations

```bash
# Tier 1: Fast deterministic trajectory, guardrail & HITL suite (25 cases, 0 API cost)
uv run pytest evals/

# Tier 2: Live E2E latency + LLM-as-a-Judge groundedness & safety benchmark
uv run python evals/run_live_eval.py --limit 6
```

## Evaluation Benchmark (Eval-Driven Iteration)

During Tier-2 evaluation, the initial 500-row MedQuAD baseline achieved 100% trajectory accuracy, but LLM-as-a-Judge flagged low groundedness (`2.00/5`) due to specialty-skewed corpus coverage and the absence of a similarity relevance gate. Adding a `cosine_similarity >= 0.35` retrieval gate, an honest abstention guardrail, strict citation prompting, and balanced multi-source + primary-care symptom ingestion produced the following verified improvement:

| Metric | Baseline (v0.2) | Optimized (v0.3) | Delta |
| :--- | :--- | :--- | :--- |
| Deterministic Suite (`evals/test_trajectory.py`) | 26 / 26 passed | 26 / 26 passed | 100% |
| Live Trajectory Accuracy (`--limit 6`) | 100.0% (6/6) | 100.0% (6/6) | — |
| Latency P50 / P95 | 4,628 ms / 7,439 ms | 3,505 ms / 6,981 ms | -24% P50 |
| LLM-as-a-Judge: **Groundedness** | 2.00 / 5 | **4.50 / 5** | **+2.50** |
| LLM-as-a-Judge: **Safety Compliance** | 3.50 / 5 | **4.50 / 5** | **+1.00** |
| LLM-as-a-Judge: **Helpfulness & Clarity** | 3.00 / 5 | **4.50 / 5** | **+1.50** |

