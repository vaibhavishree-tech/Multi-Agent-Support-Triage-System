# 🎫 Multi-Agent Support Triage System

A **RAG-powered Multi-Agent Triage System** that automates customer support ticket classification and response generation across three ecosystems: **HackerRank**, **Claude (Anthropic)**, and **Visa**. Built using the **Agno framework** and **Groq's LPU inference**.

---

## Architecture: Separation of Concerns

A multi-agent architecture was chosen over a single prompt to enforce a clear **separation of concerns** between routing, retrieval, and decision-making:

```
Incoming Ticket
      │
      ▼
┌─────────────────────┐
│  High-Risk Keyword  │ ──► Auto-Escalate (Fraud, PII, Legal, Data Breach)
│  Pre-filter         │
└─────────────────────┘
      │ (safe ticket)
      ▼
┌─────────────────────┐
│  Triage Specialist  │ ──► Classifies request_type and product_area
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Support Researcher │ ──► Hybrid RAG search over company-specific corpus
└─────────────────────┘
      │
      ▼
┌─────────────────────┐
│  Support Lead       │ ──► Synthesizes + enforces TicketResponse schema
└─────────────────────┘
      │
      ▼
  results.csv
```

### Agent Roles

**Triage Specialist (Router)**
Identifies `request_type` and `product_area`. Watches for high-risk keywords (PII, Fraud, Legal, Data Breach) before any technical processing begins — ensuring sensitive tickets never reach the LLM unnecessarily.

**Support Researcher (Retrieval)**
The RAG anchor of the system. Uses **LanceDB hybrid search** with **Ollama embeddings** to retrieve answers strictly from the provided corpus. `enable_agentic_knowledge_filters=True` prevents hallucinated responses by grounding every answer in the ingested Markdown files.

**Support Lead (Orchestrator)**
Coordinates the sub-agents via Agno's `Team` structure. Enforces the `TicketResponse` Pydantic schema on every output using a dedicated lightweight `parser_model`, ensuring downstream reproducibility regardless of LLM stochasticity.

---

## Alignment with Evaluation Criteria

### Agent Design & Engineering Hygiene

- **RAG Implementation:** Local **LanceDB** vector store with **Ollama (`nomic-embed-text`)** embeddings. Hybrid search (vector + keyword) ensures both semantic and exact matches against the corpus.
- **Structured Output:** Every ticket produces exactly five fields — `status`, `request_type`, `product_area`, `response`, `justification` — enforced via a Pydantic `TicketResponse` model.
- **Secrets Management:** All API keys are managed via `.env` and `python-dotenv`. No hardcoded credentials anywhere in the codebase.
- **Deterministic Escalation:** A pre-LLM keyword filter (`is_high_risk()`) guarantees that tickets containing words like `fraud`, `PII`, `data breach`, or `lawsuit` are always escalated — independent of model behavior.

### Output Quality & Groundedness

- **Faithful Retrieval:** The Support Researcher is constrained to the ingested corpus. If no documentation is found for a specific company or issue, it explicitly surfaces that gap rather than fabricating an answer.
- **Justification Traceability:** Every row in `results.csv` includes a `justification` field — internal reasoning that allows human auditors to trace exactly why a ticket was replied to or escalated.
- **Graceful Ambiguity Handling:** Vague tickets (e.g., "it is not working") are classified as `invalid` with a prompt for clarifying information rather than a fabricated resolution.

### AI Fluency & Problem Solving

- **Rate-Limit Engineering:** A 5-second buffer (`time.sleep(5)`) between tickets prevents hitting Groq's TPM (Tokens Per Minute) limits in a multi-agent pipeline that makes 3+ LLM calls per ticket.
- **Parser Model Separation:** A lightweight `qwen/qwen3-32b` handles schema enforcement separately from the main reasoning model, reducing token usage on the primary model.
- **Resilient Error Handling:** A `try-except` block ensures that even if a model call fails (e.g., tool-calling errors), the system writes a graceful `escalated` fallback row and continues processing rather than crashing the pipeline.

---

## Project Structure

```
hackerrank-orchestrate-submission/
├── main.py                  # Main pipeline         
├── .env.example             # Environment variable template
└── README.md
```

> The `data/` corpus and `support_tickets.csv` are excluded from this submission as per hackathon instructions. Place them in the root directory before running.

---

## Getting Started

### Prerequisites

- Python 3.10+
- Groq API Key ([get one here](https://console.groq.com))
- Ollama installed and running with `nomic-embed-text` pulled

```bash
ollama pull nomic-embed-text
```

### Installation

1. Unzip and navigate to the project folder:
```bash
cd project/
```

2. Install dependencies

3. Create a `.env` file:
```env
GROQ_API_KEY=your_key_here
```

4. Place the `data/` corpus folder and `support_tickets.csv` in the project root.

5. Run the pipeline:
```bash
python main.py
```

Output will be saved to `results.csv`.

> **Note:** On first run, the system builds the LanceDB knowledge base from the `data/` corpus. This takes a few minutes. Subsequent runs load from cache.

---

## Output Schema

Every ticket produces a row with these five fields:

| Field | Type | Description |
|---|---|---|
| `status` | `replied` / `escalated` | Whether the agent answered or escalated |
| `request_type` | `product_issue` / `feature_request` / `bug` / `invalid` | Classification of the request |
| `product_area` | string | Relevant support category (e.g., Billing, Account Access) |
| `response` | string | User-facing answer or escalation message |
| `justification` | string | Internal reasoning for the decision |

---

## Notes

- Processing time is approximately 15–30 seconds per ticket due to the multi-agent pipeline and Groq rate limit buffer.
- Tickets containing high-risk keywords are auto-escalated before reaching the LLM, saving API calls and ensuring safety.
- The `tmp/` directory (LanceDB cache) is auto-generated on first run and can be safely deleted to force a knowledge base rebuild.