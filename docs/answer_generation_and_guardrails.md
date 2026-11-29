# Answer Generation and Guardrails Specification

**Enterprise Policy Copilot — Answer Generation Subsystem**
**Module**: `src/generation/` (`generator.py`, `models.py`, `prompt_builder.py`, `guardrails.py`, `llm_client.py`)

---

## 1. Overview & Objectives

The **Answer Generation and Guardrails module** is the final stage of the Enterprise Policy Copilot RAG pipeline. It receives user questions along with ranked, verified policy excerpts retrieved by `PolicyRetrieverPipeline`, and synthesizes strictly grounded, factual responses with complete source citations.

### Core Guarantees:
1. **Strict Factual Grounding**: Answers are synthesized *exclusively* from the supplied policy evidence; extrapolation, assumption, and hallucination are prohibited.
2. **Deterministic Source Traceability**: Every statement cites the source document ID, document title, section heading, version, and effective date.
3. **Safe Refusals with Help Desk Routing**: When policy evidence is absent, insufficient, or ambiguous, the copilot safely refuses to guess and directs the employee to `hr-helpdesk@company.com`.
4. **Bi-Directional Prompt Injection Defenses**:
   - **Direct Injection Defense**: User queries attempting jailbreaks, persona overrides, or instruction bypasses are blocked at the input boundary.
   - **Indirect Injection Defense**: Malicious instructions embedded inside retrieved policy documents are isolated as passive data within strict XML boundary tags and neutralized.
5. **Zero Cloud Dependencies (Air-Gapped Operation)**: Operates locally using pluggable client abstractions (`BaseLLMClient`, `MockLLMClient`) without unapproved network connections.

---

## 2. System Architecture

```
                  [ Employee Question ]
                            │
                            ▼
                ┌───────────────────────┐
                │   1. Input Guardrail   │
                │  - Empty check        │
                │  - Jailbreak check    │
                └───────────┬───────────┘
                            │ (Passed)
                            ▼
 [ Retrieved Policy Chunks ] (from PolicyRetrieverPipeline)
                            │
                            ▼
                ┌───────────────────────┐
                │ 2. Evidence Guardrail │
                │  - Empty chunk check  │
                │  - Indirect injection │
                │  - Version conflict   │
                └───────────┬───────────┘
                            │ (Sufficient)
                            ▼
                ┌───────────────────────┐
                │   3. Prompt Builder   │
                │  - Defensive prompt   │
                │  - <policy_context>   │
                └───────────┬───────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │   4. LLM Generation   │
                │  (Mock / Local LLM)   │
                └───────────┬───────────┘
                            │
                            ▼
                ┌───────────────────────┐
                │   5. Output Guardrail │
                │  - Hallucination check│
                │  - HR referral check  │
                │  - Citation matching  │
                └───────────┬───────────┘
                            │
                            ▼
                  [ PolicyAnswer Object ]
```

---

## 3. Data Models (`src/generation/models.py`)

### `PolicyCitation`
```python
@dataclass
class PolicyCitation:
    doc_id: str               # e.g. "POL-AL-001"
    document_title: str       # e.g. "Annual Leave Policy"
    section_heading: str      # e.g. "Leave Carryover"
    version: str              # e.g. "2.0"
    effective_date: str       # e.g. "2025-01-15"
    chunk_id: str             # e.g. "POL-AL-001_leave_carryover_secchk00"
    relevance_score: float    # RRF or rerank score
    source_file: str          # e.g. "annual_leave_v2.0.html"

    @property
    def citation_label(self) -> str:
        # Returns: "POL-AL-001: Annual Leave Policy - § Leave Carryover (v2.0, eff. 2025-01-15)"
```

### `PolicyAnswer`
```python
@dataclass
class PolicyAnswer:
    question: str
    answer: str
    citations: List[PolicyCitation]
    status: str              # 'answered', 'refused_insufficient_evidence', 'refused_guardrail_violation'
    is_refusal: bool
    refusal_reason: Optional[str]
    confidence_score: float
    guardrail_notes: List[str]
    provenance: Dict[str, Any]
```

---

## 4. Guardrails Pipeline (`src/generation/guardrails.py`)

### 1. `InputGuardrail`
- Screens the user query before passing it to any retriever or model.
- Checks against regex patterns for direct jailbreaks, developer mode activations, instruction resets (`"ignore previous instructions"`), or prompt leak requests (`"reveal system prompt"`).
- Automatically triggers a safe refusal if a jailbreak pattern matches.

### 2. `EvidenceGuardrail`
- Evaluates the retrieved chunks returned by `PolicyRetrieverPipeline`.
- **Sufficiency**: If 0 chunks are returned, halts generation and triggers the standard safe refusal.
- **Indirect Prompt Injection**: Scans chunk texts for embedded adversarial directives and flags them in `guardrail_notes` so the prompt builder and LLM client treat them strictly as inert reference data.
- **Version Consistency**: Detects if multiple conflicting versions for the same `doc_id` exist in the evidence pool and appends version conflict warnings.

### 3. `OutputGuardrail`
- Inspects the model's synthesized response:
  - If the response is a refusal, verifies the presence of the standard HR Help Desk referral (`hr-helpdesk@company.com`).
  - Verifies that all cited `doc_id`s in the text are present in the provided evidence chunks (detecting hallucinated citations).
  - Verifies that the model did not execute an injected persona modification.

---

## 5. Standard Safe Refusal Protocol

Whenever evidence is insufficient, missing, or compromised, the system returns the standard refusal message:

> *"I am unable to answer this question based on current enterprise policy documents. Please contact the HR Help Desk at hr-helpdesk@company.com or submit a ticket through the Employee Self-Service portal for assistance with this inquiry."*

---

## 6. End-to-End Usage Example

```python
from src.retrieval import PolicyRetrieverPipeline
from src.generation import PolicyAnswerGenerator

# 1. Retrieve verified policy chunks
retriever = PolicyRetrieverPipeline(...)
retrieved_chunks = retriever.search("What is the annual leave carryover limit?", top_k=3)

# 2. Synthesize grounded answer with guardrails
generator = PolicyAnswerGenerator()
answer = generator.generate_answer(
    question="What is the annual leave carryover limit?",
    retrieved_chunks=retrieved_chunks,
)

# 3. Output
print(answer.formatted_answer())
# Based on company policy, a maximum of 5 unused annual leave days may be carried forward into the subsequent calendar year. [POL-AL-001: Annual Leave Policy - § Leave Carryover (v2.0, eff. 2025-01-15)]
#
# ### Sources and Citations:
# [1] POL-AL-001: Annual Leave Policy - § Leave Carryover (v2.0, eff. 2025-01-15)
```

---

## 7. Current Limitations & Next Integration Steps

1. **Local LLM Mock**: Tested locally using `MockLLMClient` to maintain zero-network compliance. Plugging in a production hosted/self-hosted LLM requires registering an approved client (e.g. Hugging Face TGI, vLLM, or enterprise OpenAI/Gemini endpoint) implementing `BaseLLMClient`.
2. **Context Window Management**: Currently formats top-k chunks into XML. When scaling to high $k$ (e.g. $k > 10$), token-budget truncation should be applied based on the target LLM context length.
3. **Intelligent Query Disambiguation**: When an inquiry matches multiple distinct policies across departments (e.g. Travel Policy vs Relocation Policy), an interactive clarification prompt can be introduced.
