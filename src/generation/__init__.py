"""Answer Generation and Guardrails Module for Enterprise Policy Copilot."""

from src.generation.generator import PolicyAnswerGenerator
from src.generation.guardrails import (
    EvidenceGuardrail,
    GuardrailResult,
    InputGuardrail,
    OutputGuardrail,
)
from src.generation.llm_client import BaseLLMClient, MockLLMClient
from src.generation.models import (
    PolicyAnswer,
    PolicyCitation,
    RetrievedContextChunk,
)
from src.generation.prompt_builder import (
    DEFAULT_SYSTEM_PROMPT,
    STANDARD_REFUSAL_MESSAGE,
    PolicyPromptBuilder,
)

__all__ = [
    # Facade Generator
    "PolicyAnswerGenerator",
    # Data Models
    "PolicyAnswer",
    "PolicyCitation",
    "RetrievedContextChunk",
    # Prompts & Refusal Message
    "PolicyPromptBuilder",
    "DEFAULT_SYSTEM_PROMPT",
    "STANDARD_REFUSAL_MESSAGE",
    # LLM Clients
    "BaseLLMClient",
    "MockLLMClient",
    # Safety Guardrails
    "InputGuardrail",
    "EvidenceGuardrail",
    "OutputGuardrail",
    "GuardrailResult",
]
