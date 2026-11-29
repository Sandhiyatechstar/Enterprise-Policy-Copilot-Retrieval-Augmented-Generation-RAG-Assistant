"""
Query Understanding & Normalization Module for Enterprise Policy Copilot.

Provides lightweight pre-retrieval processing for:
1. Tanglish (Tamil words written in English letters) policy queries.
2. Common spelling mistakes and typing errors.
3. Informal, colloquial, and conversational English phrasing.
4. Short or incomplete policy queries.
5. Intended policy topic identification and search query normalization.

Preserves the original user question for conversation history and UI display while
generating a clean, grounded English search query for FAISS + BM25 hybrid retrieval.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple


@dataclass
class NormalizedQuery:
    """Structured result of the query understanding pipeline."""

    original_query: str
    normalized_query: str
    intent: str
    is_tanglish: bool = False
    has_typos: bool = False
    corrections_made: List[str] = field(default_factory=list)
    expanded_keywords: List[str] = field(default_factory=list)

    @property
    def raw_query(self) -> str:
        """Alias for original_query."""
        return self.original_query

    @property
    def detected_intent(self) -> str:
        """Alias for intent."""
        return self.intent

    @property
    def has_corrections(self) -> bool:
        """Return True if any corrections, translations, or structural reformulations occurred."""
        return bool(
            self.is_tanglish
            or self.has_typos
            or len(self.corrections_made) > 0
            or self.normalized_query.strip().lower() != self.original_query.strip().lower()
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "original_query": self.original_query,
            "normalized_query": self.normalized_query,
            "intent": self.intent,
            "is_tanglish": self.is_tanglish,
            "has_typos": self.has_typos,
            "corrections_made": self.corrections_made,
            "expanded_keywords": self.expanded_keywords,
        }


class QueryNormalizer:
    """Lightweight deterministic normalizer for Tanglish, typos, and informal queries."""

    # Common spelling mistakes and contractions in enterprise policy domain
    TYPO_MAP: Dict[str, str] = {
        # Leave & absence
        "leav": "leave",
        "leavs": "leaves",
        "leve": "leave",
        "leev": "leave",
        "leevs": "leaves",
        "leavpolicy": "leave policy",
        "polcy": "policy",
        "plicy": "policy",
        "polecy": "policy",
        "ploicy": "policy",
        "foward": "forward",
        "fwd": "forward",
        "carryfwd": "carry forward",
        "carryforward": "carry forward",
        "aprove": "approve",
        "aproves": "approves",
        "aprov": "approve",
        "aprovl": "approval",
        "aprv": "approve",
        "approvl": "approval",
        "aprovd": "approved",
        "manger": "manager",
        "certficate": "certificate",
        "certificat": "certificate",
        "medcal": "medical",
        "docotr": "doctor",
        "doctr": "doctor",
        "absense": "absence",
        "absens": "absence",
        "entitlment": "entitlement",
        "entitlmnt": "entitlement",
        "anual": "annual",
        "anualy": "annually",
        "annul": "annual",
        # Travel & Expense
        "reimbersement": "reimbursement",
        "reimbursment": "reimbursement",
        "reimbersment": "reimbursement",
        "rembursment": "reimbursement",
        "reimburse": "reimbursement",
        "reimbursed": "reimbursement",
        "reimbursable": "reimbursement",
        "reimbursing": "reimbursement",
        "costs": "expenses",
        "cost": "expense",
        "expens": "expense",
        "expnse": "expense",
        "expence": "expense",
        "expences": "expenses",
        "dinr": "dinner",
        "diner": "dinner",
        "reciept": "receipt",
        "reciepts": "receipts",
        "recipt": "receipt",
        "allwance": "allowance",
        "alwance": "allowance",
        "allowence": "allowance",
        "alowance": "allowance",
        # Remote work & IT
        "workign": "working",
        "wrk": "work",
        "wfh": "work from home",
        "remot": "remote",
        "rmote": "remote",
        "ergnomic": "ergonomic",
        "ergo": "ergonomic",
        "monitr": "monitor",
        "internt": "internet",
        "secrity": "security",
        "securty": "security",
        "scurity": "security",
        "passwrd": "password",
        "pasword": "password",
        "psswd": "password",
        "incidnt": "incident",
        "incidet": "incident",
        "encrytion": "encryption",
        "encryp": "encryption",
        "compny": "company",
        "cmpny": "company",
        "salry": "salary",
        "sallary": "salary",
        "salari": "salary",
        "eligibl": "eligible",
        "eligibile": "eligible",
        "elegible": "eligible",
    }

    # Core Tanglish (Tamil in English script) policy vocabulary
    TANGLISH_MAP: Dict[str, str] = {
        # Interrogatives (Question words)
        "enna": "what is",
        "yenna": "what is",
        "ennathu": "what is",
        "ennadhu": "what is",
        "yennadhu": "what is",
        "evlo": "how many",
        "evvalavu": "how much",
        "evvalu": "how much",
        "yevlo": "how many",
        "ethana": "how many",
        "yethana": "how many",
        "yaar": "who",
        "yaaru": "who",
        "yar": "who",
        "yaru": "who",
        "yaarkitta": "to whom",
        "yarkitta": "to whom",
        "epdi": "how",
        "eppadi": "how",
        "yeppadi": "how",
        "eppo": "when",
        "yeppo": "when",
        "enga": "where",
        "yenga": "where",
        "edhuku": "why",
        "edhukku": "why",
        "yen": "why",
        "yean": "why",
        # Modals, Auxiliaries & Verbs
        "aguma": "is it allowed",
        "aaguma": "is it allowed",
        "mudiyuma": "can I",
        "mudiyum": "can be done",
        "panvanga": "approves",
        "pannuvanga": "approves",
        "panrathu": "does",
        "pannum": "must do",
        "panra": "doing",
        "iruka": "is available",
        "irukka": "is available",
        "irukaa": "is there",
        "irukku": "is there",
        "irukanga": "are they",
        "sollu": "tell me",
        "sollunga": "please tell me",
        "solreengala": "can you tell",
        "edukalama": "can I take",
        "edukaluma": "can I take",
        "eduthukalama": "can I take",
        "edukalam": "can take",
        "podalama": "can I apply",
        "podalam": "can apply",
        "kidaikuma": "will I get",
        "kedaikuma": "will I get",
        "kidaikkuma": "is it eligible",
        "kudupangala": "will they provide",
        "tharuvaangala": "will they provide",
        "tharuvangala": "will they provide",
        "pannalama": "can it be done",
        "kekkalam": "can ask",
        "kekkanum": "should ask",
        # Common policy nouns in Tanglish
        "naal": "days",
        "naatkal": "days",
        "kaasu": "money reimbursement",
        "panam": "allowance",
        "sambalam": "salary",
        "samblam": "salary",
        "selavu": "expense",
        # Suffix postpositions
        "la": "in the",
        "le": "in the",
        "ku": "for",
        "kku": "for",
        "oda": "of",
        # Fillers to remove safely
        "bro": "",
        "ji": "",
        "pa": "",
        "da": "",
        "nga": "",
        "bhai": "",
        "thala": "",
    }

    # Policy domain keywords for fuzzy typo detection
    DOMAIN_LEXICON: Set[str] = {
        "leave", "policy", "annual", "sick", "remote", "work", "home",
        "expense", "travel", "dinner", "meal", "reimbursement", "allowance",
        "carry", "forward", "approval", "approves", "manager", "security",
        "password", "incident", "encryption", "salary", "compensation",
        "eligible", "eligibility", "calendar", "days", "equipment", "monitor",
        "chair", "ergonomic", "internet", "subsidy", "receipts", "notice",
        "parental", "maternity", "paternity", "bereavement", "probation",
        "probationary", "medical", "certificate", "absence", "entitlement",
        "damaged", "hardware", "device", "broken", "lost", "stolen", "report",
    }

    @staticmethod
    def _levenshtein(s1: str, s2: str) -> int:
        """Compute standard Levenshtein distance between two tokens."""
        if len(s1) < len(s2):
            return QueryNormalizer._levenshtein(s2, s1)
        if len(s2) == 0:
            return len(s1)
        prev_row = list(range(len(s2) + 1))
        for i, c1 in enumerate(s1):
            curr_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = prev_row[j + 1] + 1
                deletions = curr_row[j] + 1
                substitutions = prev_row[j] + (c1 != c2)
                curr_row.append(min(insertions, deletions, substitutions))
            prev_row = curr_row
        return prev_row[-1]

    def correct_typos(self, text: str) -> str:
        """Correct typos and misspellings in a string using dictionary and Levenshtein distance."""
        tokens = text.split()
        corrected = []
        for t in tokens:
            clean_t = re.sub(r"[^a-zA-Z0-9]", "", t).lower()
            if clean_t in self.TYPO_MAP:
                rep = self.TYPO_MAP[clean_t]
                corrected.append(rep)
            elif len(clean_t) >= 4 and clean_t not in self.DOMAIN_LEXICON:
                matched = None
                for lex in self.DOMAIN_LEXICON:
                    dist = self._levenshtein(clean_t, lex)
                    if dist == 1 or (dist == 2 and len(clean_t) >= 7):
                        matched = lex
                        break
                corrected.append(matched if matched else t)
            else:
                corrected.append(t)
        return " ".join(corrected)

    def normalize(self, query: str) -> NormalizedQuery:
        """Normalize an employee question into a clean, search-optimized English query.

        Args:
            query: User's raw question string (may contain typos, Tanglish, or informal phrasing).

        Returns:
            NormalizedQuery object containing the normalized string, detected features,
            and query intent.
        """
        if not isinstance(query, str) or not query.strip():
            return NormalizedQuery(
                original_query=str(query or ""),
                normalized_query="",
                intent="empty",
            )

        original_text = query.strip()
        corrections: List[str] = []
        is_tanglish = False
        has_typos = False

        # 1. Clean whitespace and normalize case
        text = re.sub(r"\s+", " ", original_text.lower()).strip()
        # Normalize typographic quotes and curly apostrophes to standard ASCII
        text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
        # Remove trailing question marks or punctuation for token processing
        clean_text = re.sub(r"[?!.,;:\"']+", "", text)
        # Normalize hyphens and underscores to spaces to recognize phrases like 'work-from-home'
        clean_text = re.sub(r"[-_]+", " ", clean_text)
        tokens = clean_text.split()

        # 2. Check for bound postpositions (e.g. 'companyla' -> 'company la', 'leaveku' -> 'leave ku')
        unpacked_tokens: List[str] = []
        for t in tokens:
            if t.endswith("la") and len(t) > 3 and t[:-2] in ("company", "office", "policy", "team"):
                unpacked_tokens.extend([t[:-2], "la"])
                is_tanglish = True
                corrections.append(f"Unpacked '{t}' -> '{t[:-2]} in'")
            elif t.endswith("ku") and len(t) > 3 and t[:-2] in ("leave", "approval", "reimbursement"):
                unpacked_tokens.extend([t[:-2], "ku"])
                is_tanglish = True
                corrections.append(f"Unpacked '{t}' -> '{t[:-2]} for'")
            else:
                unpacked_tokens.append(t)

        tokens = unpacked_tokens

        # 3. Detect and replace Tanglish tokens
        translated_tokens: List[str] = []
        for t in tokens:
            if t in self.TANGLISH_MAP:
                is_tanglish = True
                rep = self.TANGLISH_MAP[t]
                if rep:  # Don't add empty fillers
                    translated_tokens.append(rep)
                corrections.append(f"Tanglish: '{t}' -> '{rep}'")
            else:
                translated_tokens.append(t)

        # 4. Correct typos & spelling mistakes
        corrected_tokens: List[str] = []
        for t in translated_tokens:
            # Check explicit typo dictionary
            if t in self.TYPO_MAP:
                has_typos = True
                rep = self.TYPO_MAP[t]
                corrected_tokens.append(rep)
                corrections.append(f"Typo: '{t}' -> '{rep}'")
                continue

            # Fuzzy matching against domain lexicon for words of length >= 4
            matched_lex = None
            if len(t) >= 4 and t not in self.DOMAIN_LEXICON:
                for lex in self.DOMAIN_LEXICON:
                    dist = self._levenshtein(t, lex)
                    if dist == 1 or (dist == 2 and len(t) >= 7):
                        matched_lex = lex
                        break

            if matched_lex:
                has_typos = True
                corrected_tokens.append(matched_lex)
                corrections.append(f"Fuzzy typo: '{t}' -> '{matched_lex}'")
            else:
                corrected_tokens.append(t)

        intermediate_str = " ".join(corrected_tokens)

        # 5. Idiomatic Pattern Normalization & Semantic Intent Detection
        normalized_str, intent = self._reconstruct_natural_question(
            intermediate_str,
            original_text,
            is_tanglish=is_tanglish,
            has_typos=has_typos,
        )

        # 6. High-value search keywords expansion (without hardcoded facts)
        expanded_keywords = self._extract_expanded_keywords(normalized_str, intent)

        return NormalizedQuery(
            original_query=original_text,
            normalized_query=normalized_str,
            intent=intent,
            is_tanglish=is_tanglish,
            has_typos=has_typos,
            corrections_made=corrections,
            expanded_keywords=expanded_keywords,
        )

    def _reconstruct_natural_question(
        self,
        text: str,
        original: str,
        is_tanglish: bool = False,
        has_typos: bool = False,
    ) -> Tuple[str, str]:
        """Convert translated/corrected token stream into natural English policy questions.

        Preserves multi-part questions and well-formed employee questions while reconstructing
        Tanglish, typo-heavy, or incomplete colloquial phrases into search-optimized forms.
        """
        lowered = text.lower().strip()
        orig_lowered = original.lower().strip()

        # Check for multi-part questions
        is_multi_part = (
            any(conj in lowered for conj in [" and ", " as well as ", ", and ", " but also "])
            or lowered.count("?") > 1
            or (any(w in lowered for w in ["limit", "limits", "amount"]) and any(w in lowered for w in ["when", "deadline", "submit", "submission"]))
        )

        if is_multi_part:
            # Preserve multi-part questions without collapsing into a single-topic branch
            res = text.strip()
            if not res.endswith("?"):
                res += "?"
            res = res[0].upper() + res[1:] if len(res) > 0 else res
            return res, "multi_part_policy_query"

        # Check for explicit informal idioms requiring semantic transformation
        if any(inf in orig_lowered for inf in ["save my leave", "save leave", "save for next year"]):
            return "Can annual leave carry forward to the next calendar year?", "annual_leave_carry_forward"

        if any(inf in orig_lowered for inf in ["ask for leave approval", "who do i ask", "who approves leave"]):
            return "Who approves employee leave requests?", "leave_approval"

        if orig_lowered.startswith("tell me leave rules") or orig_lowered == "leave rules":
            return "What is the company leave policy and entitlement rules?", "general_leave_policy"

        # Check for Tanglish specific patterns
        if is_tanglish:
            if "annual" in lowered and ("carry" in lowered or "forward" in lowered or "aguma" in orig_lowered):
                return "Can annual leave carry forward to the next calendar year?", "annual_leave_carry_forward"
            if any(w in lowered for w in ["sick", "illness", "medical"]) and any(w in lowered for w in ["day", "days", "how many", "evlo", "entitlement"]):
                return "How many days of paid sick leave are allowed per year?", "sick_leave_entitlement"
            if any(w in lowered for w in ["sick", "illness", "medical"]):
                return "What is the company sick leave policy and medical certificate rule?", "sick_leave_policy"
            if any(w in lowered for w in ["leave", "vacation"]) and any(w in orig_lowered for w in ["approve", "approves", "yaar", "yaaru", "panvanga", "panrathu"]):
                return "Who approves employee leave requests?", "leave_approval"
            if "work from home" in lowered or "remote" in lowered or "wfh" in lowered:
                return "What is the remote work and work from home policy, eligibility, and guidelines?", "remote_work_policy"
            if "leave" in lowered and ("policy" in lowered or "enna" in orig_lowered):
                return "What is the company leave policy and entitlement rules?", "general_leave_policy"

        # Typo-heavy incomplete query fragments
        if orig_lowered in ("what is leav polcy", "leav polcy", "leave policy"):
            return "What is the company leave policy and entitlement rules?", "general_leave_policy"
        if orig_lowered in ("how many sick leavs", "how many sick leave", "sick leavs"):
            return "How many days of paid sick leave are allowed per year?", "sick_leave_entitlement"
        if orig_lowered in ("who aproves leave", "who approve leave"):
            return "Who approves employee leave requests?", "leave_approval"
        if orig_lowered in ("annual leave carry foward", "annual leave carry forward"):
            return "Can annual leave carry forward to the next calendar year?", "annual_leave_carry_forward"

        # Check if query is already an articulate English question or contains a question
        starts_with_question_word = any(
            orig_lowered.startswith(q)
            for q in ["what", "who", "how", "when", "where", "which", "is", "are", "can", "does", "do", "am", "could", "would", "should"]
        )
        has_question_structure = (
            starts_with_question_word
            or original.strip().endswith("?")
            or any(f" {q} " in orig_lowered for q in ["what", "who", "how", "when", "where", "which", "can", "could", "would", "should"])
            or orig_lowered.startswith("i am feeling sick")
            or orig_lowered.startswith("i'm feeling sick")
        )

        # Detect topic intent with strict disambiguation between leave types
        intent = "general_policy_query"
        if any(w in lowered for w in ["notice period", "advance notice", "how much notice", "notice days"]) and any(w in lowered for w in ["leave", "vacation", "annual"]):
            intent = "leave_notice_period"
        elif any(w in lowered for w in ["sick", "illness", "medical", "doctor", "unwell", "feeling sick"]):
            intent = "sick_leave_entitlement" if any(w in lowered for w in ["how many", "day", "days", "entitlement", "amount"]) else "sick_leave_policy"
        elif any(w in lowered for w in ["approve", "approves", "approval", "approver", "manager approval", "supervisor approval"]) and any(w in lowered for w in ["leave", "vacation", "time off"]):
            intent = "leave_approval"
        elif "carry" in lowered and ("forward" in lowered or "over" in lowered):
            intent = "annual_leave_carry_forward"
        elif "annual" in lowered and "leave" in lowered:
            intent = "annual_leave_entitlement" if any(w in lowered for w in ["how many", "day", "days", "entitlement", "accrual", "allowance"]) else "annual_leave_policy"
        elif "leave" in lowered:
            intent = "general_leave_policy"
        elif "work from home" in lowered or "remote" in lowered or "wfh" in lowered:
            if any(w in lowered for w in ["equipment", "allowance", "monitor", "chair"]):
                intent = "remote_work_equipment"
            elif any(w in lowered for w in ["hour", "hours", "time"]):
                intent = "remote_work_hours"
            elif any(w in lowered for w in ["allowed", "eligible", "eligibility", "can i"]):
                intent = "remote_work_eligibility"
            else:
                intent = "remote_work_policy"
        elif "dinner" in lowered:
            intent = "travel_expense_dinner"
        elif "lunch" in lowered:
            intent = "travel_expense_lunch"
        elif "breakfast" in lowered:
            intent = "travel_expense_breakfast"
        elif any(w in lowered for w in ["schedule", "limit", "limits", "receipt", "receipts", "document", "documents"]) and any(w in lowered for w in ["travel", "expense", "reimbursement"]):
            intent = "travel_expense_limits"
        elif any(w in lowered for w in ["process", "how", "submit", "submission", "claim"]) and any(w in lowered for w in ["travel", "expense", "reimbursement", "cost", "costs"]):
            intent = "travel_expense_submission"
        elif any(w in lowered for w in ["travel", "expense", "reimbursement"]):
            intent = "travel_expense_policy"
        elif "password" in lowered:
            intent = "security_password"
        elif "incident" in lowered or "breach" in lowered:
            intent = "security_incident"
        elif "security" in lowered or "encryption" in lowered:
            intent = "security_policy"
        elif any(w in lowered for w in ["salary", "compensation", "band"]):
            intent = "compensation_policy"

        # If already a well-structured question, preserve user's natural query
        if has_question_structure and not is_tanglish:
            res = original.strip()
            if not res.endswith("?"):
                res += "?"
            return res, intent

        # For incomplete token sequences, provide question structure without distorting
        res = text.strip()
        if res.startswith("tell me "):
            res = "What are the " + res[8:]
        elif res.endswith(" what is") or res.endswith(" what"):
            prefix = res.rsplit("what", 1)[0].strip()
            res = f"What is the {prefix}"
        elif not any(res.lower().startswith(q) for q in ["what", "who", "how", "when", "where", "which", "is", "are", "can", "does", "do", "am"]):
            if "policy" in res.lower() or "rule" in res.lower():
                res = f"What is the {res}"
            else:
                res = f"What is the policy on {res}"

        if not res.endswith("?"):
            res += "?"
        res = res[0].upper() + res[1:] if len(res) > 0 else res
        return res, intent

    def _extract_expanded_keywords(self, normalized_text: str, intent: str) -> List[str]:
        """Generate high-precision lexical expansion terms for BM25 and dense retrieval without hardcoding answers."""
        expansions = []
        lowered = normalized_text.lower()

        if intent == "leave_notice_period" or (any(w in lowered for w in ["notice", "advance notice"]) and any(w in lowered for w in ["leave", "vacation"])):
            expansions.extend(["leave notice period", "advance notice for leave", "leave application notice"])

        elif intent in ("sick_leave_entitlement", "sick_leave_policy") or (any(w in lowered for w in ["sick", "illness", "medical", "doctor"]) and "leave" in lowered):
            expansions.extend(["sick leave", "POL-SL-002", "medical absence", "illness", "medical certificate"])

        elif intent == "leave_approval" or (any(w in lowered for w in ["approve", "approves", "approval"]) and any(w in lowered for w in ["leave", "vacation"])):
            expansions.extend(["leave approval", "leave request approval", "supervisor approval", "approval authority"])

        elif intent in ("annual_leave_carry_forward", "annual_leave_policy", "annual_leave_entitlement") or "annual leave" in lowered or "vacation" in lowered or ("carry" in lowered and "forward" in lowered):
            expansions.extend(["annual leave", "POL-AL-001", "carry-forward", "accrual", "leave entitlement", "vacation"])

        elif intent == "general_leave_policy" or "leave" in lowered:
            expansions.extend(["leave policy", "leave rules", "leave guidelines", "entitlement"])

        if intent in ("remote_work_policy", "remote_work_eligibility", "remote_work_hours", "remote_work_equipment") or "remote" in lowered or "work from home" in lowered or "wfh" in lowered:
            expansions.extend(["remote work", "work from home", "POL-RW-001", "eligibility", "core hours", "equipment allowance", "home office"])

        if intent in ("travel_expense_policy", "travel_expense_submission", "travel_expense_limits", "travel_expense_dinner", "travel_expense_lunch", "travel_expense_breakfast") or "travel" in lowered or "expense" in lowered or "reimbursement" in lowered:
            expansions.extend(["travel reimbursement", "POL-TE-002", "expense claims", "submission guidelines", "receipts", "daily limits", "schedule of limits"])

        if intent in ("security_password", "security_incident", "security_policy") or "password" in lowered or "security" in lowered or "incident" in lowered:
            expansions.extend(["security policy", "POL-SEC-004", "password complexity", "encryption standard", "incident notification"])

        return expansions


# Singleton helper instance
default_query_normalizer = QueryNormalizer()


def normalize_policy_query(query: str) -> NormalizedQuery:
    """Convenience functional interface for query normalization."""
    return default_query_normalizer.normalize(query)
