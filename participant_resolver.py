from __future__ import annotations

import json
from typing import Iterable

from .llm_modules import StructuredLLMRouter
from .schemas import ParticipantResolution


class ParticipantResolver:
    def __init__(self, llm_router: StructuredLLMRouter):
        self.llm_router = llm_router

    def resolve(
        self,
        query: str,
        known_participants: Iterable[str],
        *,
        recent_turns: Iterable[dict] = (),
    ) -> ParticipantResolution:
        normalized_participants = list(dict.fromkeys(known_participants))
        payload = self.llm_router.generate(
            "resolver",
            schema=_resolver_schema(),
            prompt=self._build_prompt(
                query=query,
                known_participants=normalized_participants,
                recent_turns=list(recent_turns),
            ),
        )
        candidates = [str(item) for item in payload.get("candidates", []) if item]
        resolved_participant = str(payload.get("resolved_participant") or "").strip() or None
        if resolved_participant and resolved_participant not in candidates:
            candidates.insert(0, resolved_participant)
        return ParticipantResolution(
            resolved_participant=resolved_participant,
            candidates=candidates,
            is_ambiguous=bool(payload.get("is_ambiguous", False)),
            confidence=float(payload.get("confidence", 0.0) or 0.0),
            reason=str(payload.get("reason") or "") or None,
            resolution_mode=str(payload.get("resolution_mode") or "unknown"),
            pronoun_type=str(payload.get("pronoun_type") or "") or None,
            target_conflicts=[str(item) for item in payload.get("target_conflicts", []) if item],
        )

    def _build_prompt(self, *, query: str, known_participants: list[str], recent_turns: list[dict]) -> str:
        aliases = {
            "self_user": ["我", "我自己", "我的", "I", "me", "my", "mine"],
            "assistant": ["你", "你们", "助手", "系统", "AI", "assistant", "you", "your"],
            "third_party_pronouns": ["他", "她", "他们", "她们", "对方", "那个人", "he", "she", "they", "them"],
        }
        return (
            "Resolve the target participant for the query in an AdaMem conversation.\n"
            "Return JSON only.\n"
            f"query={query}\n"
            f"known_participants={json.dumps(known_participants, ensure_ascii=False)}\n"
            f"recent_turns={json.dumps(recent_turns[:8], ensure_ascii=False)}\n"
            f"role_aliases={json.dumps(aliases, ensure_ascii=False)}\n"
            "Task:\n"
            "- Identify who the query is asking about.\n"
            "- Use recent_turns to resolve pronouns and elliptical references.\n"
            "- Output the most likely participant and an ordered candidate list.\n"
            "Guidelines:\n"
            "- Prefer self_user for first-person references such as 我, I, me, my.\n"
            "- Prefer assistant only for direct second-person references to the system itself.\n"
            "- Prefer named participants when the query mentions a concrete name.\n"
            "- For third-person mentions such as 他/她/they, use recent_turns to infer the referent.\n"
            "- Do not treat fillers or common words like Yeah, Sorry, Well, We, Let, Contemporary as participants.\n"
            "- If the target is uncertain, return ordered candidates, set is_ambiguous=true, and explain why.\n"
            "- resolution_mode must be one of self, assistant, named, ambiguous, unresolved.\n"
            "- pronoun_type should be one of first_person, second_person, third_person, named, none when applicable.\n"
        )


def _resolver_schema() -> dict:
    return {
        "type": "object",
        "properties": {
            "resolved_participant": {"type": ["string", "null"]},
            "candidates": {"type": "array", "items": {"type": "string"}},
            "is_ambiguous": {"type": "boolean"},
            "confidence": {"type": "number"},
            "reason": {"type": ["string", "null"]},
            "resolution_mode": {"type": "string"},
            "pronoun_type": {"type": ["string", "null"]},
            "target_conflicts": {"type": "array", "items": {"type": "string"}},
        },
        "required": [
            "candidates",
            "is_ambiguous",
            "confidence",
            "resolution_mode",
            "target_conflicts",
        ],
        "additionalProperties": True,
    }
