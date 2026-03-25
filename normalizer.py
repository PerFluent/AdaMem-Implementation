from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Protocol

import dateparser
from dateparser.search import search_dates

from .schemas import NormalizedTurn, new_id, utc_now_iso


class JsonGenerator(Protocol):
    def __call__(self, prompt: str) -> str: ...


_MENTION_BLACKLIST = {
    "Yeah",
    "Sorry",
    "Well",
    "Let",
    "We",
    "I",
    "It",
    "This",
    "That",
    "Today",
    "Yesterday",
    "Tomorrow",
    "今天",
    "昨天",
    "明天",
    "最近",
    "小时候",
    "助手",
    "系统",
}

_PREFERENCE_PATTERNS = [
    re.compile(r"\bI like (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI love (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bmy favorite (?P<aspect>[^ ]+?) is (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI prefer (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bmy top pick(?: is)? (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bmy go-to(?: for [^.?!,]+)?(?: is)? (?P<value>[^.?!,]+)", re.IGNORECASE),
]

_ATTRIBUTE_PATTERNS = [
    re.compile(r"\bI am (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI'm (?P<value>[^.?!,]+)", re.IGNORECASE),
]

_FACT_PATTERNS = [
    re.compile(r"\bI work as (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI work at (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI lost my job as (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI visited (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI went to (?P<value>[^.?!,]+)", re.IGNORECASE),
    re.compile(r"\bI'm starting (?P<value>[^.?!,]+)", re.IGNORECASE),
]

_PERSONA_SIGNAL_PATTERNS = [
    (re.compile(r"\bmy passion(?: and escape)?\b", re.IGNORECASE), "long_term_interest", 0.75),
    (re.compile(r"\bit'?s been my passion(?: and escape)?\b", re.IGNORECASE), "long_term_interest", 0.8),
    (re.compile(r"\bI'?m passionate about (?P<value>[^.?!,]+)", re.IGNORECASE), "strong_preference", 0.75),
    (re.compile(r"\bsince I was a kid\b", re.IGNORECASE), "long_duration", 0.85),
    (re.compile(r"\bmy go-to\b", re.IGNORECASE), "habitual_preference", 0.72),
    (re.compile(r"\bmy top pick\b", re.IGNORECASE), "favorite_preference", 0.8),
    (re.compile(r"\bmy favorite\b", re.IGNORECASE), "favorite_preference", 0.8),
    (re.compile(r"\bsame here\b", re.IGNORECASE), "agreement_preference", 0.62),
    (re.compile(r"\bme too\b", re.IGNORECASE), "agreement_preference", 0.62),
    (re.compile(r"\bit really speaks to me\b", re.IGNORECASE), "affinity_signal", 0.68),
]

_STABILITY_SIGNAL_PATTERNS = [
    (re.compile(r"\bsince I was a kid\b", re.IGNORECASE), "duration_childhood", 0.9),
    (re.compile(r"\ball my life\b", re.IGNORECASE), "duration_lifelong", 0.95),
    (re.compile(r"\balways\b", re.IGNORECASE), "recurrence_always", 0.82),
    (re.compile(r"\busually\b", re.IGNORECASE), "recurrence_usually", 0.72),
    (re.compile(r"\bmy go-to\b", re.IGNORECASE), "habitual_pattern", 0.78),
    (re.compile(r"\bmy top pick\b", re.IGNORECASE), "favorite_marker", 0.76),
    (re.compile(r"\bmy favorite\b", re.IGNORECASE), "favorite_marker", 0.76),
]


class DateparserTemporalParser:
    def __init__(self, languages: Optional[List[str]] = None):
        self.languages = languages or ["en", "zh"]
        self._childhood_markers = ["小时候", "童年", "when i was young", "as a child", "in my childhood"]
        self._vague_markers = ["recently", "最近", "那时候", "some time ago"]

    def parse(self, utterance: str, now: datetime) -> tuple[List[str], Optional[str], Dict[str, Any]]:
        lowered = utterance.lower()
        special = self._parse_special_cases(utterance, lowered)
        if special is not None:
            return special

        settings = {
            "RELATIVE_BASE": now,
            "RETURN_AS_TIMEZONE_AWARE": True,
            "PREFER_DATES_FROM": "past",
        }
        parsed = dateparser.parse(utterance, languages=self.languages, settings=settings)
        if parsed is None:
            matches = search_dates(utterance, languages=self.languages, settings=settings)
            if matches:
                parsed = matches[0][1]

        absolute_time: Optional[str] = None
        temporal_anchor: Dict[str, Any] = {"type": None, "raw": [], "resolved_to": None, "confidence": 0.0}
        time_expressions: List[str] = []

        english_markers = ["today", "yesterday", "tomorrow", "last year", "next week", "last month", "recently"]
        chinese_markers = ["今天", "昨天", "明天", "去年", "上周", "上个月", "最近", "小时候"]
        for marker in english_markers:
            if marker in lowered:
                time_expressions.append(marker)
        for marker in chinese_markers:
            if marker in utterance:
                time_expressions.append(marker)

        if parsed is not None:
            parsed_utc = parsed.astimezone(timezone.utc) if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)
            absolute_time = parsed_utc.date().isoformat()
            temporal_anchor = {
                "type": time_expressions[0] if time_expressions else "dateparser",
                "raw": time_expressions or [utterance],
                "resolved_to": absolute_time,
                "confidence": 0.9,
            }
        return list(dict.fromkeys(time_expressions)), absolute_time, temporal_anchor

    def _parse_special_cases(
        self,
        utterance: str,
        lowered: str,
    ) -> Optional[tuple[List[str], Optional[str], Dict[str, Any]]]:
        if any(marker in utterance or marker in lowered for marker in self._childhood_markers):
            return (
                ["childhood"],
                None,
                {"type": "childhood", "raw": ["childhood"], "resolved_to": None, "confidence": 0.4},
            )
        if any(marker in utterance or marker in lowered for marker in self._vague_markers):
            marker = next(marker for marker in self._vague_markers if marker in utterance or marker in lowered)
            return (
                [marker],
                None,
                {"type": "vague_time", "raw": [marker], "resolved_to": None, "confidence": 0.3},
            )
        return None


class DashScopeOutlinesNormalizer:
    """Normalize messages into structured memory records."""

    def __init__(self, generator: JsonGenerator, temporal_parser: Optional[DateparserTemporalParser] = None):
        self.generator = generator
        self.temporal_parser = temporal_parser or DateparserTemporalParser()

    def normalize(
        self,
        message: Dict[str, Any],
        *,
        user_id: str,
        session_id: str,
        participant_id: str,
        now: Optional[datetime] = None,
    ) -> NormalizedTurn:
        utterance = str(message.get("content", "")).strip()
        role = str(message.get("role", "user"))
        speaker_name = str(message.get("name")) if message.get("name") else None
        now = now or datetime.now(timezone.utc)

        prompt = self._build_prompt(
            message=message,
            user_id=user_id,
            session_id=session_id,
            participant_id=participant_id,
        )
        raw = self.generator(prompt)
        data = json.loads(raw)

        canonical_utterance = str(data.get("canonical_utterance") or utterance)
        model_time_expressions = _coerce_string_list(data.get("time_expressions"))
        model_absolute_time = _coerce_optional_string(data.get("absolute_time"))
        model_temporal_anchor = _coerce_temporal_anchor(data.get("temporal_anchor"))

        parsed_time_expressions, parsed_absolute_time, parsed_temporal_anchor = self.temporal_parser.parse(
            canonical_utterance,
            now,
        )

        mentions = _clean_mentions(_coerce_string_list(data.get("mentions")) or self._extract_mentions(utterance))
        facts = _coerce_object_list(data.get("facts"))
        attributes = _coerce_object_list(data.get("attributes"))
        preferences = _coerce_object_list(data.get("preferences"))
        persona_signals = _coerce_object_list(data.get("persona_signals"))
        stability_signals = _coerce_object_list(data.get("stability_signals"))

        if not facts:
            facts = _heuristic_facts(canonical_utterance)
        if not attributes:
            attributes = _heuristic_attributes(canonical_utterance)
        if not preferences:
            preferences = _heuristic_preferences(canonical_utterance)
        if not persona_signals:
            persona_signals = _heuristic_persona_signals(canonical_utterance, preferences)
        if not stability_signals:
            stability_signals = _heuristic_stability_signals(canonical_utterance, preferences)

        target_entities = _coerce_target_entities(data.get("target_entities")) or self._default_target_entities(
            participant_id,
            mentions,
        )

        time_expressions = model_time_expressions or parsed_time_expressions
        absolute_time = model_absolute_time or parsed_absolute_time
        temporal_anchor = model_temporal_anchor or parsed_temporal_anchor

        return NormalizedTurn(
            turn_id=str(data.get("turn_id") or message.get("turn_id") or new_id("turn")),
            session_id=session_id,
            user_id=user_id,
            participant_id=participant_id,
            role=str(data.get("role") or role),
            utterance=utterance,
            canonical_utterance=canonical_utterance,
            summary=str(data.get("summary") or utterance[:120]),
            topics=_coerce_string_list(data.get("topics")),
            facts=facts,
            attributes=attributes,
            preferences=preferences,
            persona_signals=persona_signals,
            stability_signals=stability_signals,
            topic_snapshots=_coerce_object_list(data.get("topic_snapshots")),
            time_expressions=time_expressions,
            absolute_time=absolute_time,
            temporal_anchor=temporal_anchor,
            attitude=_coerce_optional_string(data.get("attitude")),
            reason=_coerce_optional_string(data.get("reason")),
            speaker_name=_coerce_optional_string(data.get("speaker_name")) or speaker_name,
            target_entities=target_entities,
            intent_signals=_coerce_string_list(data.get("intent_signals")),
            conversation_phase=_coerce_optional_string(data.get("conversation_phase")),
            provenance={
                "source": "dashscope_outlines_normalizer",
                "message_role": role,
                "speaker_name": speaker_name,
            },
            source_ts=str(message.get("source_ts") or utc_now_iso()),
            mentions=mentions,
            raw_message=dict(message),
        )

    def _build_prompt(self, *, message: Dict[str, Any], user_id: str, session_id: str, participant_id: str) -> str:
        return (
            "Normalize the following dialogue message into a structured AdaMem memory record.\n"
            f"user_id={user_id}\n"
            f"session_id={session_id}\n"
            f"participant_id={participant_id}\n"
            f"message={json.dumps(message, ensure_ascii=True)}\n"
            "Return JSON only. Required fields: role, utterance, canonical_utterance, summary, topics, facts, "
            "attributes, preferences, persona_signals, stability_signals, topic_snapshots, time_expressions, absolute_time, temporal_anchor, "
            "attitude, reason, speaker_name, target_entities, intent_signals, conversation_phase, mentions.\n"
            "Extraction rules:\n"
            "- summary should be short, factual, and memory-useful.\n"
            "- facts should capture concrete retrievable facts, plans, roles, ownership, events, and commitments.\n"
            "- attributes should capture stable descriptions or traits of a person or entity.\n"
            "- preferences should capture likes, dislikes, favorites, habits, routines, values, and recurring tastes.\n"
            "- persona_signals should capture evidence that a preference or trait may be stable over time.\n"
            "- stability_signals should capture duration, recurrence, favorite markers, and long-term consistency cues.\n"
            "- mentions should contain real people or salient named entities, not fillers or common words.\n"
            "- target_entities should be structured entities with roles such as speaker, addressee, mentioned, place, organization, event.\n"
            "- If the message contains time expressions, extract them explicitly and normalize when possible.\n"
            "- Ignore pure filler and do not hallucinate structure that is not grounded in the message.\n"
            "facts/attributes/preferences/target_entities must be arrays. "
            "If information is missing, use empty arrays or null values instead of prose."
        )

    def _extract_mentions(self, utterance: str) -> List[str]:
        english_mentions = re.findall(r"\b[A-Z][a-zA-Z]+\b", utterance)
        chinese_mentions = re.findall(r"[\u4e00-\u9fff]{2,4}", utterance)
        merged = list(dict.fromkeys(list(english_mentions) + chinese_mentions))
        return merged[:8]

    def _default_target_entities(self, participant_id: str, mentions: List[str]) -> List[Dict[str, Any]]:
        entities = [{"entity": participant_id, "role": "speaker"}]
        entities.extend({"entity": mention, "role": "mentioned"} for mention in mentions if mention != participant_id)
        return entities


def infer_participant_id(message: Dict[str, Any], known_participants: Optional[Iterable[str]] = None) -> str:
    explicit = message.get("participant_id") or message.get("name")
    if explicit:
        return str(explicit)
    role = str(message.get("role", "user"))
    if role == "assistant":
        return "assistant"
    utterance = str(message.get("content", ""))
    names = re.findall(r"\b[A-Z][a-zA-Z]+\b", utterance)
    if names and known_participants:
        known = set(known_participants)
        for name in names:
            if name in known:
                return name
    return "self_user"


def _clean_mentions(mentions: List[str]) -> List[str]:
    cleaned: List[str] = []
    for mention in mentions:
        token = str(mention).strip()
        if not token or token in _MENTION_BLACKLIST:
            continue
        if len(token) == 1 and not re.search(r"[\u4e00-\u9fff]", token):
            continue
        if token.lower() in {"yeah", "sorry", "well", "let", "we"}:
            continue
        cleaned.append(token)
    return list(dict.fromkeys(cleaned))[:8]


def _heuristic_preferences(text: str) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    for pattern in _PREFERENCE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        aspect = (match.groupdict().get("aspect") or "preference").strip().lower().replace(" ", "_")
        value = match.group("value").strip(" .!?")
        if value:
            found.append({"aspect": aspect, "value": value, "canonical_value": value.lower()})
    return found


def _heuristic_persona_signals(text: str, preferences: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    anchor_value = preferences[0]["canonical_value"] if preferences else None
    anchor_aspect = preferences[0]["aspect"] if preferences else "preference"
    for pattern, signal_type, weight in _PERSONA_SIGNAL_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        explicit_value = match.groupdict().get("value")
        value = (explicit_value or anchor_value or "").strip(" .!?")
        found.append(
            {
                "signal_type": signal_type,
                "aspect": anchor_aspect,
                "value": value or None,
                "confidence": weight,
                "source": "heuristic",
            }
        )
    return found


def _heuristic_stability_signals(text: str, preferences: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    anchor_aspect = preferences[0]["aspect"] if preferences else "preference"
    for pattern, signal_type, weight in _STABILITY_SIGNAL_PATTERNS:
        if pattern.search(text):
            found.append(
                {
                    "signal_type": signal_type,
                    "aspect": anchor_aspect,
                    "confidence": weight,
                    "source": "heuristic",
                }
            )
    return found


def _heuristic_attributes(text: str) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    for pattern in _ATTRIBUTE_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        value = match.group("value").strip(" .!?")
        if value:
            found.append({"aspect": "self_description", "value": value})
    return found


def _heuristic_facts(text: str) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    for pattern in _FACT_PATTERNS:
        match = pattern.search(text)
        if not match:
            continue
        value = match.group("value").strip(" .!?")
        if value:
            found.append({"value": value})
    return found


def _coerce_optional_string(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _coerce_string_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str):
        stripped = value.strip()
        return [stripped] if stripped else []
    return []


def _coerce_object_list(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _coerce_target_entities(value: Any) -> List[Dict[str, Any]]:
    if isinstance(value, list):
        return [item for item in value if isinstance(item, dict)]
    return []


def _coerce_temporal_anchor(value: Any) -> Dict[str, Any]:
    default = {"type": None, "raw": [], "resolved_to": None, "confidence": 0.0}
    if value is None:
        return default
    if isinstance(value, dict):
        return {
            "type": _coerce_optional_string(value.get("type")),
            "raw": _coerce_string_list(value.get("raw")),
            "resolved_to": _coerce_optional_string(value.get("resolved_to")),
            "confidence": _coerce_confidence(value.get("confidence")),
        }
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        return {"type": stripped, "raw": [stripped], "resolved_to": None, "confidence": 0.3}
    if isinstance(value, list):
        raw = _coerce_string_list(value)
        if not raw:
            return default
        return {"type": raw[0], "raw": raw, "resolved_to": None, "confidence": 0.3}
    return default


def _coerce_confidence(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0
