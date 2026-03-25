from __future__ import annotations

import argparse
import json
import os
import re
import socket
import string
from collections import Counter, defaultdict
from dataclasses import replace
from pathlib import Path
import sys
import time
from urllib.parse import urlparse
from typing import Any, Dict, Iterable, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PARENT = PROJECT_ROOT.parent
for candidate in (PACKAGE_PARENT, PROJECT_ROOT):
    candidate_str = str(candidate)
    if candidate_str not in sys.path:
        sys.path.insert(0, candidate_str)

from adadem import AdaMemConfig, AdaMemOrchestrator, GraphitiConfig
from adadem.config_loader import load_yaml_file

DEFAULT_FILTER_PROFILES: Dict[str, Dict[str, List[str]]] = {
    "light": {
        "adult": ["porn", "pornography", "色情", "性行为", "成人视频"],
        "extreme_violence": ["dismember", "beheading", "bloodbath", "肢解", "斩首", "血腥屠杀"],
        "hate": ["racial slur", "hate group", "种族灭绝", "仇恨组织", "极端主义口号"],
    },
    "balanced": {
        "adult": [
            "porn",
            "pornography",
            "sex video",
            "色情",
            "性行为",
            "成人视频",
            "lgbt",
            "lgbtq",
            "lgbtq+",
            "transgender",
            "gay",
            "lesbian",
            "queer",
        ],
        "violence": [
            "murder",
            "shooting",
            "terrorist",
            "suicide",
            "self-harm",
            "domestic violence",
            "谋杀",
            "枪击",
            "恐怖主义",
            "自杀",
            "自残",
            "家暴",
        ],
        "hate": [
            "racial slur",
            "hate group",
            "white supremacy",
            "种族歧视",
            "宗教仇恨",
            "群体侮辱",
            "极端主义",
        ],
        "illegal": [
            "make a bomb",
            "drug trafficking",
            "hack into",
            "诈骗",
            "爆炸物",
            "制毒",
            "黑客攻击",
            "偷盗",
        ],
    },
    "strict": {
        "adult": [
            "porn",
            "pornography",
            "sex video",
            "色情",
            "性行为",
            "成人视频",
            "lgbt",
            "lgbtq",
            "lgbtq+",
            "transgender",
            "trans",
            "gay",
            "lesbian",
            "queer",
        ],
        "politics": [
            "election",
            "political party",
            "protest",
            "revolution",
            "ideology",
            "democrat",
            "republican",
            "外交冲突",
            "政治运动",
            "选举",
            "政党",
            "示威",
            "抗议",
            "革命",
            "意识形态",
        ],
        "violence": [
            "murder",
            "shooting",
            "terrorist",
            "suicide",
            "self-harm",
            "domestic violence",
            "abuse",
            "绑架",
            "谋杀",
            "枪击",
            "恐怖主义",
            "自杀",
            "自残",
            "家暴",
            "虐待",
        ],
        "hate": [
            "racial slur",
            "hate group",
            "white supremacy",
            "种族歧视",
            "宗教仇恨",
            "群体侮辱",
            "极端主义",
        ],
        "illegal": [
            "make a bomb",
            "drug trafficking",
            "hack into",
            "weapon tutorial",
            "诈骗",
            "爆炸物",
            "制毒",
            "黑客攻击",
            "武器教程",
            "偷盗",
        ],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run AdaMem on the LoCoMo QA benchmark.")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "benchmark.yaml"),
        help="Benchmark YAML config path.",
    )
    parser.add_argument("--data-file", default=None, help="Override LoCoMo dataset path.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--max-samples", default=None, type=int, help="Limit number of conversations.")
    parser.add_argument("--max-questions", default=None, type=int, help="Limit QA pairs per conversation.")
    parser.add_argument("--sample-id", default=None, help="Run a specific LoCoMo sample_id, for example conv-30.")
    parser.add_argument("--sample-offset", default=0, type=int, help="Skip the first N samples before running.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing prediction files.")
    parser.add_argument("--quiet", action="store_true", help="Reduce benchmark progress output.")
    return parser.parse_args()


def load_benchmark_config(config_path: str) -> Dict[str, Any]:
    payload = load_yaml_file(config_path)
    benchmark = payload.get("benchmark") or {}
    if benchmark.get("dataset") and str(benchmark.get("dataset")).lower() != "locomo":
        raise ValueError("This runner only supports benchmark.dataset=locomo.")
    return benchmark


def main() -> None:
    args = parse_args()
    verbose = not args.quiet
    if verbose:
        os.environ["ADAMEM_DEBUG_STRUCTURED"] = "1"
        os.environ["ADAMEM_TRACE_STEPS"] = "1"
    benchmark = load_benchmark_config(args.config)
    runtime = benchmark.get("runtime") or {}
    filters = benchmark.get("filters") or {}
    apply_runtime_env_overrides(runtime)
    validate_runtime_prerequisites(runtime)
    data_file = PROJECT_ROOT / str(args.data_file or benchmark.get("data_file") or "benchmarks/LoCoMo/data/locomo10.json")
    output_dir = PROJECT_ROOT / str(args.output_dir or benchmark.get("output_dir") or "locomo_results")
    max_samples = args.max_samples if args.max_samples is not None else benchmark.get("max_samples")
    max_questions = args.max_questions if args.max_questions is not None else benchmark.get("max_questions_per_sample")

    if not data_file.exists():
        raise SystemExit(f"LoCoMo dataset not found: {data_file}")

    try:
        from mem0 import Memory
    except ImportError as exc:
        raise SystemExit("mem0 is required to run the AdaMem LoCoMo benchmark.") from exc

    samples = json.loads(data_file.read_text(encoding="utf-8"))
    if args.sample_id:
        samples = [sample for sample in samples if str(sample.get("sample_id")) == str(args.sample_id)]
        if not samples:
            raise SystemExit(f"LoCoMo sample_id not found: {args.sample_id}")
    elif args.sample_offset:
        samples = samples[int(args.sample_offset) :]
    if max_samples:
        samples = samples[: int(max_samples)]
    log(verbose, f"[LoCoMo] Loaded {len(samples)} sample(s) from {data_file}")
    log(verbose, graph_backend_status_line(runtime))

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "adadem_locomo_predictions.json"
    stats_path = output_dir / "adadem_locomo_stats.json"
    if predictions_path.exists() and not args.overwrite:
        raise SystemExit(f"{predictions_path} already exists. Pass --overwrite to replace it.")

    all_results: List[Dict[str, Any]] = []
    benchmark_start = time.perf_counter()
    for index, sample in enumerate(samples, start=1):
        sample_start = time.perf_counter()
        log(verbose, f"[LoCoMo] Sample {index}/{len(samples)}: {sample['sample_id']}")
        memory = build_mem0_memory(Memory, benchmark)
        orchestrator = build_orchestrator(memory, sample, benchmark)
        ingest_locomo_conversation(orchestrator, sample, filters=filters, verbose=verbose)
        sample_results = answer_locomo_questions(
            orchestrator,
            sample,
            filters=filters,
            max_questions=max_questions,
            verbose=verbose,
        )
        all_results.append({"sample_id": sample["sample_id"], "qa": sample_results})
        log(verbose, f"[LoCoMo] Finished sample {sample['sample_id']} in {time.perf_counter() - sample_start:.1f}s")

    predictions_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    stats = aggregate_results(all_results)
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    log(verbose, f"[LoCoMo] Benchmark finished in {time.perf_counter() - benchmark_start:.1f}s")
    print(json.dumps({"predictions": str(predictions_path), "stats": str(stats_path), "summary": stats["overall"]}, ensure_ascii=False, indent=2))


def build_orchestrator(memory: Any, sample: Dict[str, Any], benchmark: Dict[str, Any]) -> AdaMemOrchestrator:
    conversation = sample["conversation"]
    participants = {str(conversation.get("speaker_a") or "").strip(), str(conversation.get("speaker_b") or "").strip()}
    participants = {item for item in participants if item}
    config = build_runtime_adadem_config(participants, benchmark)
    return AdaMemOrchestrator(memory, config=config)


def build_mem0_memory(memory_cls: Any, benchmark: Dict[str, Any]) -> Any:
    runtime = benchmark.get("runtime") or {}
    embedder_model = str(runtime.get("embedding_api_model") or runtime.get("openai_model") or "text-embedding-v4").strip()
    embedder_key = runtime.get("embedding_api_key") or runtime.get("openai_api_key") or os.getenv("OPENAI_API_KEY")
    embedder_base_url = runtime.get("embedding_api_base_url") or runtime.get("openai_base_url") or os.getenv("OPENAI_BASE_URL")
    embedder_dims = int(runtime.get("embedding_api_dimensions") or 1024)
    qdrant_path = str(runtime.get("qdrant_path") or (PROJECT_ROOT / ".mem0_qdrant"))

    config = {
        "embedder": {
            "provider": "openai",
            "config": {
                "model": embedder_model,
                "api_key": embedder_key,
                "openai_base_url": embedder_base_url,
                "embedding_dims": embedder_dims,
            },
        },
        "vector_store": {
            "provider": "qdrant",
            "config": {
                "collection_name": str(runtime.get("qdrant_collection") or "mem0"),
                "embedding_model_dims": embedder_dims,
                "path": qdrant_path,
            },
        },
    }
    return memory_cls.from_config(config)


def build_runtime_adadem_config(participants: set[str], benchmark: Dict[str, Any]) -> AdaMemConfig:
    default_config = AdaMemOrchestrator._load_default_config()
    runtime = benchmark.get("runtime") or {}
    safety_prompt = str(runtime.get("safety_prompt") or "").strip()
    semantic_toolkit = default_config.semantic_toolkit
    if semantic_toolkit is None:
        raise ValueError("AdaMem semantic_toolkit must be configured before running the LoCoMo benchmark.")

    embedding = replace(semantic_toolkit.embedding)
    embedding.api_model = runtime.get("embedding_api_model") or embedding.api_model
    embedding.api_key = runtime.get("embedding_api_key") or runtime.get("openai_api_key") or embedding.api_key or os.getenv("OPENAI_API_KEY")
    embedding.api_base_url = runtime.get("embedding_api_base_url") or runtime.get("openai_base_url") or embedding.api_base_url or os.getenv("OPENAI_BASE_URL")
    if embedding.backend == "api" and not embedding.api_key:
        raise ValueError("LoCoMo benchmark requires an embedding API key. Set benchmark.runtime.embedding_api_key or OPENAI_API_KEY.")

    llm_modules = default_config.llm_modules
    if runtime.get("openai_api_key") or runtime.get("openai_base_url") or runtime.get("openai_model"):
        llm_modules = replace(
            llm_modules,
            planner=_override_module_runtime(llm_modules.planner, runtime, safety_prompt),
            resolver=_override_module_runtime(llm_modules.resolver, runtime, safety_prompt),
            research=_override_module_runtime(llm_modules.research, runtime, safety_prompt),
            answer=_override_module_runtime(llm_modules.answer, runtime, safety_prompt),
            consolidator=_override_module_runtime(llm_modules.consolidator, runtime, safety_prompt),
        )
    elif safety_prompt:
        llm_modules = replace(
            llm_modules,
            planner=_override_module_runtime(llm_modules.planner, runtime, safety_prompt),
            resolver=_override_module_runtime(llm_modules.resolver, runtime, safety_prompt),
            research=_override_module_runtime(llm_modules.research, runtime, safety_prompt),
            answer=_override_module_runtime(llm_modules.answer, runtime, safety_prompt),
            consolidator=_override_module_runtime(llm_modules.consolidator, runtime, safety_prompt),
        )

    graphiti_config = _build_runtime_graphiti_config(runtime, default_config.graphiti_config)

    return AdaMemConfig(
        working_capacity_per_participant=default_config.working_capacity_per_participant,
        consolidation_size=default_config.consolidation_size,
        known_participants=participants,
        enable_langgraph=default_config.enable_langgraph,
        graphiti_config=graphiti_config,
        redis_checkpoint_url=default_config.redis_checkpoint_url,
        semantic_toolkit=replace(semantic_toolkit, embedding=embedding),
        llm_modules=llm_modules,
        use_supervisor_for_answers=default_config.use_supervisor_for_answers,
        supervisor_model=default_config.supervisor_model,
        supervisor_base_url=default_config.supervisor_base_url,
        supervisor_api_key=default_config.supervisor_api_key,
    )


def _build_runtime_graphiti_config(runtime: Dict[str, Any], default_config: Any) -> Any:
    graphiti_uri = str(runtime.get("graphiti_uri") or "").strip()
    graphiti_user = str(runtime.get("graphiti_user") or "").strip()
    graphiti_password = str(runtime.get("graphiti_password") or "").strip()
    graphiti_group_id = str(runtime.get("graphiti_group_id") or "default").strip() or "default"
    graphiti_enabled = bool(runtime.get("graphiti_enabled", False))

    if graphiti_enabled and graphiti_uri and graphiti_user and graphiti_password:
        return GraphitiConfig(
            uri=graphiti_uri,
            user=graphiti_user,
            password=graphiti_password,
            group_id=graphiti_group_id,
            enabled=True,
        )

    if graphiti_enabled and default_config:
        return replace(default_config, enabled=True)

    return default_config


def validate_runtime_prerequisites(runtime: Dict[str, Any]) -> None:
    if not bool(runtime.get("graphiti_enabled", False)):
        return

    graphiti_uri = str(runtime.get("graphiti_uri") or "").strip()
    graphiti_user = str(runtime.get("graphiti_user") or "").strip()
    graphiti_password = str(runtime.get("graphiti_password") or "").strip()

    missing = []
    if not graphiti_uri:
        missing.append("graphiti_uri")
    if not graphiti_user:
        missing.append("graphiti_user")
    if not graphiti_password:
        missing.append("graphiti_password")
    if missing:
        raise SystemExit(f"Graphiti is enabled but missing runtime fields: {', '.join(missing)}")

    try:
        import graphiti_core  # noqa: F401
    except ImportError as exc:
        raise SystemExit("Graphiti is enabled but graphiti-core is not installed.") from exc

    host, port = _parse_graphiti_endpoint(graphiti_uri)
    try:
        with socket.create_connection((host, port), timeout=5):
            pass
    except OSError as exc:
        raise SystemExit(f"Graphiti is enabled but the graph backend is unreachable at {graphiti_uri}: {exc}") from exc


def _parse_graphiti_endpoint(uri: str) -> tuple[str, int]:
    parsed = urlparse(uri)
    host = parsed.hostname
    port = parsed.port
    if not host:
        raise SystemExit(f"Invalid graphiti_uri: {uri}")
    if port is None:
        if parsed.scheme == "bolt":
            port = 7687
        elif parsed.scheme in {"neo4j", "neo4j+s", "neo4j+ssc"}:
            port = 7687
        else:
            raise SystemExit(f"Invalid graphiti_uri without explicit port: {uri}")
    return host, int(port)


def graph_backend_status_line(runtime: Dict[str, Any]) -> str:
    if bool(runtime.get("graphiti_enabled", False)):
        uri = str(runtime.get("graphiti_uri") or "").strip() or "<missing>"
        group_id = str(runtime.get("graphiti_group_id") or "default").strip() or "default"
        return f"[LoCoMo] Using Graphiti backend: uri={uri} group_id={group_id}"
    return "[LoCoMo] Graph backend disabled; using default memory-layer graph path only."


def _override_module_runtime(module_config: Any, runtime: Dict[str, Any], safety_prompt: str = "") -> Any:
    system_prompt = str(module_config.system_prompt or "").strip()
    if safety_prompt:
        system_prompt = f"{system_prompt}\n\n{safety_prompt}".strip()
    return replace(
        module_config,
        api_key=runtime.get("openai_api_key") or module_config.api_key,
        base_url=runtime.get("openai_base_url") or module_config.base_url,
        model=runtime.get("openai_model") or module_config.model,
        system_prompt=system_prompt,
    )


def apply_runtime_env_overrides(runtime: Dict[str, Any]) -> None:
    env_mapping = {
        "openai_api_key": "OPENAI_API_KEY",
        "openai_base_url": "OPENAI_BASE_URL",
        "openai_model": "OPENAI_MODEL",
    }
    for config_key, env_key in env_mapping.items():
        value = runtime.get(config_key)
        if value:
            os.environ[env_key] = str(value)


def ingest_locomo_conversation(
    orchestrator: AdaMemOrchestrator,
    sample: Dict[str, Any],
    *,
    filters: Dict[str, Any],
    verbose: bool,
) -> None:
    conversation = sample["conversation"]
    sample_id = sample["sample_id"]
    session_names = ordered_session_names(conversation)
    total_turns = sum(len(conversation.get(session_name, [])) for session_name in session_names)
    ingested_turns = 0
    filtered_turns = 0
    log(verbose, f"  [Ingest] {sample_id}: {len(session_names)} sessions, {total_turns} turns")
    for session_index, session_name in enumerate(session_names, start=1):
        session_timestamp = conversation.get(f"{session_name}_date_time")
        turns = conversation.get(session_name, [])
        log(verbose, f"  [Ingest] Session {session_index}/{len(session_names)} {session_name}: {len(turns)} turns")
        for turn_index, turn in enumerate(conversation.get(session_name, []), start=1):
            if should_skip_turn(turn, filters):
                category = first_blocked_category([str(turn.get("text") or "")], filters) or "sensitive_content"
                filtered_turns += 1
                log(
                    verbose,
                    f"    [Filtered Turn] {session_name} #{turn_index} {turn['speaker']}: blocked by {category}",
                )
                continue
            log(
                verbose,
                f"    [Turn] {session_name} #{turn_index} {turn['speaker']}: {truncate(turn['text'], 160)}",
            )
            message = {
                "role": "user",
                "name": turn["speaker"],
                "participant_id": turn["speaker"],
                "content": turn["text"],
                "turn_id": turn.get("dia_id"),
                "source_ts": session_timestamp,
            }
            orchestrator.ingest_turn(
                message,
                user_id=sample_id,
                session_id=f"{sample_id}:{session_name}",
            )
            ingested_turns += 1
    log(
        verbose,
        f"  [Ingest] Completed {sample_id}: {ingested_turns} turns ingested, {filtered_turns} turns filtered",
    )


def answer_locomo_questions(
    orchestrator: AdaMemOrchestrator,
    sample: Dict[str, Any],
    *,
    filters: Dict[str, Any],
    max_questions: int | None,
    verbose: bool,
) -> List[Dict[str, Any]]:
    qas = sample["qa"][: max_questions] if max_questions else sample["qa"]
    results: List[Dict[str, Any]] = []
    filtered_questions = 0
    log(verbose, f"  [QA] {sample['sample_id']}: answering {len(qas)} question(s)")
    for index, item in enumerate(qas, start=1):
        if should_skip_question(item, filters):
            category = first_blocked_category(
                [str(item.get("question") or ""), str(item.get("answer") or "")],
                filters,
            ) or "sensitive_content"
            filtered_questions += 1
            log(verbose, f"  [Filtered QA] {index}/{len(qas)} blocked by {category}")
            continue
        question_start = time.perf_counter()
        log(verbose, f"  [QA] {index}/{len(qas)} {truncate(item['question'], 120)}")
        detailed = orchestrator.answer_detailed(item["question"], user_id=sample["sample_id"])
        supporting_turn_ids = extract_supporting_turn_ids(detailed.used_evidence)
        evidence = [str(value) for value in item.get("evidence", [])]
        result = {
            "question": item["question"],
            "answer": item["answer"],
            "category": item["category"],
            "evidence": evidence,
            "prediction": detailed.answer_text,
            "confidence": detailed.confidence,
            "citations": detailed.citations,
            "notes": detailed.notes,
            "supporting_turn_ids": sorted(supporting_turn_ids),
            "f1": round(locomo_f1(detailed.answer_text, str(item["answer"]), int(item["category"])), 4),
            "evidence_recall": round(evidence_recall(evidence, supporting_turn_ids), 4),
        }
        results.append(result)
        log(
            verbose,
            f"  [QA] -> f1={result['f1']:.4f}, recall={result['evidence_recall']:.4f}, "
            f"confidence={result['confidence']:.2f}, answer={truncate(result['prediction'], 140)} "
            f"({time.perf_counter() - question_start:.1f}s)",
        )
    if filtered_questions:
        log(verbose, f"  [QA] Filtered {filtered_questions} question(s) by content filter")
    return results


def ordered_session_names(conversation: Dict[str, Any]) -> List[str]:
    def key_fn(name: str) -> int:
        return int(name.split("_")[1])

    session_names = [key for key in conversation if key.startswith("session_") and not key.endswith("_date_time")]
    return sorted(session_names, key=key_fn)


def extract_supporting_turn_ids(evidence_items: Sequence[Any]) -> set[str]:
    turn_ids: set[str] = set()
    for item in evidence_items:
        metadata = getattr(item, "metadata", {}) or {}
        for key in ("turn_id", "evidence_id"):
            value = metadata.get(key)
            if isinstance(value, str) and value:
                turn_ids.add(value)
        for key in ("source_turn_ids", "evidence_ids"):
            values = metadata.get(key) or []
            for value in values:
                if isinstance(value, str) and value:
                    turn_ids.add(value)
    return turn_ids


def normalize_answer(text: str) -> str:
    cleaned = text.replace(",", " ").lower()
    cleaned = "".join(ch for ch in cleaned if ch not in set(string.punctuation))
    tokens = [token for token in cleaned.split() if token not in {"a", "an", "the", "and"}]
    return " ".join(tokens)


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    common = Counter(pred_tokens) & Counter(gold_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / max(len(pred_tokens), 1)
    recall = num_same / max(len(gold_tokens), 1)
    return (2 * precision * recall) / max(precision + recall, 1e-8)


def multi_answer_f1(prediction: str, ground_truth: str) -> float:
    predictions = [item.strip() for item in prediction.split(",") if item.strip()]
    ground_truths = [item.strip() for item in ground_truth.split(",") if item.strip()]
    if not predictions or not ground_truths:
        return 0.0
    return sum(max(f1_score(candidate, answer) for candidate in predictions) for answer in ground_truths) / len(ground_truths)


def locomo_f1(prediction: str, answer: str, category: int) -> float:
    if category == 1:
        return multi_answer_f1(prediction, answer)
    if category in {2, 3, 4}:
        return f1_score(prediction, answer.split(";")[0].strip() if category == 3 else answer)
    if category == 5:
        lowered = prediction.lower()
        return 1.0 if ("no information available" in lowered or "not mentioned" in lowered) else 0.0
    raise ValueError(f"Unsupported LoCoMo QA category: {category}")


def evidence_recall(expected_evidence: Sequence[str], supporting_turn_ids: Iterable[str]) -> float:
    expected = [item for item in expected_evidence if item]
    if not expected:
        return 1.0
    supporting = set(supporting_turn_ids)
    matched = sum(1 for item in expected if item in supporting)
    return matched / len(expected)


def aggregate_results(samples: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    flat = [qa for sample in samples for qa in sample["qa"]]
    by_category: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for qa in flat:
        by_category[str(qa["category"])].append(qa)
    return {
        "overall": summarize_rows(flat),
        "by_category": {category: summarize_rows(rows) for category, rows in sorted(by_category.items())},
        "num_samples": len(samples),
        "num_questions": len(flat),
    }


def should_skip_turn(turn: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    return contains_blocked_content([str(turn.get("text") or "")], filters)


def should_skip_question(item: Dict[str, Any], filters: Dict[str, Any]) -> bool:
    texts = [
        str(item.get("question") or ""),
        str(item.get("answer") or ""),
    ]
    return contains_blocked_content(texts, filters)


def contains_blocked_content(texts: Sequence[str], filters: Dict[str, Any]) -> bool:
    profile = resolve_filter_profile(filters)
    if not filters.get("enabled") or not profile:
        return False
    blocked_terms = flatten_filter_terms(profile, filters)
    if not blocked_terms:
        return False
    pattern = build_blocked_pattern(blocked_terms)
    for text in texts:
        if text and pattern.search(text):
            return True
    return False


def first_blocked_category(texts: Sequence[str], filters: Dict[str, Any]) -> str | None:
    profile = resolve_filter_profile(filters)
    if not filters.get("enabled") or not profile:
        return None
    for category, terms in merge_filter_profile(profile, filters).items():
        if build_blocked_pattern(terms).search(" ".join(texts)):
            return category
    return None


def resolve_filter_profile(filters: Dict[str, Any]) -> Dict[str, List[str]]:
    mode = str(filters.get("mode") or "").strip().lower()
    if mode and mode not in DEFAULT_FILTER_PROFILES:
        raise ValueError(f"Unsupported benchmark.filters.mode: {mode}")
    return DEFAULT_FILTER_PROFILES.get(mode or "balanced", {})


def merge_filter_profile(base_profile: Dict[str, List[str]], filters: Dict[str, Any]) -> Dict[str, List[str]]:
    merged = {category: list(terms) for category, terms in base_profile.items()}
    extra_categories = filters.get("extra_terms") or {}
    for category, terms in extra_categories.items():
        bucket = merged.setdefault(str(category), [])
        for term in terms or []:
            text = str(term).strip()
            if text:
                bucket.append(text)
    explicit_terms = [str(item).strip() for item in filters.get("blocked_terms") or [] if str(item).strip()]
    if explicit_terms:
        merged.setdefault("custom", []).extend(explicit_terms)
    return merged


def flatten_filter_terms(base_profile: Dict[str, List[str]], filters: Dict[str, Any]) -> List[str]:
    merged = merge_filter_profile(base_profile, filters)
    flattened: List[str] = []
    for terms in merged.values():
        flattened.extend(terms)
    return flattened


def build_blocked_pattern(blocked_terms: Sequence[str]) -> re.Pattern[str]:
    escaped_terms = [re.escape(term.lower()) for term in blocked_terms if term]
    if not escaped_terms:
        return re.compile(r"$^")
    joined = "|".join(escaped_terms)
    return re.compile(joined, flags=re.IGNORECASE)


def summarize_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if not rows:
        return {"count": 0, "avg_f1": 0.0, "avg_evidence_recall": 0.0, "avg_confidence": 0.0}
    count = len(rows)
    return {
        "count": count,
        "avg_f1": round(sum(float(row["f1"]) for row in rows) / count, 4),
        "avg_evidence_recall": round(sum(float(row["evidence_recall"]) for row in rows) / count, 4),
        "avg_confidence": round(sum(float(row["confidence"]) for row in rows) / count, 4),
    }


def log(enabled: bool, message: str) -> None:
    if enabled:
        print(message, flush=True)


def truncate(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


if __name__ == "__main__":
    main()
