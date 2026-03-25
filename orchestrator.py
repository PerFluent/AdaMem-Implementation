from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any, Dict, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import MemoryAgent, ResearchAgent, ResearchReport, WorkingAgent
from .answering import SimpleAnswerGenerator
from .config_loader import dataclass_from_dict, load_yaml_file
from .consolidator import SimpleConsolidator
from .dashscope import DashScopeOpenAICompatConfig
from .fusion import SimpleEvidenceFusion
from .graphiti_backend import GraphitiConfig, GraphitiMemoryBackend
from .llm_modules import LLMModuleConfig, LLMModulesConfig, StructuredLLMRouter
from .normalizer import DashScopeOutlinesNormalizer, infer_participant_id
from .participant_resolver import ParticipantResolver
from .retriever import AdaMemRetriever, AdaMemStore
from .route_planner import LLMRetrievalPlanner
from .semantic_backend import ClusteringBackendConfig, EmbeddingBackendConfig, SemanticToolkit, SemanticToolkitConfig
from .supervisor_workflow import create_adadem_supervisor
from .schemas import AnswerResult, ConsolidationResult, MemoryIngestResult, RetrievalPlan
from .working_memory import InMemoryWorkingMemory


class IngestState(TypedDict, total=False):
    message: Dict[str, Any]
    user_id: str
    session_id: str
    agent_id: Optional[str]
    run_id: Optional[str]
    participant_id: str
    normalized_turn: Any
    consolidation: Optional[ConsolidationResult]


class AnswerState(TypedDict, total=False):
    query: str
    user_id: str
    agent_id: Optional[str]
    run_id: Optional[str]
    plan: RetrievalPlan
    evidence: list
    ranked_evidence: list
    research_report: ResearchReport
    answer_result: AnswerResult
    answer: str


@dataclass(slots=True)
class AdaMemConfig:
    working_capacity_per_participant: int = 20
    consolidation_size: int = 5
    known_participants: set[str] = field(default_factory=lambda: {"self_user", "assistant"})
    enable_langgraph: bool = True
    graphiti_config: Optional[GraphitiConfig] = None
    redis_checkpoint_url: Optional[str] = None
    semantic_toolkit: Optional[SemanticToolkitConfig] = None
    llm_modules: LLMModulesConfig = field(default_factory=LLMModulesConfig)
    use_supervisor_for_answers: bool = False
    supervisor_model: Optional[str] = None
    supervisor_base_url: Optional[str] = None
    supervisor_api_key: Optional[str] = None


class AdaMemOrchestrator:
    def __init__(
        self,
        mem0_memory: Any,
        *,
        config: Optional[AdaMemConfig] = None,
        normalizer: Optional[Any] = None,
        llm_overrides: Optional[Dict[str, Any]] = None,
    ):
        self.config = self._merge_with_default_config(config)
        self.normalizer = normalizer
        self.graph_backend = None
        self.checkpointer = None
        self.supervisor_app = None
        self.semantic_toolkit = SemanticToolkit(self.config.semantic_toolkit) if self.config.semantic_toolkit else None
        self.working_memory = InMemoryWorkingMemory(
            capacity_per_participant=self.config.working_capacity_per_participant,
            consolidation_size=self.config.consolidation_size,
        )
        if self.config.graphiti_config:
            self.graph_backend = GraphitiMemoryBackend(self.config.graphiti_config)
            self.graph_backend.initialize()
        if self.config.redis_checkpoint_url:
            from langgraph.checkpoint.redis import RedisSaver

            self.checkpointer = RedisSaver(redis_url=self.config.redis_checkpoint_url)

        self.llm_router = StructuredLLMRouter(
            defaults=DashScopeOpenAICompatConfig(),
            modules=self.config.llm_modules,
            overrides=llm_overrides,
        )
        self.store = AdaMemStore(mem0_memory, graph_backend=self.graph_backend, semantic_toolkit=self.semantic_toolkit)
        self.participant_resolver = ParticipantResolver(self.llm_router)
        self.route_planner = LLMRetrievalPlanner(self.llm_router)
        self.consolidator = SimpleConsolidator(self.llm_router)
        self.fusion = SimpleEvidenceFusion()
        self.answer_generator = SimpleAnswerGenerator(self.llm_router)
        self.retriever = AdaMemRetriever(self.store, self.working_memory)
        self.memory_agent = MemoryAgent(self.store)
        self.research_agent = ResearchAgent(self.retriever, self.fusion, self.llm_router)
        self.working_agent = WorkingAgent(self.answer_generator)

        self.ingest_graph = self._build_ingest_graph()
        self.answer_graph = self._build_answer_graph()

    def ingest_turn(
        self,
        message: Dict[str, Any],
        *,
        user_id: str,
        session_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> MemoryIngestResult:
        _trace(f"[IngestPipeline] start session={session_id} user={user_id} speaker={message.get('name') or message.get('participant_id') or message.get('role')}")
        state: IngestState = {
            "message": message,
            "user_id": user_id,
            "session_id": session_id,
            "agent_id": agent_id,
            "run_id": run_id,
        }
        result = self.ingest_graph.invoke(state)
        normalized = result["normalized_turn"]
        _trace(
            "[IngestPipeline] done "
            f"participant={normalized.participant_id} turn_id={normalized.turn_id} "
            f"topics={normalized.topics[:3]} mentions={normalized.mentions[:4]} "
            f"time={normalized.absolute_time or normalized.temporal_anchor or 'none'}"
        )
        return MemoryIngestResult(normalized_turn=result["normalized_turn"], consolidation=result.get("consolidation"))

    def build_plan(self, query: str) -> RetrievalPlan:
        _trace(f"[AnswerPipeline] build_plan query={_truncate(query, 160)}")
        recent_turns = self._recent_turn_context()
        resolution = self.participant_resolver.resolve(query, self.config.known_participants, recent_turns=recent_turns)
        _trace(
            "[AnswerPipeline] participant_resolution "
            f"resolved={resolution.resolved_participant} candidates={resolution.candidates[:4]} "
            f"ambiguous={resolution.is_ambiguous} mode={resolution.resolution_mode} "
            f"confidence={resolution.confidence:.2f}"
        )
        plan = self.route_planner.build(
            query,
            resolution=resolution,
            known_participants=self.config.known_participants,
            recent_turns=recent_turns,
        )
        _trace(
            "[AnswerPipeline] retrieval_plan "
            f"type={plan.query_type} intent={plan.query_intent} target={plan.target_participant} "
            f"working={plan.use_working} episodic={plan.use_episodic} abstraction={plan.use_abstraction} "
            f"persona={plan.use_persona} semantic={plan.use_semantic} graph={plan.use_graph} "
            f"graph_hops={plan.graph_hops} focus={plan.reasoning_focus[:4]}"
        )
        return plan

    def answer(
        self,
        query: str,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> str:
        if self._should_use_supervisor():
            return self.answer_detailed(query, user_id=user_id, agent_id=agent_id, run_id=run_id).answer_text
        state: AnswerState = {"query": query, "user_id": user_id, "agent_id": agent_id, "run_id": run_id}
        result = self.answer_graph.invoke(state)
        return result["answer"]

    def answer_detailed(
        self,
        query: str,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> AnswerResult:
        if self._should_use_supervisor():
            return self._answer_with_supervisor(query, user_id=user_id, agent_id=agent_id, run_id=run_id)
        state: AnswerState = {"query": query, "user_id": user_id, "agent_id": agent_id, "run_id": run_id}
        result = self.answer_graph.invoke(state)
        return result["answer_result"]

    def _build_ingest_graph(self):
        graph = StateGraph(IngestState)
        graph.add_node("resolve_participant", self._ingest_resolve_participant)
        graph.add_node("normalize_message", self._ingest_normalize_message)
        graph.add_node("append_working_memory", self._ingest_append_working_memory)
        graph.add_node("maybe_consolidate", self._ingest_maybe_consolidate)
        graph.add_node("persist_long_term_memory", self._ingest_persist_long_term_memory)

        graph.add_edge(START, "resolve_participant")
        graph.add_edge("resolve_participant", "normalize_message")
        graph.add_edge("normalize_message", "append_working_memory")
        graph.add_edge("append_working_memory", "maybe_consolidate")
        graph.add_edge("maybe_consolidate", "persist_long_term_memory")
        graph.add_edge("persist_long_term_memory", END)
        return graph.compile(checkpointer=self.checkpointer)

    def _build_answer_graph(self):
        graph = StateGraph(AnswerState)
        graph.add_node("plan_retrieval", self._answer_plan_retrieval)
        graph.add_node("research_memories", self._answer_research_memories)
        graph.add_node("generate_answer", self._answer_generate_answer)
        graph.add_edge(START, "plan_retrieval")
        graph.add_edge("plan_retrieval", "research_memories")
        graph.add_edge("research_memories", "generate_answer")
        graph.add_edge("generate_answer", END)
        return graph.compile(checkpointer=self.checkpointer)

    def _ingest_resolve_participant(self, state: IngestState) -> IngestState:
        participant_id = infer_participant_id(state["message"], self.config.known_participants)
        self.config.known_participants.add(participant_id)
        _trace(f"[IngestStep] resolve_participant participant_id={participant_id}")
        return {"participant_id": participant_id}

    def _ingest_normalize_message(self, state: IngestState) -> IngestState:
        normalized = self._get_normalizer().normalize(
            state["message"],
            user_id=state["user_id"],
            session_id=state["session_id"],
            participant_id=state["participant_id"],
        )
        _trace(
            "[IngestStep] normalize_message "
            f"summary={_truncate(normalized.summary, 120)} "
            f"facts={len(normalized.facts)} attrs={len(normalized.attributes)} prefs={len(normalized.preferences)}"
        )
        return {"normalized_turn": normalized}

    def _ingest_append_working_memory(self, state: IngestState) -> IngestState:
        self.working_memory.append(state["normalized_turn"])
        snapshot_size = len(self.working_memory.get_recent(state["participant_id"], self.config.working_capacity_per_participant))
        _trace(f"[IngestStep] append_working_memory participant={state['participant_id']} working_size={snapshot_size}")
        return {}

    def _ingest_maybe_consolidate(self, state: IngestState) -> IngestState:
        participant_id = state["participant_id"]
        consolidation = None
        if self.working_memory.should_consolidate(participant_id):
            segment = self.working_memory.pop_oldest_segment(participant_id)
            _trace(f"[IngestStep] maybe_consolidate triggered participant={participant_id} segment_size={len(segment)}")
            consolidation = self.consolidator.consolidate(segment, user_id=state["user_id"], participant_id=participant_id)
            _trace(
                "[IngestStep] consolidate_result "
                f"episodes={len(consolidation.episodes)} persona_updates={len(consolidation.persona_updates)} "
                f"graph_updates={len(consolidation.graph_updates)}"
            )
        else:
            _trace(f"[IngestStep] maybe_consolidate skipped participant={participant_id}")
        return {"consolidation": consolidation}

    def _ingest_persist_long_term_memory(self, state: IngestState) -> IngestState:
        consolidation = state.get("consolidation")
        if consolidation:
            notes = self.memory_agent.persist(
                consolidation,
                user_id=state["user_id"],
                agent_id=state.get("agent_id"),
                run_id=state.get("run_id"),
            )
            _trace(f"[IngestStep] persist_long_term_memory notes={notes}")
        else:
            _trace("[IngestStep] persist_long_term_memory skipped")
        return {}

    def _answer_plan_retrieval(self, state: AnswerState) -> AnswerState:
        _trace("[AnswerStep] plan_retrieval start")
        plan = self.build_plan(state["query"])
        _trace("[AnswerStep] plan_retrieval done")
        return {"plan": plan}

    def _answer_research_memories(self, state: AnswerState) -> AnswerState:
        _trace("[AnswerStep] research_memories start")
        report = self.research_agent.investigate(
            state["query"],
            plan=state["plan"],
            user_id=state["user_id"],
            agent_id=state.get("agent_id"),
            run_id=state.get("run_id"),
        )
        _trace(
            "[AnswerStep] research_memories done "
            f"raw={len(report.raw_evidence)} ranked={len(report.ranked_evidence)} "
            f"rounds={report.rounds_completed} stop_reason={report.stop_reason}"
        )
        return {"research_report": report, "evidence": report.raw_evidence, "ranked_evidence": report.ranked_evidence}

    def _answer_generate_answer(self, state: AnswerState) -> AnswerState:
        _trace("[AnswerStep] generate_answer start")
        answer_result = self.working_agent.respond(state["query"], plan=state["plan"], research_report=state["research_report"])
        _trace(
            "[AnswerStep] generate_answer done "
            f"confidence={answer_result.confidence:.2f} citations={answer_result.citations} "
            f"answer={_truncate(answer_result.answer_text, 180)}"
        )
        return {"answer": answer_result.answer_text, "answer_result": answer_result}

    def _get_normalizer(self) -> Any:
        if self.normalizer is not None:
            return self.normalizer
        from .dashscope import build_outlines_openai_json_generator

        self.normalizer = DashScopeOutlinesNormalizer(
            generator=build_outlines_openai_json_generator(
                system_prompt=(
                    "You are a structured dialogue memory normalizer for AdaMem. "
                    "Return only JSON. Extract concise summaries, concrete facts, stable attributes, stable preferences, "
                    "time signals, real participants, and useful intent cues from the message. "
                    "Do not treat fillers or discourse words as mentions. "
                    "Do not hallucinate structure that is not grounded in the message."
                )
            )
        )
        return self.normalizer

    def _recent_turn_context(self) -> list[dict]:
        context: list[dict] = []
        for participant_id, items in self.working_memory.snapshot().items():
            for item in items[-3:]:
                context.append(
                    {
                        "participant_id": participant_id,
                        "turn_id": item.turn_id,
                        "summary": item.normalized_turn.summary,
                        "utterance": item.utterance,
                        "mentions": list(item.normalized_turn.mentions),
                    }
                )
        return context[-8:]

    def _answer_with_supervisor(
        self,
        query: str,
        *,
        user_id: str,
        agent_id: Optional[str] = None,
        run_id: Optional[str] = None,
    ) -> AnswerResult:
        plan = self.build_plan(query)
        app = self._get_supervisor_app()
        result = app.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": f"user_id={user_id}\nagent_id={agent_id or ''}\nrun_id={run_id or ''}\nquery={query}\nplan={plan}",
                    }
                ]
            }
        )
        messages = result.get("messages", []) if isinstance(result, dict) else []
        final_text = ""
        for message in reversed(messages):
            content = getattr(message, "content", None) if not isinstance(message, dict) else message.get("content")
            if isinstance(content, str) and content.strip():
                final_text = content.strip()
                break
        if not final_text:
            raise ValueError("Supervisor returned no final message.")
        return AnswerResult(
            answer_text=final_text,
            confidence=0.75,
            used_evidence=[],
            notes=["Supervisor orchestrated the multi-agent answer workflow."],
        )

    def _should_use_supervisor(self) -> bool:
        return bool(self.config.use_supervisor_for_answers)

    def _get_supervisor_app(self):
        if self.supervisor_app is not None:
            return self.supervisor_app
        if not self.config.supervisor_model:
            raise ValueError("Supervisor is enabled but supervisor_model is missing in YAML config.")
        if not self.config.supervisor_api_key:
            raise ValueError("Supervisor is enabled but supervisor_api_key is missing in YAML config.")
        self.supervisor_app = create_adadem_supervisor(
            orchestrator=self,
            model_name=self.config.supervisor_model,
            base_url=self.config.supervisor_base_url,
            api_key=self.config.supervisor_api_key,
            checkpointer=self.checkpointer,
        )
        return self.supervisor_app

    @classmethod
    def _load_default_config(cls) -> AdaMemConfig:
        config_path = Path(__file__).resolve().parent / "config" / "adadem.yaml"
        payload = load_yaml_file(config_path)
        semantic_config = cls._build_semantic_config(payload.get("semantic_toolkit"))
        return AdaMemConfig(
            working_capacity_per_participant=payload.get("working_capacity_per_participant", 20),
            consolidation_size=payload.get("consolidation_size", 5),
            redis_checkpoint_url=payload.get("redis_checkpoint_url"),
            use_supervisor_for_answers=payload.get("use_supervisor_for_answers", False),
            supervisor_model=payload.get("supervisor_model"),
            supervisor_base_url=payload.get("supervisor_base_url"),
            supervisor_api_key=payload.get("supervisor_api_key"),
            semantic_toolkit=semantic_config,
            llm_modules=cls._build_llm_modules_config(payload.get("llm_modules")),
        )

    @classmethod
    def _merge_with_default_config(cls, config: Optional[AdaMemConfig]) -> AdaMemConfig:
        default_config = cls._load_default_config()
        if config is None:
            return default_config
        return AdaMemConfig(
            working_capacity_per_participant=config.working_capacity_per_participant,
            consolidation_size=config.consolidation_size,
            known_participants=config.known_participants,
            enable_langgraph=config.enable_langgraph,
            graphiti_config=config.graphiti_config,
            redis_checkpoint_url=config.redis_checkpoint_url,
            semantic_toolkit=config.semantic_toolkit or default_config.semantic_toolkit,
            llm_modules=config.llm_modules or default_config.llm_modules,
            use_supervisor_for_answers=config.use_supervisor_for_answers,
            supervisor_model=config.supervisor_model or default_config.supervisor_model,
            supervisor_base_url=config.supervisor_base_url or default_config.supervisor_base_url,
            supervisor_api_key=config.supervisor_api_key or default_config.supervisor_api_key,
        )

    @staticmethod
    def _build_semantic_config(payload: Optional[Dict[str, Any]]) -> SemanticToolkitConfig:
        if not isinstance(payload, dict):
            raise ValueError("semantic_toolkit must be configured in config/adadem.yaml.")
        embedding = dataclass_from_dict(EmbeddingBackendConfig, payload.get("embedding"))
        clustering = dataclass_from_dict(ClusteringBackendConfig, payload.get("clustering"))
        return SemanticToolkitConfig(embedding=embedding, clustering=clustering)

    @staticmethod
    def _build_llm_modules_config(payload: Optional[Dict[str, Any]]) -> LLMModulesConfig:
        payload = payload or {}
        return LLMModulesConfig(
            planner=dataclass_from_dict(LLMModuleConfig, payload.get("planner")),
            resolver=dataclass_from_dict(LLMModuleConfig, payload.get("resolver")),
            research=dataclass_from_dict(LLMModuleConfig, payload.get("research")),
            answer=dataclass_from_dict(LLMModuleConfig, payload.get("answer")),
            consolidator=dataclass_from_dict(LLMModuleConfig, payload.get("consolidator")),
        )


def _trace_enabled() -> bool:
    return os.getenv("ADAMEM_TRACE_STEPS", "").strip().lower() in {"1", "true", "yes", "on"}


def _trace(message: str) -> None:
    if _trace_enabled():
        print(message, flush=True)


def _truncate(text: str, limit: int) -> str:
    text = str(text)
    return text if len(text) <= limit else text[: limit - 3] + "..."
