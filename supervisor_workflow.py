from __future__ import annotations

import json
from typing import Any, Optional


def create_adadem_supervisor(
    *,
    orchestrator: Any,
    model_name: str,
    base_url: Optional[str],
    api_key: Optional[str],
    checkpointer: Optional[Any] = None,
):
    """Build a supervisor aligned with the current LLM-driven AdaMem pipeline."""

    try:
        from langchain_core.tools import tool
        from langchain_openai import ChatOpenAI
        from langgraph.prebuilt import create_react_agent
        from langgraph_supervisor import create_supervisor
    except ImportError as exc:
        raise ImportError(
            "langgraph-supervisor integration requires langchain-openai, langgraph, and langgraph-supervisor."
        ) from exc

    if not api_key:
        raise ValueError("A supervisor API key is required when use_supervisor_for_answers=True.")

    model = ChatOpenAI(model=model_name, api_key=api_key, base_url=base_url, temperature=0)

    @tool
    def inspect_memory_state(query: str, user_id: str, agent_id: str = "", run_id: str = "") -> str:
        """Inspect the current memory plan and summarize the store state for a query."""
        plan = orchestrator.build_plan(query)
        report = orchestrator.research_agent.investigate(
            query,
            plan=plan,
            user_id=user_id,
            agent_id=agent_id or None,
            run_id=run_id or None,
        )
        return json.dumps(
            {
                "plan": {
                    "query_type": plan.query_type,
                    "query_intent": plan.query_intent,
                    "target_participant": plan.target_participant,
                    "graph_seed_entities": plan.graph_seed_entities,
                    "reasoning_focus": plan.reasoning_focus,
                },
                "research_rounds": report.rounds_completed,
                "research_stop_reason": report.stop_reason,
                "top_notes": report.notes[:3],
            },
            ensure_ascii=False,
        )

    @tool
    def run_research(query: str, user_id: str, agent_id: str = "", run_id: str = "") -> str:
        """Run the ResearchAgent and return structured research findings."""
        plan = orchestrator.build_plan(query)
        report = orchestrator.research_agent.investigate(
            query,
            plan=plan,
            user_id=user_id,
            agent_id=agent_id or None,
            run_id=run_id or None,
        )
        evidence_payload = [
            {
                "source": item.source,
                "content": item.content,
                "final_score": item.final_score,
                "participant_id": item.participant_id,
                "metadata": item.metadata,
            }
            for item in report.ranked_evidence[:5]
        ]
        return json.dumps(
            {
                "query": query,
                "plan": {
                    "query_type": plan.query_type,
                    "query_intent": plan.query_intent,
                    "reasoning_focus": plan.reasoning_focus,
                    "required_evidence_types": plan.required_evidence_types,
                },
                "rounds_completed": report.rounds_completed,
                "stop_reason": report.stop_reason,
                "notes": report.notes,
                "evidence": evidence_payload,
            },
            ensure_ascii=False,
        )

    @tool
    def synthesize_answer(query: str, user_id: str, agent_id: str = "", run_id: str = "") -> str:
        """Produce the final grounded answer with citations and confidence."""
        result = orchestrator.answer_detailed(query, user_id=user_id, agent_id=agent_id or None, run_id=run_id or None)
        return json.dumps(
            {
                "answer_text": result.answer_text,
                "confidence": result.confidence,
                "citations": result.citations,
                "notes": result.notes[:4],
            },
            ensure_ascii=False,
        )

    memory_agent = create_react_agent(
        model=model,
        tools=[inspect_memory_state],
        name="memory_agent",
        prompt=(
            "You are the Memory Agent. Inspect current memory state and determine whether the structured memory "
            "already covers the user's target participant, reasoning focus, and graph seeds."
        ),
    )
    research_agent = create_react_agent(
        model=model,
        tools=[run_research],
        name="research_agent",
        prompt=(
            "You are the Research Agent. Always use the research tool, then summarize whether retrieval coverage, "
            "citations, and graph reasoning look sufficient."
        ),
    )
    working_agent = create_react_agent(
        model=model,
        tools=[synthesize_answer],
        name="working_agent",
        prompt=(
            "You are the Working Agent. Produce the final grounded answer only after confirming that the retrieved "
            "evidence has enough citation support."
        ),
    )

    workflow = create_supervisor(
        model=model,
        agents=[memory_agent, research_agent, working_agent],
        prompt=(
            "Coordinate the three agents to answer the user's memory query.\n"
            "1. Inspect memory state and retrieval plan.\n"
            "2. Run research and examine the structured evidence payload.\n"
            "3. Request the final answer with confidence and citations.\n"
            "Do not skip directly to the final answer, and prefer answers with explicit citation support."
        ),
        add_handoff_back_messages=True,
        output_mode="last_message",
    )
    return workflow.compile(checkpointer=checkpointer)
