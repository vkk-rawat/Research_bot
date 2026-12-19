from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import List, Optional, Sequence

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import AzureChatOpenAI, ChatOpenAI

from app.core.config import Settings
from app.core.models import (
    CompletionAssessment,
    FinalAnswerPayload,
    PlanDraft,
    PlanStep,
    PlanningResponse,
    ToolResult,
    ToolSelection,
)
from app.tools.calculator import ALLOWED_FUNCTIONS


def _limit_steps(steps: Sequence[PlanDraft], max_steps: int) -> List[PlanDraft]:
    items = list(steps)[:max_steps]
    return items or [PlanDraft(description="Gather the most relevant facts needed to answer the query.", tool_hint="web_search")]


class ResearchLLM(ABC):
    @abstractmethod
    def plan(
        self,
        query: str,
        completed_results: Sequence[ToolResult],
        current_plan: Sequence[PlanStep],
        error: Optional[str],
        max_steps: int,
    ) -> List[PlanDraft]:
        raise NotImplementedError

    @abstractmethod
    def select_tool(
        self,
        query: str,
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
    ) -> ToolSelection:
        raise NotImplementedError

    @abstractmethod
    def assess_completion(
        self,
        query: str,
        plan: Sequence[PlanStep],
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
        max_steps: int,
    ) -> CompletionAssessment:
        raise NotImplementedError

    @abstractmethod
    def summarize(
        self,
        query: str,
        plan: Sequence[PlanStep],
        tool_results: Sequence[ToolResult],
        fallback_reason: Optional[str] = None,
    ) -> str:
        raise NotImplementedError


class HeuristicResearchLLM(ResearchLLM):
    def plan(
        self,
        query: str,
        completed_results: Sequence[ToolResult],
        current_plan: Sequence[PlanStep],
        error: Optional[str],
        max_steps: int,
    ) -> List[PlanDraft]:
        lowered = query.lower()
        steps: List[PlanDraft] = []
        if any(token in lowered for token in ("database", "internal", "knowledge base", "records")):
            steps.append(PlanDraft(description="Search the internal research database for relevant records.", tool_hint="database"))
        steps.append(PlanDraft(description="Search the web for current context and supporting information.", tool_hint="web_search"))
        if re.search(r"[\d\)\(][\s\+\-\*\/\^]+[\d\(]", lowered):
            steps.append(PlanDraft(description="Calculate any quantitative estimates needed for the answer.", tool_hint="calculator"))
        steps.append(PlanDraft(description="Synthesize the collected evidence into a structured response.", tool_hint="web_search"))

        if completed_results:
            steps.insert(0, PlanDraft(description="Use the completed findings to refine the remaining tasks.", tool_hint="database"))
        if error:
            steps.insert(0, PlanDraft(description="Recover from the previous failure by choosing an alternative evidence source.", tool_hint="web_search"))

        return _limit_steps(steps, max_steps)

    def select_tool(
        self,
        query: str,
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
    ) -> ToolSelection:
        description = current_step.description.lower()
        combined = f"{query} {description}"
        if re.search(r"\d", combined) and any(op in combined for op in ("+", "-", "*", "/", "^", "sqrt", "log")):
            return ToolSelection(
                tool_name="calculator",
                tool_input=_extract_math_expression(combined) or query,
                rationale="The step contains an explicit mathematical expression.",
            )
        if any(token in description for token in ("database", "internal", "knowledge", "record", "document")):
            return ToolSelection(
                tool_name="database",
                tool_input=query,
                rationale="The step is asking for internal or database-backed information.",
            )
        return ToolSelection(
            tool_name="web_search",
            tool_input=query,
            rationale="The step needs external research or synthesis context.",
        )

    def assess_completion(
        self,
        query: str,
        plan: Sequence[PlanStep],
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
        max_steps: int,
    ) -> CompletionAssessment:
        if len(plan) >= max_steps:
            return CompletionAssessment(decision="finalize", reason="The maximum plan size has already been reached.")
        latest = tool_results[-1] if tool_results else None
        if latest and latest.tool_name == "calculator" and len(plan) < max_steps:
            return CompletionAssessment(
                decision="continue",
                reason="A calculation usually needs one more evidence-gathering step for context.",
                follow_up_step="Validate the computed result against supporting evidence.",
                tool_hint="web_search",
            )
        return CompletionAssessment(decision="finalize", reason="The collected results appear sufficient for a final response.")

    def summarize(
        self,
        query: str,
        plan: Sequence[PlanStep],
        tool_results: Sequence[ToolResult],
        fallback_reason: Optional[str] = None,
    ) -> str:
        if not tool_results:
            base = "I could not gather tool results for this request."
            if fallback_reason:
                return f"{base} The last error was: {fallback_reason}"
            return base

        sections = [f"Research summary for: {query}"]
        for result in tool_results:
            sections.append(f"- {result.tool_name}: {result.summary}")
        if fallback_reason:
            sections.append(f"Limitations: {fallback_reason}")
        return "\n".join(sections)


class LangChainResearchLLM(ResearchLLM):
    def __init__(self, settings: Settings) -> None:
        if settings.llm_provider == "azure":
            self._model = AzureChatOpenAI(
                api_key=settings.azure_openai_api_key,
                azure_endpoint=settings.azure_openai_endpoint,
                azure_deployment=settings.azure_openai_deployment,
                api_version=settings.azure_openai_api_version,
                temperature=0,
            )
        else:
            self._model = ChatOpenAI(
                api_key=settings.openai_api_key,
                model=settings.openai_model,
                temperature=0,
            )

        self._planning_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are a senior research planner. Break the user request into concise, actionable research steps. "
                    "Return 3 to 5 steps when possible. If there is retry context, only rewrite the current and remaining work.",
                ),
                (
                    "human",
                    "User query: {query}\n"
                    "Completed results: {completed_results}\n"
                    "Existing plan: {current_plan}\n"
                    "Error context: {error}\n"
                    "Maximum steps allowed: {max_steps}",
                ),
            ]
        )
        self._tool_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Choose exactly one tool for the current step. Available tools are web_search, database, and calculator. "
                    "Return the tool name, a compact tool input string, and a brief rationale.",
                ),
                (
                    "human",
                    "User query: {query}\nCurrent step: {current_step}\nPrevious tool results: {tool_results}",
                ),
            ]
        )
        self._assessment_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Decide whether the agent should continue with a focused follow-up step or finalize the answer. "
                    "Only suggest one additional step when the evidence is clearly insufficient.",
                ),
                (
                    "human",
                    "User query: {query}\nPlan: {plan}\nCurrent step: {current_step}\nTool results: {tool_results}\nMaximum steps: {max_steps}",
                ),
            ]
        )
        self._summary_prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Write a concise but complete research answer using the collected tool results. "
                    "Call out limitations when fallback behavior or mock tools were involved.",
                ),
                (
                    "human",
                    "User query: {query}\nPlan: {plan}\nTool results: {tool_results}\nFallback reason: {fallback_reason}",
                ),
            ]
        )

    def plan(
        self,
        query: str,
        completed_results: Sequence[ToolResult],
        current_plan: Sequence[PlanStep],
        error: Optional[str],
        max_steps: int,
    ) -> List[PlanDraft]:
        chain = self._planning_prompt | self._model.with_structured_output(PlanningResponse)
        response = chain.invoke(
            {
                "query": query,
                "completed_results": [result.model_dump() for result in completed_results],
                "current_plan": [step.model_dump() for step in current_plan],
                "error": error or "None",
                "max_steps": max_steps,
            }
        )
        return _limit_steps(response.steps, max_steps)

    def select_tool(
        self,
        query: str,
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
    ) -> ToolSelection:
        chain = self._tool_prompt | self._model.with_structured_output(ToolSelection)
        return chain.invoke(
            {
                "query": query,
                "current_step": current_step.model_dump(),
                "tool_results": [result.model_dump() for result in tool_results],
            }
        )

    def assess_completion(
        self,
        query: str,
        plan: Sequence[PlanStep],
        current_step: PlanStep,
        tool_results: Sequence[ToolResult],
        max_steps: int,
    ) -> CompletionAssessment:
        chain = self._assessment_prompt | self._model.with_structured_output(CompletionAssessment)
        return chain.invoke(
            {
                "query": query,
                "plan": [step.model_dump() for step in plan],
                "current_step": current_step.model_dump(),
                "tool_results": [result.model_dump() for result in tool_results],
                "max_steps": max_steps,
            }
        )

    def summarize(
        self,
        query: str,
        plan: Sequence[PlanStep],
        tool_results: Sequence[ToolResult],
        fallback_reason: Optional[str] = None,
    ) -> str:
        chain = self._summary_prompt | self._model.with_structured_output(FinalAnswerPayload)
        response = chain.invoke(
            {
                "query": query,
                "plan": [step.model_dump() for step in plan],
                "tool_results": [result.model_dump() for result in tool_results],
                "fallback_reason": fallback_reason or "None",
            }
        )
        return response.answer


# Runs of numbers, operators and parentheses. A calculator function name joins a run only when "(" directly
# follows it, so "sqrt(16)" stays whole while "round trip" or "keep a log (3 * 8)" stay prose.
_FUNCTION_NAMES = "|".join(map(re.escape, ALLOWED_FUNCTIONS))
_MATH_RUN = re.compile(rf"(?:\b(?:{_FUNCTION_NAMES})(?=\()|[0-9\.\+\-\*\/\^\(\)\s])+")


def _extract_math_expression(text: str) -> str:
    # Only runs with a digit count, so the lone "-" in "production-ready" is not an expression.
    expressions = [run.strip() for run in _MATH_RUN.findall(text) if re.search(r"\d", run)]
    return max(expressions, key=len) if expressions else ""


def create_llm(settings: Settings) -> ResearchLLM:
    has_openai = settings.llm_provider == "openai" and settings.openai_api_key
    has_azure = settings.llm_provider == "azure" and all(
        [
            settings.azure_openai_api_key,
            settings.azure_openai_endpoint,
            settings.azure_openai_deployment,
        ]
    )
    if has_openai or has_azure:
        return LangChainResearchLLM(settings=settings)
    return HeuristicResearchLLM()

