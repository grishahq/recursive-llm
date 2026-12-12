"""Core Recursive Language Model implementation."""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import re
from threading import Lock
from typing import (
    Any,
    Awaitable,
    Callable,
    Coroutine,
    Dict,
    List,
    NoReturn,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    cast,
)

import litellm

from .budget import RunBudget
from .errors import (
    BudgetExceededError,
    MaxDepthError,
    MaxIterationsError,
    ProviderResponseError,
    RLMError,
)
from .parser import extract_final, extract_final_var_name
from .prompts import build_document_prompt, build_system_prompt
from .repl import REPLError, REPLExecutor, REPLTimeoutError, WorkerResourceLimits, _truncate_output
from .results import (
    CompletionResult,
    DocumentResult,
    FailedCompletionResult,
    RunResult,
    TrajectoryEvent,
)
from .run_state import RunState
from .stats import UsageTracker
from .sources import MAX_ANSWER_CHARS, SourceCorpus, SourceDocument
from .types import FinalAnswerValidator, Message

T = TypeVar("T")


def _run_sync(awaitable: Coroutine[Any, Any, T]) -> T:
    """Run an awaitable from synchronous code, including inside a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(awaitable)

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        return executor.submit(lambda: asyncio.run(awaitable)).result()


class RLM:
    """Recursive Language Model with paper-aligned depth semantics."""

    def __init__(
        self,
        model: str,
        recursive_model: Optional[str] = None,
        api_base: Optional[str] = None,
        api_key: Optional[str] = None,
        max_depth: int = 1,
        max_iterations: int = 30,
        repl_timeout: float = 5,
        max_output_chars: int = 2000,
        repl_max_snapshot_bytes: int = 1_000_000,
        repl_memory_limit_mb: Optional[int] = None,
        repl_cpu_time_limit_seconds: Optional[int] = None,
        repl_max_open_files: Optional[int] = None,
        max_concurrent_subcalls: int = 4,
        max_total_calls: Optional[int] = None,
        max_total_tokens: Optional[int] = None,
        max_total_cost_usd: Optional[float] = None,
        max_elapsed_seconds: Optional[float] = None,
        max_retries: int = 0,
        retry_backoff_seconds: float = 1.0,
        final_answer_validator: Optional[FinalAnswerValidator] = None,
        capture_trajectory_content: bool = False,
        event_handler: Optional[Callable[[TrajectoryEvent], None]] = None,
        completion_handler: Optional[Callable[..., Awaitable[Any]]] = None,
        _current_depth: int = 0,
        _run_state: Optional[RunState] = None,
        _node_id: str = "",
        _parent_node_id: str = "",
        **llm_kwargs: Any,
    ) -> None:
        """Initialize an RLM.

        ``max_depth`` describes available subcall capability, not the number of
        RLM objects. At depth 0 the root has a REPL but no subcalls. At depth 1
        it can call a plain LM. At depth 2 it can create one child RLM, whose
        boundary falls back to a plain LM call.

        ``completion_handler`` optionally replaces LiteLLM with an async callable
        accepting ``model``, ``messages``, and provider options. It must return a
        LiteLLM-compatible response (``choices`` and optional ``usage``). The same
        handler is used throughout the recursion tree and shares its run budget.
        """
        if max_depth < 0:
            raise ValueError("max_depth must be zero or greater")
        if max_iterations <= 0:
            raise ValueError("max_iterations must be greater than zero")
        if repl_timeout <= 0:
            raise ValueError("repl_timeout must be greater than zero")
        if max_output_chars <= 0:
            raise ValueError("max_output_chars must be greater than zero")
        if repl_max_snapshot_bytes <= 0:
            raise ValueError("repl_max_snapshot_bytes must be greater than zero")
        if max_concurrent_subcalls <= 0:
            raise ValueError("max_concurrent_subcalls must be greater than zero")
        if max_retries < 0:
            raise ValueError("max_retries must be zero or greater")
        if retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds must be zero or greater")
        if _current_depth < 0:
            raise ValueError("_current_depth must be zero or greater")
        if "num_retries" in llm_kwargs:
            raise ValueError("Use RLM max_retries instead of LiteLLM num_retries")

        self.model = model
        self.recursive_model = recursive_model or model
        self.api_base = api_base
        self.api_key = api_key
        self.max_depth = max_depth
        self.max_iterations = max_iterations
        self.repl_timeout = repl_timeout
        self.max_output_chars = max_output_chars
        self.repl_max_snapshot_bytes = repl_max_snapshot_bytes
        self.repl_resource_limits = WorkerResourceLimits(
            memory_mb=repl_memory_limit_mb,
            cpu_time_seconds=repl_cpu_time_limit_seconds,
            max_open_files=repl_max_open_files,
        )
        self.max_concurrent_subcalls = max_concurrent_subcalls
        self.max_total_calls = max_total_calls
        self.max_total_tokens = max_total_tokens
        self.max_total_cost_usd = max_total_cost_usd
        self.max_elapsed_seconds = max_elapsed_seconds
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds
        self.final_answer_validator = final_answer_validator
        self.capture_trajectory_content = capture_trajectory_content
        self.event_handler = event_handler
        self.completion_handler = completion_handler
        self._current_depth = _current_depth
        self._inherited_run_state = _run_state
        self._inherited_node_id = _node_id
        self._inherited_parent_node_id = _parent_node_id
        self.llm_kwargs = llm_kwargs
        self._state_lock = Lock()
        self._direct_run_state = self._new_run_state()
        self._last_run_state = self._direct_run_state

    def complete(self, query: str = "", context: str = "", **kwargs: Any) -> str:
        """Synchronously complete a query over an external context."""
        return _run_sync(self.acomplete(query, context, **kwargs))

    def complete_result(
        self, query: str = "", context: str = "", **kwargs: Any
    ) -> CompletionResult:
        """Synchronously return an answer with exact stats and trajectory."""
        return _run_sync(self.acomplete_result(query, context, **kwargs))

    def try_complete_result(self, query: str = "", context: str = "", **kwargs: Any) -> RunResult:
        """Synchronously return structured diagnostics for success or failure."""
        return _run_sync(self.atry_complete_result(query, context, **kwargs))

    async def acomplete(self, query: str = "", context: str = "", **kwargs: Any) -> str:
        """Complete a query and return only its answer for compatibility."""
        result = await self.acomplete_result(query, context, **kwargs)
        return result.answer

    async def acomplete_result(
        self, query: str = "", context: str = "", **kwargs: Any
    ) -> CompletionResult:
        """Complete a query and return structured per-run diagnostics."""
        result = await self._run_result(query, context, kwargs, return_failure=False)
        return cast(CompletionResult, result)

    async def atry_complete_result(
        self, query: str = "", context: str = "", **kwargs: Any
    ) -> RunResult:
        """Complete a query without raising ordinary run failures."""
        return await self._run_result(query, context, kwargs, return_failure=True)

    def complete_documents(
        self, query: str, documents: Sequence[SourceDocument], **kwargs: Any
    ) -> DocumentResult:
        """Analyze documents and return an answer with source-checked citations."""
        return _run_sync(self.acomplete_documents(query, documents, **kwargs))

    async def acomplete_documents(
        self, query: str, documents: Sequence[SourceDocument], **kwargs: Any
    ) -> DocumentResult:
        """Analyze original page text while preserving citation identity per run.

        All RLM nodes share this immutable corpus and validate their structured
        final outputs. Plain LM leaves are unvalidated; their parent's accepted
        answer must still contain valid original-source citations. Validation
        verifies exact quotes, not claim entailment or completeness.
        """
        corpus = SourceCorpus(documents)
        if not corpus.documents:
            raise ValueError("documents must contain at least one SourceDocument")
        completed = cast(
            CompletionResult,
            await self._run_result(
                query, corpus.context, kwargs, return_failure=False, source_corpus=corpus
            ),
        )
        parsed = corpus.parse_answer(completed.answer)
        return DocumentResult(
            answer=parsed["answer"],
            claims=tuple(parsed["claims"]),
            unknowns=tuple(parsed["unknowns"]),
            sources=tuple(corpus.manifest()),
            completion=completed,
        )

    async def _run_result(
        self,
        query: str,
        context: str,
        kwargs: Dict[str, Any],
        *,
        return_failure: bool,
        source_corpus: Optional[SourceCorpus] = None,
    ) -> RunResult:
        """Execute one run and optionally convert ordinary failures to results."""
        inherited_sources = (
            self._inherited_run_state.sources if self._inherited_run_state is not None else None
        )
        if query and not context and source_corpus is None and inherited_sources is None:
            context = query
            query = ""

        if self._current_depth > 0 and self._current_depth >= self.max_depth:
            raise MaxDepthError(
                f"RLM depth {self._current_depth} is not available with max_depth={self.max_depth}"
            )

        loop = asyncio.get_running_loop()
        if self._current_depth == 0:
            run_state = self._new_run_state(loop)
            run_state.sources = source_corpus
        else:
            run_state = self._inherited_run_state or self._new_run_state(loop)
            run_state.attach_loop(loop)

        node_id = self._inherited_node_id or run_state.next_node_id("rlm")
        parent_id = self._inherited_parent_node_id
        start_data = self._content_data(query=query, context=context)
        if self._current_depth == 0:
            run_state.record_event("run_start", 0, node_id, **start_data)
        run_state.record_event("rlm_start", self._current_depth, node_id, parent_id, **start_data)
        if self._current_depth == 0 and run_state.sources is not None:
            run_state.record_event(
                "sources_available", 0, node_id, sources=run_state.sources.manifest()
            )

        try:
            answer = await self._acomplete_impl(query, context, kwargs, run_state, node_id)
        except BaseException as exc:
            if self._current_depth == 0:
                await run_state.finish_callbacks()
            run_state.record_event(
                "rlm_error",
                self._current_depth,
                node_id,
                parent_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            if self._current_depth == 0:
                run_state.record_event(
                    "run_error",
                    0,
                    node_id,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                if isinstance(exc, BudgetExceededError):
                    exc.stats = self._stats_snapshot(run_state)
            if return_failure and isinstance(exc, Exception):
                return FailedCompletionResult(
                    error_type=type(exc).__name__,
                    error=str(exc),
                    stats=self._stats_snapshot(run_state),
                    trajectory=run_state.trajectory(),
                    config=self._result_config(),
                )
            raise
        else:
            if self._current_depth == 0:
                await run_state.finish_callbacks()
            answer_data = self._content_data(answer=answer)
            run_state.record_event(
                "rlm_end", self._current_depth, node_id, parent_id, **answer_data
            )
            if self._current_depth == 0:
                run_state.record_event("run_end", 0, node_id, **answer_data)
            return CompletionResult(
                answer=answer,
                stats=self._stats_snapshot(run_state),
                trajectory=run_state.trajectory(),
                config=self._result_config(),
            )
        finally:
            self._publish_run_state(run_state)

    async def _acomplete_impl(
        self,
        query: str,
        context: str,
        kwargs: Dict[str, Any],
        run_state: RunState,
        node_id: str,
    ) -> str:
        """Run one RLM loop within an already-created invocation state."""

        repl_env = self._build_repl_env(query, context, run_state, node_id)

        def source_event(kind: str, data: Dict[str, Any]) -> None:
            run_state.record_event(kind, self._current_depth, node_id, **data)

        repl = REPLExecutor(
            timeout=self.repl_timeout,
            max_output_chars=self.max_output_chars,
            max_snapshot_bytes=self.repl_max_snapshot_bytes,
            resource_limits=self.repl_resource_limits,
            source_event_handler=source_event if run_state.sources is not None else None,
        )
        system_prompt = build_system_prompt(
            len(context),
            depth=self._current_depth,
            max_depth=self.max_depth,
        )
        if run_state.sources is not None:
            system_prompt += build_document_prompt(
                single_document=len(run_state.sources.documents) == 1
            )
        messages: List[Message] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]

        try:
            for iteration in range(self.max_iterations):
                self._check_budget_deadline(run_state)
                run_state.record_iteration(self._current_depth)
                response = await self._call_llm(
                    messages, _run_state=run_state, _node_id=node_id, **kwargs
                )

                if not response.strip():
                    messages.append({"role": "assistant", "content": response})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your response was empty. Return one short executable Python step "
                                "or a standalone final directive."
                            ),
                        }
                    )
                    continue

                if run_state.sources is not None and response.lstrip().startswith("{"):
                    oversized = len(response) > MAX_ANSWER_CHARS
                    candidate = None
                    if not oversized:
                        try:
                            candidate = json.loads(response)
                        except (ValueError, RecursionError):
                            pass
                    if oversized or (
                        isinstance(candidate, dict)
                        and {"answer", "claims", "unknowns"} <= candidate.keys()
                    ):
                        rejection = await self._process_final_answer(
                            run_state, node_id, response, method="document_json"
                        )
                        if rejection is None:
                            return response
                        self._append_validation_feedback(messages, response, rejection)
                        continue

                direct_answer = extract_final(response)
                if direct_answer is not None:
                    rejection = await self._process_final_answer(
                        run_state, node_id, direct_answer, method="directive"
                    )
                    if rejection is None:
                        return direct_answer
                    self._append_validation_feedback(messages, response, rejection)
                    continue

                final_var_name = extract_final_var_name(response)
                if final_var_name is not None:
                    repl_timeout, deadline_limited = self._remaining_repl_timeout(run_state)
                    try:
                        found, value = await asyncio.to_thread(
                            repl.get_variable, final_var_name, timeout=repl_timeout
                        )
                    except REPLTimeoutError:
                        if deadline_limited:
                            self._raise_elapsed_budget_error(run_state)
                        raise
                    except REPLError:
                        # A lost worker has no authoritative current value. Parent
                        # snapshots are recovery checkpoints, not final answers.
                        pass
                    else:
                        if found:
                            answer = str(value)
                            rejection = await self._process_final_answer(
                                run_state,
                                node_id,
                                answer,
                                method="worker_variable",
                                variable=final_var_name,
                            )
                            if rejection is None:
                                return answer
                            self._append_validation_feedback(messages, response, rejection)
                            continue
                    messages.append({"role": "assistant", "content": response})
                    messages.append(
                        {
                            "role": "user",
                            "content": f"Error: variable {final_var_name!r} was not found",
                        }
                    )
                    continue

                try:
                    repl_timeout, deadline_limited = self._remaining_repl_timeout(run_state)
                    try:
                        exec_result = await asyncio.to_thread(
                            repl.execute, response, repl_env, timeout=repl_timeout
                        )
                    except REPLTimeoutError:
                        if deadline_limited:
                            self._raise_elapsed_budget_error(run_state)
                        raise
                    self._record_repl_step(run_state, node_id, response, exec_result, status="ok")
                    self._check_budget_deadline(run_state)
                    published_answer = repl.pop_final_answer()
                    if published_answer is not None:
                        rejection = await self._process_final_answer(
                            run_state,
                            node_id,
                            published_answer,
                            method="answer_object",
                        )
                        if rejection is None:
                            return published_answer
                        repl_timeout, deadline_limited = self._remaining_repl_timeout(run_state)
                        try:
                            await asyncio.to_thread(repl.reset_final_answer, timeout=repl_timeout)
                        except REPLTimeoutError:
                            if deadline_limited:
                                self._raise_elapsed_budget_error(run_state)
                            raise
                        answer_object = repl_env.get("answer")
                        if isinstance(answer_object, dict):
                            answer_object["ready"] = False
                        self._append_validation_feedback(
                            messages,
                            response,
                            rejection,
                            observation=exec_result,
                        )
                        continue
                except REPLError as exc:
                    exec_result = f"Error: {exc}"
                    self._record_repl_step(
                        run_state, node_id, response, exec_result, status="error"
                    )
                except RLMError:
                    # Budget and application validator failures must stop the run.
                    raise
                except Exception as exc:
                    message = _truncate_output(str(exc), self.max_output_chars)
                    exec_result = f"Unexpected error: {message}"
                    self._record_repl_step(
                        run_state, node_id, response, exec_result, status="error"
                    )

                messages.append({"role": "assistant", "content": response})
                messages.append({"role": "user", "content": exec_result})
        except BaseException:
            repl.abort()
            if self._current_depth == 0:
                run_state.cancel_callbacks()
            raise
        finally:
            await asyncio.to_thread(repl.close)

        raise MaxIterationsError(
            f"Max iterations ({self.max_iterations}) exceeded without a final answer"
        )

    async def _process_final_answer(
        self,
        run_state: RunState,
        node_id: str,
        answer: str,
        *,
        method: str,
        variable: str = "",
    ) -> Optional[str]:
        """Record an accepted answer or return deterministic validator feedback."""
        validators: List[Callable[[str], Optional[str]]] = []
        if run_state.sources is not None:
            validators.append(run_state.sources.validate_answer)
        if self.final_answer_validator is not None:
            validators.append(self.final_answer_validator)
        event_data: Dict[str, Any] = {"method": method}
        if variable:
            event_data["variable"] = variable
        rejection: Optional[str] = None
        for validator in validators:
            try:
                rejection = await asyncio.to_thread(validator, answer)
            except Exception as exc:
                run_state.record_event(
                    "final_answer_validation_error",
                    self._current_depth,
                    node_id,
                    error_type=type(exc).__name__,
                    error=str(exc),
                    **event_data,
                )
                raise RLMError(f"Final-answer validator failed: {exc}") from exc

            self._check_budget_deadline(run_state)

            if rejection is not None and (not isinstance(rejection, str) or not rejection.strip()):
                raise RLMError("Final-answer validator must return None or a non-empty string")
            if rejection is not None:
                break
        if rejection is None:
            if validators:
                run_state.record_event(
                    "final_answer_validated",
                    self._current_depth,
                    node_id,
                    **event_data,
                    **self._content_data(answer=answer),
                )
            run_state.record_event(
                "final_answer",
                self._current_depth,
                node_id,
                **event_data,
                **self._content_data(answer=answer),
            )
            return None

        rejection = rejection.strip()
        run_state.record_event(
            "final_answer_rejected",
            self._current_depth,
            node_id,
            **event_data,
            **self._content_data(answer=answer, reason=rejection),
        )
        self._check_budget_deadline(run_state)
        return rejection

    @staticmethod
    def _append_validation_feedback(
        messages: List[Message],
        response: str,
        rejection: str,
        *,
        observation: str = "",
    ) -> None:
        """Append deterministic validator feedback for the next model iteration."""
        messages.append({"role": "assistant", "content": response})
        prefix = f"{observation}\n\n" if observation else ""
        messages.append(
            {
                "role": "user",
                "content": (
                    f"{prefix}Final answer rejected by validator: {rejection}\n"
                    "Continue working and return a corrected final answer."
                ),
            }
        )

    def _content_data(self, **values: str) -> Dict[str, Any]:
        """Return content or redacted lengths for trajectory payloads."""
        if self.capture_trajectory_content:
            return dict(values)
        return {f"{name}_chars": len(value) for name, value in values.items()}

    def _record_repl_step(
        self,
        run_state: RunState,
        node_id: str,
        code: str,
        output: str,
        *,
        status: str,
    ) -> None:
        """Record one restricted-code step with content redaction by default."""
        run_state.record_event(
            "repl_step",
            self._current_depth,
            node_id,
            status=status,
            **self._content_data(code=code, output=output),
        )

    async def _call_llm(
        self,
        messages: List[Message],
        *,
        _run_state: Optional[RunState] = None,
        _node_id: str = "",
        **kwargs: Any,
    ) -> str:
        """Call the root or child RLM model and record its usage."""
        run_state = self._state_for_call(_run_state)
        parent_node_id = _node_id or run_state.next_node_id("direct")
        default_model = self.model if self._current_depth == 0 else self.recursive_model
        model = cast(str, kwargs.get("model", default_model))
        call_overrides = dict(kwargs)
        call_overrides.pop("model", None)
        return await self._run_model_call(
            run_state,
            parent_node_id,
            model,
            self._current_depth,
            messages,
            call_overrides,
            is_leaf=False,
        )

    async def _call_leaf(
        self,
        sub_query: str,
        sub_context: str = "",
        model: Optional[str] = None,
        *,
        _run_state: Optional[RunState] = None,
        _node_id: str = "",
    ) -> str:
        """Call a plain LM without creating another REPL loop."""
        run_state = self._state_for_call(_run_state)
        parent_node_id = _node_id or run_state.next_node_id("direct")
        selected_model = model or self.recursive_model
        user_content = sub_query
        if sub_context:
            user_content = f"Task:\n{sub_query}\n\nContext:\n{sub_context}"
        messages: List[Message] = [
            {
                "role": "system",
                "content": (
                    "Answer the subproblem using only the supplied context. "
                    "Return the answer directly and do not emit REPL code or FINAL directives."
                ),
            },
            {"role": "user", "content": user_content},
        ]
        call_depth = self._current_depth + 1
        return await self._run_model_call(
            run_state,
            parent_node_id,
            selected_model,
            call_depth,
            messages,
            {},
            is_leaf=True,
        )

    async def _run_model_call(
        self,
        run_state: RunState,
        parent_node_id: str,
        model: str,
        depth: int,
        messages: List[Message],
        overrides: Dict[str, Any],
        *,
        is_leaf: bool,
    ) -> str:
        """Execute and trace one root, recursive, or leaf model call."""
        completion_kwargs = self._completion_kwargs(overrides)
        max_attempts = self.max_retries + 1
        for attempt_index in range(max_attempts):
            call_id = run_state.next_node_id("llm")
            request_data: Dict[str, Any] = {
                "model": model,
                "is_leaf": is_leaf,
                "message_count": len(messages),
                "attempt": attempt_index + 1,
                "max_attempts": max_attempts,
            }
            if self.capture_trajectory_content:
                request_data["messages"] = [dict(message) for message in messages]
            else:
                request_data["message_chars"] = sum(len(message["content"]) for message in messages)
            run_state.record_event(
                "model_call_start", depth, call_id, parent_node_id, **request_data
            )
            try:
                self._reserve_model_call(
                    run_state,
                    model,
                    depth,
                    is_leaf=is_leaf,
                    is_retry=attempt_index > 0,
                )
                response = await self._request_completion(
                    run_state, model, messages, completion_kwargs
                )
                self._record_response(run_state, model, response)
                text, normalized_none = self._response_text_info(response)
                if normalized_none:
                    run_state.record_event(
                        "provider_response_normalized",
                        depth,
                        call_id,
                        parent_node_id,
                        model=model,
                        field="choices[0].message.content",
                        normalized_to="empty_string",
                    )
            except BaseException as exc:
                retrying = attempt_index < self.max_retries and self._is_retryable_error(exc)
                run_state.record_event(
                    "model_call_error",
                    depth,
                    call_id,
                    parent_node_id,
                    model=model,
                    is_leaf=is_leaf,
                    attempt=attempt_index + 1,
                    retrying=retrying,
                    error_type=type(exc).__name__,
                    error=str(exc),
                )
                if not retrying:
                    raise
                delay = self._retry_delay_seconds(exc, attempt_index)
                run_state.record_event(
                    "model_retry",
                    depth,
                    call_id,
                    parent_node_id,
                    model=model,
                    failed_attempt=attempt_index + 1,
                    next_attempt=attempt_index + 2,
                    delay_seconds=delay,
                    error_type=type(exc).__name__,
                )
                await self._wait_for_retry(run_state, delay)
                continue
            run_state.record_event(
                "model_call_end",
                depth,
                call_id,
                parent_node_id,
                model=model,
                is_leaf=is_leaf,
                attempt=attempt_index + 1,
                **self._content_data(response=text),
            )
            # A synchronous event handler can consume the remaining deadline.
            self._check_budget_deadline(run_state)
            return text
        raise AssertionError("unreachable")

    def _completion_kwargs(self, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Merge common provider arguments for one LiteLLM request."""
        call_kwargs = {**self.llm_kwargs, **overrides}
        forbidden_retry_keys = {"max_retries", "num_retries"} & call_kwargs.keys()
        if forbidden_retry_keys:
            names = ", ".join(sorted(forbidden_retry_keys))
            raise ValueError(f"Use RLM max_retries instead of LiteLLM retry options: {names}")
        call_kwargs["num_retries"] = 0
        if self.api_base:
            call_kwargs["api_base"] = self.api_base
        if self.api_key:
            call_kwargs["api_key"] = self.api_key
        return call_kwargs

    async def _request_completion(
        self,
        run_state: RunState,
        model: str,
        messages: List[Message],
        completion_kwargs: Dict[str, Any],
    ) -> Any:
        """Make one provider request within the remaining run deadline."""
        remaining = run_state.budget.remaining_seconds()
        completion = self.completion_handler or litellm.acompletion
        if remaining is None:
            return await completion(
                model=model,
                messages=messages,
                **completion_kwargs,
            )
        if remaining <= 0:
            self._check_budget_deadline(run_state)
        task = asyncio.ensure_future(
            completion(
                model=model,
                messages=messages,
                **completion_kwargs,
            )
        )
        try:
            return await asyncio.wait_for(task, timeout=remaining)
        except asyncio.TimeoutError as exc:
            if task.done() and not task.cancelled():
                provider_error = task.exception()
                if provider_error is not None:
                    raise provider_error
            self._raise_budget_error(
                run_state,
                BudgetExceededError(
                    "elapsed_seconds",
                    cast(float, run_state.budget.max_elapsed_seconds),
                    cast(float, run_state.budget.max_elapsed_seconds),
                ),
            )
            raise AssertionError("unreachable") from exc

    def _reserve_model_call(
        self,
        run_state: RunState,
        model: str,
        depth: int,
        *,
        is_leaf: bool = False,
        is_retry: bool = False,
    ) -> None:
        """Reserve and record one provider request for the shared tree."""
        try:
            run_state.budget.reserve_call()
        except BudgetExceededError as exc:
            self._raise_budget_error(run_state, exc)
        run_state.usage.record_call(model, depth, is_leaf=is_leaf, is_retry=is_retry)

    def _check_budget_deadline(self, run_state: RunState) -> None:
        try:
            run_state.budget.check_deadline()
        except BudgetExceededError as exc:
            self._raise_budget_error(run_state, exc)

    def _remaining_repl_timeout(self, run_state: RunState) -> Tuple[Optional[float], bool]:
        """Cap one REPL exchange by both its local limit and the tree deadline."""
        remaining = run_state.budget.remaining_seconds()
        if remaining is None:
            return None, False
        if remaining <= 0:
            self._check_budget_deadline(run_state)
        return min(self.repl_timeout, remaining), remaining <= self.repl_timeout

    def _raise_elapsed_budget_error(self, run_state: RunState) -> NoReturn:
        """Raise the standard elapsed-time error with partial run statistics."""
        limit = cast(float, run_state.budget.max_elapsed_seconds)
        self._raise_budget_error(
            run_state,
            BudgetExceededError("elapsed_seconds", limit, limit),
        )

    def _raise_budget_error(self, run_state: RunState, error: BudgetExceededError) -> NoReturn:
        """Attach partial tree statistics before surfacing a budget error."""
        error.stats = self._stats_snapshot(run_state)
        raise error

    def _new_run_budget(self) -> RunBudget:
        """Create a fresh budget for one root completion tree."""
        return RunBudget(
            max_calls=self.max_total_calls,
            max_tokens=self.max_total_tokens,
            max_cost_usd=self.max_total_cost_usd,
            max_elapsed_seconds=self.max_elapsed_seconds,
        )

    def _new_run_state(self, loop: Optional[asyncio.AbstractEventLoop] = None) -> RunState:
        """Create isolated mutable state for one root invocation."""
        return RunState(
            UsageTracker(), self._new_run_budget(), loop, event_handler=self.event_handler
        )

    def _state_for_call(self, run_state: Optional[RunState]) -> RunState:
        """Resolve explicit, inherited, or protected-helper state."""
        state = run_state or self._inherited_run_state or self._direct_run_state
        try:
            state.attach_loop(asyncio.get_running_loop())
        except RuntimeError:
            pass
        if run_state is None and self._inherited_run_state is None:
            self._publish_run_state(state)
        return state

    def _publish_run_state(self, run_state: RunState) -> None:
        """Expose the most recently completed or directly used state via stats."""
        with self._state_lock:
            self._last_run_state = run_state

    def _record_response(self, run_state: RunState, model: str, response: Any) -> None:
        run_state.usage.record_response(model, response, self._get_response_cost(response))
        stats = run_state.usage.snapshot()
        try:
            run_state.budget.record_usage(stats["total_tokens"], stats["estimated_cost_usd"])
        except BudgetExceededError as exc:
            self._raise_budget_error(run_state, exc)

    @staticmethod
    def _response_text_info(response: Any) -> tuple[str, bool]:
        """Return normalized response text and whether ``None`` became an empty string."""

        def field(value: Any, name: str) -> Any:
            if isinstance(value, dict):
                return value.get(name)
            return getattr(value, name, None)

        choices = field(response, "choices")
        if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)) or not choices:
            raise ProviderResponseError("LLM response did not contain a non-empty choices list")
        message = field(choices[0], "message")
        if message is None:
            raise ProviderResponseError("LLM response choice did not contain a message")
        content = field(message, "content")
        if content is None:
            return "", True
        if not isinstance(content, str):
            raise ProviderResponseError("LLM response text content must be a string or None")
        return content, False

    @staticmethod
    def _response_text(response: Any) -> str:
        """Return normalized text from a LiteLLM-compatible response."""
        return RLM._response_text_info(response)[0]

    @staticmethod
    def _is_retryable_error(error: BaseException) -> bool:
        """Return whether a provider failure is normally safe to retry."""
        if isinstance(error, (BudgetExceededError, asyncio.CancelledError)):
            return False
        if isinstance(error, (ProviderResponseError, asyncio.TimeoutError)):
            return True

        retryable_litellm_names = (
            "APIConnectionError",
            "InternalServerError",
            "RateLimitError",
            "ServiceUnavailableError",
            "Timeout",
        )
        for name in retryable_litellm_names:
            exception_type = getattr(litellm, name, None)
            if isinstance(exception_type, type) and isinstance(error, exception_type):
                return True

        status_code = getattr(error, "status_code", None)
        response = getattr(error, "response", None)
        if status_code is None and response is not None:
            status_code = getattr(response, "status_code", None)
        if not isinstance(status_code, (int, str)):
            return False
        try:
            status = int(status_code)
        except (TypeError, ValueError):
            return False
        return status in {408, 409, 425, 429} or status >= 500

    def _retry_delay_seconds(self, error: BaseException, retry_index: int) -> float:
        """Return exponential delay, respecting a numeric Retry-After header."""
        delay: float = self.retry_backoff_seconds * (2**retry_index)
        response = getattr(error, "response", None)
        headers = getattr(error, "headers", None)
        if headers is None and response is not None:
            headers = getattr(response, "headers", None)
        if headers is not None:
            try:
                retry_after = headers.get("Retry-After", headers.get("retry-after"))
                delay = max(delay, float(retry_after)) if retry_after is not None else delay
            except (AttributeError, TypeError, ValueError):
                pass
        return delay

    async def _wait_for_retry(self, run_state: RunState, delay: float) -> None:
        """Wait for a retry without allowing backoff to cross the run deadline."""
        remaining = run_state.budget.remaining_seconds()
        if remaining is not None and delay >= remaining:
            limit = cast(float, run_state.budget.max_elapsed_seconds)
            self._raise_budget_error(
                run_state, BudgetExceededError("elapsed_seconds", limit, limit)
            )
        if delay > 0:
            await asyncio.sleep(delay)
        else:
            await asyncio.sleep(0)
        self._check_budget_deadline(run_state)

    @staticmethod
    def _get_response_cost(response: Any) -> Optional[float]:
        """Return LiteLLM's best-effort response cost without affecting completion."""
        if isinstance(response, dict) and response.get("billing_mode") == "subscription":
            return None
        hidden_params = getattr(response, "_hidden_params", None)
        if isinstance(hidden_params, dict):
            response_cost = hidden_params.get("response_cost")
            if isinstance(response_cost, (int, float)):
                return float(response_cost)
        try:
            response_cost = litellm.completion_cost(completion_response=response)
        except Exception:
            return None
        if isinstance(response_cost, (int, float)):
            return float(response_cost)
        return None

    def _build_repl_env(
        self,
        query: str,
        context: str,
        run_state: Optional[RunState] = None,
        node_id: str = "",
    ) -> Dict[str, Any]:
        """Build the names exposed to restricted Python code."""
        state = self._state_for_call(run_state)
        rlm_node_id = node_id or state.next_node_id("rlm")
        env: Dict[str, Any] = {
            "context": context,
            "query": query,
            "answer": {"content": "", "ready": False},
            "re": re,
        }
        if state.sources is not None:
            # Local search runs inside the worker so it shares its hard timeout.
            # Keep the immutable page tuple in the parent for worker recovery.
            env["_source_documents"] = state.sources.documents
        if self.max_depth == 0:
            return env

        llm_query = self._make_llm_query(state, rlm_node_id)
        rlm_query = self._make_rlm_query(state, rlm_node_id)
        env.update(
            {
                "llm_query": llm_query,
                "rlm_query": rlm_query,
                "recursive_llm": rlm_query,
                "llm_query_batched": self._make_batched_query(llm_query, state),
                "rlm_query_batched": self._make_batched_query(rlm_query, state),
            }
        )
        return env

    def _make_llm_query(
        self, run_state: Optional[RunState] = None, node_id: str = ""
    ) -> Callable[..., str]:
        """Create the direct plain-LM function exposed in the REPL."""
        state = self._state_for_call(run_state)
        parent_node_id = node_id or state.next_node_id("rlm")

        def llm_query(
            sub_query: str,
            sub_context: str = "",
            model: Optional[str] = None,
        ) -> str:
            return self._run_callback(
                self._call_leaf(
                    sub_query,
                    sub_context,
                    model,
                    _run_state=state,
                    _node_id=parent_node_id,
                ),
                state,
            )

        return llm_query

    def _make_rlm_query(
        self, run_state: Optional[RunState] = None, node_id: str = ""
    ) -> Callable[[str, str], str]:
        """Create the recursive function with a plain-LM boundary fallback."""
        state = self._state_for_call(run_state)
        parent_node_id = node_id or state.next_node_id("rlm")

        async def call(sub_query: str, sub_context: str = "") -> str:
            if self._current_depth + 1 >= self.max_depth:
                return await self._call_leaf(
                    sub_query,
                    sub_context,
                    _run_state=state,
                    _node_id=parent_node_id,
                )

            child_node_id = state.next_node_id("rlm")
            child = RLM(
                model=self.recursive_model,
                recursive_model=self.recursive_model,
                api_base=self.api_base,
                api_key=self.api_key,
                max_depth=self.max_depth,
                max_iterations=self.max_iterations,
                repl_timeout=self.repl_timeout,
                max_output_chars=self.max_output_chars,
                repl_max_snapshot_bytes=self.repl_max_snapshot_bytes,
                repl_memory_limit_mb=self.repl_resource_limits.memory_mb,
                repl_cpu_time_limit_seconds=self.repl_resource_limits.cpu_time_seconds,
                repl_max_open_files=self.repl_resource_limits.max_open_files,
                max_concurrent_subcalls=self.max_concurrent_subcalls,
                max_total_calls=self.max_total_calls,
                max_total_tokens=self.max_total_tokens,
                max_total_cost_usd=self.max_total_cost_usd,
                max_elapsed_seconds=self.max_elapsed_seconds,
                max_retries=self.max_retries,
                retry_backoff_seconds=self.retry_backoff_seconds,
                capture_trajectory_content=self.capture_trajectory_content,
                event_handler=self.event_handler,
                completion_handler=self.completion_handler,
                _current_depth=self._current_depth + 1,
                _run_state=state,
                _node_id=child_node_id,
                _parent_node_id=parent_node_id,
                **self.llm_kwargs,
            )
            return await child.acomplete(sub_query, sub_context)

        def rlm_query(sub_query: str, sub_context: str = "") -> str:
            return self._run_callback(call(sub_query, sub_context), state)

        return rlm_query

    def _make_batched_query(
        self,
        query_fn: Callable[[str, str], str],
        run_state: Optional[RunState] = None,
    ) -> Callable[[Sequence[str], Optional[Sequence[str]]], List[str]]:
        """Create an ordered, bounded-concurrency batch wrapper."""
        state = self._state_for_call(run_state)

        async def run_batch(
            queries: Sequence[str],
            contexts: Optional[Sequence[str]],
        ) -> List[str]:
            query_list = list(queries)
            context_list = list(contexts) if contexts is not None else [""] * len(query_list)
            if len(query_list) != len(context_list):
                raise ValueError("queries and contexts must have the same length")
            semaphore = asyncio.Semaphore(self.max_concurrent_subcalls)

            async def run_one(item_query: str, item_context: str) -> str:
                async with semaphore:
                    try:
                        self._check_budget_deadline(state)
                        return await asyncio.to_thread(query_fn, item_query, item_context)
                    except BudgetExceededError:
                        raise
                    except Exception as exc:
                        return f"Error: {exc}"

            tasks = [
                asyncio.create_task(run_one(item_query, item_context))
                for item_query, item_context in zip(query_list, context_list)
            ]
            try:
                return await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        def batched(
            queries: Sequence[str],
            contexts: Optional[Sequence[str]] = None,
        ) -> List[str]:
            return self._run_callback(run_batch(queries, contexts), state)

        return batched

    def _run_callback(self, awaitable: Coroutine[Any, Any, T], run_state: RunState) -> T:
        """Run a REPL callback on its owning completion loop when available."""
        loop = run_state.loop
        if loop is not None and loop.is_running():
            return run_state.submit_callback(awaitable).result()
        return _run_sync(awaitable)

    @property
    def stats(self) -> Dict[str, Any]:
        """Return aggregate statistics for the latest full recursion tree."""
        with self._state_lock:
            run_state = self._last_run_state
        return self._stats_snapshot(run_state)

    @property
    def trajectory(self) -> Tuple[TrajectoryEvent, ...]:
        """Return a detached trajectory for the latest run, including failed runs."""
        with self._state_lock:
            run_state = self._last_run_state
        return run_state.trajectory()

    def _result_config(self) -> Dict[str, Any]:
        """Return a secret-free snapshot of public run configuration."""
        return {
            "model": self.model,
            "recursive_model": self.recursive_model,
            "max_depth": self.max_depth,
            "max_iterations": self.max_iterations,
            "repl_timeout": self.repl_timeout,
            "max_output_chars": self.max_output_chars,
            "repl_max_snapshot_bytes": self.repl_max_snapshot_bytes,
            "max_concurrent_subcalls": self.max_concurrent_subcalls,
            "max_total_calls": self.max_total_calls,
            "max_total_tokens": self.max_total_tokens,
            "max_total_cost_usd": self.max_total_cost_usd,
            "max_elapsed_seconds": self.max_elapsed_seconds,
            "max_retries": self.max_retries,
            "retry_backoff_seconds": self.retry_backoff_seconds,
            "capture_trajectory_content": self.capture_trajectory_content,
            "final_answer_validator": self.final_answer_validator is not None,
        }

    def _stats_snapshot(self, run_state: RunState) -> Dict[str, Any]:
        """Return current completion-tree statistics, including its budget."""
        stats = run_state.usage.snapshot()
        stats["iterations"] = run_state.iterations_at(self._current_depth)
        stats["depth"] = self._current_depth
        stats["budget"] = run_state.budget.snapshot()
        return stats
