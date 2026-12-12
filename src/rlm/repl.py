"""Persistent restricted Python executor with a hard per-step timeout."""

from __future__ import annotations

import ast
import importlib
import multiprocessing
import operator
import pickle
import threading
import time
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from types import ModuleType
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, cast

from RestrictedPython import (
    compile_restricted_exec,
    limited_builtins,
    safe_globals,
    utility_builtins,
)
from RestrictedPython.Guards import (
    full_write_guard,
    guarded_iter_unpack_sequence,
    guarded_unpack_sequence,
    safer_getattr,
)
from RestrictedPython.PrintCollector import PrintCollector

from .sources import SourceCorpus, SourceDocument

try:
    import resource as resource_module
except ImportError:  # pragma: no cover - exercised by the Windows CI job
    resource_module = None  # type: ignore[assignment]

_resource: Any = resource_module


class REPLError(Exception):
    """Error during REPL execution."""


class REPLTimeoutError(REPLError):
    """A REPL step exceeded its local execution budget."""


@dataclass(frozen=True)
class WorkerResourceLimits:
    """Optional operating-system limits applied inside the REPL worker."""

    memory_mb: Optional[int] = None
    cpu_time_seconds: Optional[int] = None
    max_open_files: Optional[int] = None

    def __post_init__(self) -> None:
        for name, value in (
            ("memory_mb", self.memory_mb),
            ("cpu_time_seconds", self.cpu_time_seconds),
            ("max_open_files", self.max_open_files),
        ):
            if value is not None and value <= 0:
                raise ValueError(f"{name} must be greater than zero when provided")
        if self.max_open_files is not None and self.max_open_files < 16:
            raise ValueError("max_open_files must be at least 16 when provided")

    @property
    def configured(self) -> bool:
        """Return whether at least one operating-system limit is set."""
        return any(
            value is not None
            for value in (self.memory_mb, self.cpu_time_seconds, self.max_open_files)
        )


def _apply_resource_limits(limits: WorkerResourceLimits) -> None:
    """Apply configured POSIX limits in the disposable worker process."""
    if not limits.configured:
        return
    if _resource is None:
        raise RuntimeError("REPL worker resource limits are unavailable on this platform")

    def set_limit(kind_name: str, value: int) -> None:
        kind = getattr(_resource, kind_name, None)
        if kind is None:
            raise RuntimeError(f"{kind_name} is unavailable on this platform")
        _soft, hard = _resource.getrlimit(kind)
        infinity = _resource.RLIM_INFINITY
        target = value if hard == infinity else min(value, hard)
        _resource.setrlimit(kind, (target, target))

    if limits.memory_mb is not None:
        set_limit("RLIMIT_AS", limits.memory_mb * 1024 * 1024)
    if limits.cpu_time_seconds is not None:
        set_limit("RLIMIT_CPU", limits.cpu_time_seconds)
    if limits.max_open_files is not None:
        set_limit("RLIMIT_NOFILE", limits.max_open_files)


_RESULT_NAME = "rlm_internal_last_result"
_RESERVED_NAMES = {
    "context",
    "query",
    "answer",
    "SHOW_VARS",
    "_print",
    _RESULT_NAME,
}


def _is_picklable(value: Any) -> bool:
    """Return whether a value can cross the worker process boundary."""
    try:
        pickle.dumps(value)
    except (pickle.PickleError, TypeError, AttributeError):
        return False
    return True


def _extract_code(text: str) -> str:
    """Extract the first Markdown code block when one is present."""
    for marker in ("```python", "```"):
        if marker in text:
            start = text.find(marker) + len(marker)
            end = text.find("```", start)
            if end != -1:
                return text[start:end].strip()
    return text


_INPLACE_OPERATORS: Dict[str, Callable[[Any, Any], Any]] = {
    "+=": operator.iadd,
    "-=": operator.isub,
    "*=": operator.imul,
    "/=": operator.itruediv,
    "//=": operator.ifloordiv,
    "%=": operator.imod,
    "**=": operator.ipow,
    "<<=": operator.ilshift,
    ">>=": operator.irshift,
    "|=": operator.ior,
    "^=": operator.ixor,
    "&=": operator.iand,
}


def _inplace_var(op: str, left: Any, right: Any) -> Any:
    """Handle RestrictedPython's name-only augmented assignments on built-ins."""
    if op not in _INPLACE_OPERATORS or type(left) not in (
        bool,
        int,
        float,
        complex,
        str,
        bytes,
        bytearray,
        tuple,
        list,
        dict,
        set,
        frozenset,
    ):
        raise TypeError(f"Unsupported augmented assignment: {type(left).__name__} {op}")
    return _INPLACE_OPERATORS[op](left, right)


def _build_globals() -> Dict[str, Any]:
    """Build the fixed global namespace used by the restricted worker."""
    restricted_globals: Dict[str, Any] = safe_globals.copy()
    restricted_globals.update(limited_builtins)
    restricted_globals.update(utility_builtins)
    allowed_imports = {"collections", "datetime", "json", "math", "re"}

    def safe_import(
        name: str,
        _globals: Any = None,
        _locals: Any = None,
        _fromlist: Any = (),
        level: int = 0,
    ) -> ModuleType:
        if level != 0 or name not in allowed_imports:
            raise ImportError(f"Import of {name!r} is not allowed")
        return importlib.import_module(name)

    restricted_builtins = dict(restricted_globals.get("__builtins__", {}))
    restricted_builtins["__import__"] = safe_import
    restricted_globals["__builtins__"] = restricted_builtins
    restricted_globals.update(
        {
            "_iter_unpack_sequence_": guarded_iter_unpack_sequence,
            "_unpack_sequence_": guarded_unpack_sequence,
            "_getattr_": safer_getattr,
            "_getitem_": lambda obj, index: obj[index],
            "_getiter_": iter,
            "_print_": PrintCollector,
            "_write_": full_write_guard,
            "_inplacevar_": _inplace_var,
            "__import__": safe_import,
            "_import_": safe_import,
            "len": len,
            "str": str,
            "int": int,
            "float": float,
            "bool": bool,
            "list": list,
            "dict": dict,
            "tuple": tuple,
            "set": set,
            "frozenset": frozenset,
            "bytes": bytes,
            "bytearray": bytearray,
            "range": range,
            "enumerate": enumerate,
            "zip": zip,
            "map": map,
            "filter": filter,
            "reversed": reversed,
            "iter": iter,
            "next": next,
            "sorted": sorted,
            "sum": sum,
            "min": min,
            "max": max,
            "any": any,
            "all": all,
            "abs": abs,
            "round": round,
            "pow": pow,
            "divmod": divmod,
            "chr": chr,
            "ord": ord,
            "hex": hex,
            "oct": oct,
            "bin": bin,
            "repr": repr,
            "ascii": ascii,
            "format": format,
            "isinstance": isinstance,
            "issubclass": issubclass,
            "callable": callable,
            "type": type,
            "hasattr": hasattr,
            "True": True,
            "False": False,
            "None": None,
        }
    )

    import json
    import math
    import re
    from collections import Counter, defaultdict
    from datetime import datetime, timedelta

    restricted_globals.update(
        {
            "re": re,
            "json": json,
            "math": math,
            "datetime": datetime,
            "timedelta": timedelta,
            "Counter": Counter,
            "defaultdict": defaultdict,
        }
    )
    return restricted_globals


def _make_callback_proxy(connection: Connection, name: str) -> Callable[..., Any]:
    """Create a worker-side proxy for a callback owned by the parent."""

    def proxy(*args: Any, **kwargs: Any) -> Any:
        connection.send(
            {
                "type": "callback",
                "name": name,
                "args": args,
                "kwargs": kwargs,
            }
        )
        message = connection.recv()
        if message.get("type") != "callback_result":
            raise RuntimeError("Invalid callback response from the parent process")
        if message.get("error") is not None:
            raise RuntimeError(str(message["error"]))
        return message.get("value")

    return proxy


def _snapshot_environment(
    env: Dict[str, Any],
    callback_names: Set[str],
    runtime_names: Set[str],
    max_snapshot_bytes: int,
) -> Tuple[Dict[str, Any], Tuple[str, ...]]:
    """Copy bounded user state back to the parent, preferring small values."""
    snapshot: Dict[str, Any] = {}
    omitted = []
    candidates = []
    excluded = _RESERVED_NAMES | callback_names | runtime_names
    for name, value in env.items():
        if name.startswith("_") or name in excluded or isinstance(value, ModuleType):
            continue
        try:
            serialized_size = len(pickle.dumps(value, protocol=pickle.HIGHEST_PROTOCOL))
        except (pickle.PickleError, TypeError, AttributeError):
            omitted.append(name)
            continue
        candidates.append((serialized_size, name, value))

    used_bytes = 0
    for serialized_size, name, value in sorted(candidates, key=lambda item: item[0]):
        if used_bytes + serialized_size > max_snapshot_bytes:
            omitted.append(name)
            continue
        snapshot[name] = value
        used_bytes += serialized_size
    return snapshot, tuple(omitted)


def _execute_code(code: str, env: Dict[str, Any]) -> str:
    """Execute one step and evaluate its final expression exactly once."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        raise REPLError(f"Compilation error: {exc.msg}") from exc

    env.pop(_RESULT_NAME, None)
    if tree.body and isinstance(tree.body[-1], ast.Expr):
        final_expression = tree.body[-1]
        tree.body[-1] = ast.copy_location(
            ast.Assign(
                targets=[ast.Name(id=_RESULT_NAME, ctx=ast.Store())],
                value=final_expression.value,
            ),
            final_expression,
        )
        ast.fix_missing_locations(tree)

    compiled = compile_restricted_exec(ast.unparse(tree))
    if compiled.errors:
        raise REPLError(f"Compilation error: {', '.join(compiled.errors)}")
    if compiled.code is None:
        raise REPLError("Compilation did not produce executable code")

    # A single namespace preserves normal Python lookup semantics inside nested
    # scopes such as comprehensions on every supported Python version.
    exec(compiled.code, env, env)

    output = ""
    collector = env.get("_print")
    if collector is not None and hasattr(collector, "txt"):
        output = "".join(collector.txt)

    result = env.pop(_RESULT_NAME, None)
    if result is not None:
        output += f"{result}\n"
    return output.strip() or "Code executed successfully (no output)"


def _source_helpers(
    connection: Connection, documents: Sequence[SourceDocument]
) -> Dict[str, Callable[..., Any]]:
    """Keep local source computation inside the killable REPL process.

    Source events contain only identifiers, coordinates, and content lengths.
    Source quotations and search strings never travel through this event channel.
    """
    corpus = SourceCorpus(documents)

    def emit(kind: str, data: Dict[str, Any]) -> None:
        connection.send({"type": "source_event", "kind": kind, "data": data})

    def read_source(
        document_id: str, page: int, start: int = 0, end: Optional[int] = None
    ) -> Dict[str, Any]:
        citation = corpus.read(document_id, page, start, end)
        emit(
            "source_read",
            {
                **{key: value for key, value in citation.items() if key != "quote"},
                "quote_chars": len(citation["quote"]),
            },
        )
        return citation

    def search_sources(
        term: str,
        document_id: Optional[str] = None,
        limit: int = 10,
        window: int = 200,
    ) -> List[Dict[str, Any]]:
        matches = corpus.search(term, document_id, limit, window)
        emit(
            "source_search",
            {"document_id": document_id, "matches": len(matches), "term_chars": len(term)},
        )
        return matches

    return {
        "source_manifest": corpus.manifest,
        "read_source": read_source,
        "search_sources": search_sources,
    }


def _truncate_output(output: str, max_output_chars: int) -> str:
    """Bound an observation, including exception text that may contain source data."""
    if len(output) <= max_output_chars:
        return output
    return (
        f"{output[:max_output_chars]}\n\n"
        f"[Output truncated: {len(output)} chars total, showing first {max_output_chars}]"
    )


def _worker_main(
    connection: Connection,
    initial_env: Dict[str, Any],
    callback_names: Set[str],
    max_output_chars: int,
    max_snapshot_bytes: int,
    resource_limits: WorkerResourceLimits,
) -> None:
    """Serve execution requests while preserving state between REPL steps."""
    try:
        _apply_resource_limits(resource_limits)
    except BaseException as exc:
        connection.send({"type": "startup_error", "error": str(exc)})
        connection.close()
        return
    env = _build_globals()
    runtime_names = set(env)
    source_documents = initial_env.pop("_source_documents", None)
    env.update(initial_env)
    env.setdefault("answer", {"content": "", "ready": False})
    for name in callback_names:
        env[name] = _make_callback_proxy(connection, name)
    if source_documents is not None:
        helpers = _source_helpers(connection, source_documents)
        env.update(helpers)
        runtime_names.update(helpers)
    snapshot_names = set(initial_env) - _RESERVED_NAMES - runtime_names

    def show_vars() -> Dict[str, str]:
        return {
            name: type(value).__name__
            for name, value in env.items()
            if not name.startswith("_") and name not in callback_names and name not in runtime_names
        }

    env["SHOW_VARS"] = show_vars

    def clear_publication() -> None:
        answer = env.get("answer")
        if isinstance(answer, dict) and answer.get("ready"):
            answer["ready"] = False

    def snapshot_data() -> Dict[str, Any]:
        nonlocal snapshot_names
        snapshot, omitted = _snapshot_environment(
            env, callback_names, runtime_names, max_snapshot_bytes
        )
        removed = tuple(sorted(snapshot_names - snapshot.keys()))
        snapshot_names = set(snapshot)
        return {
            "snapshot": snapshot,
            "snapshot_omitted": omitted,
            "snapshot_removed": removed,
        }

    connection.send({"type": "ready"})

    while True:
        try:
            message = connection.recv()
        except EOFError:
            break

        command = message.get("command")
        if command == "close":
            break
        if command == "get_variable":
            name = str(message.get("name", ""))
            found = name in env and _is_picklable(env[name])
            connection.send(
                {
                    "type": "variable",
                    "found": found,
                    "value": env.get(name) if found else None,
                }
            )
            continue
        if command == "reset_final_answer":
            clear_publication()
            connection.send({"type": "final_answer_reset"})
            continue
        if command != "execute":
            connection.send({"type": "error", "error": "Unknown REPL command"})
            continue

        env.pop("_print", None)
        try:
            output = _execute_code(str(message.get("code", "")), env)
            answer = env.get("answer")
            final_answer: Optional[str] = None
            if isinstance(answer, dict) and answer.get("ready"):
                final_answer = str(answer.get("content", ""))
            connection.send(
                {
                    "type": "result",
                    "output": _truncate_output(output, max_output_chars),
                    **snapshot_data(),
                    "final_answer": final_answer,
                }
            )
        except BaseException as exc:
            # Preserve work for repair, but a failed step cannot submit on the next turn.
            clear_publication()
            try:
                connection.send(
                    {
                        "type": "error",
                        "error": _truncate_output(str(exc), max_output_chars),
                        **snapshot_data(),
                    }
                )
            except (BrokenPipeError, EOFError, OSError):
                break

    connection.close()


class REPLExecutor:
    """Persistent restricted Python executor backed by an isolated worker process."""

    def __init__(
        self,
        timeout: float = 5,
        max_output_chars: int = 2000,
        max_snapshot_bytes: int = 1_000_000,
        resource_limits: Optional[WorkerResourceLimits] = None,
        source_event_handler: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        """Initialize the executor with a hard local-code timeout."""
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        if max_output_chars <= 0:
            raise ValueError("max_output_chars must be greater than zero")
        if max_snapshot_bytes <= 0:
            raise ValueError("max_snapshot_bytes must be greater than zero")
        self.timeout = float(timeout)
        self.max_output_chars = max_output_chars
        self.max_snapshot_bytes = max_snapshot_bytes
        self.resource_limits = resource_limits or WorkerResourceLimits()
        self._source_event_handler = source_event_handler
        self._process: Optional[BaseProcess] = None
        self._connection: Optional[Connection] = None
        self._callbacks: Dict[str, Callable[..., Any]] = {}
        self._final_answer: Optional[str] = None
        self._lock = threading.RLock()
        self._aborted = threading.Event()

    def execute(self, code: str, env: Dict[str, Any], *, timeout: Optional[float] = None) -> str:
        """Execute one restricted step, preserving variables for later steps."""
        code = _extract_code(code)
        if not code.strip():
            return "No code to execute"
        wait_budget = self._resolve_timeout(timeout)
        deadline = time.monotonic() + wait_budget if timeout is not None else None

        with self._lock:
            self._ensure_worker(env, timeout=wait_budget if timeout is not None else None)
            connection = self._require_connection()
            connection.send({"command": "execute", "code": code})
            remaining = wait_budget if deadline is None else deadline - time.monotonic()
            if remaining <= 0:
                self._terminate_timed_out_worker()
                raise REPLTimeoutError(f"Execution timed out after {wait_budget:g} seconds")
            message = self._wait_for_message(remaining)
            for name in message.get("snapshot_removed", ()):
                env.pop(str(name), None)
            for name in message.get("snapshot_omitted", ()):
                env.pop(str(name), None)
            env.update(message.get("snapshot", {}))

            if message.get("type") == "error":
                raise REPLError(f"Execution error: {message.get('error', 'unknown error')}")
            if message.get("type") != "result":
                raise REPLError("Invalid response from the REPL worker")

            self._final_answer = message.get("final_answer")
            return str(message["output"])

    def get_variable(self, name: str, *, timeout: Optional[float] = None) -> Tuple[bool, Any]:
        """Read a variable from the persistent worker namespace."""
        with self._lock:
            connection = self._require_connection()
            connection.send({"command": "get_variable", "name": name})
            message = self._wait_for_message(self._resolve_timeout(timeout))
            if message.get("type") != "variable":
                raise REPLError("Invalid variable response from the REPL worker")
            return bool(message.get("found")), message.get("value")

    def pop_final_answer(self) -> Optional[str]:
        """Return and clear an answer published through the REPL answer object."""
        answer = self._final_answer
        self._final_answer = None
        return answer

    def reset_final_answer(self, *, timeout: Optional[float] = None) -> None:
        """Clear a rejected answer publication in the persistent worker."""
        with self._lock:
            connection = self._require_connection()
            connection.send({"command": "reset_final_answer"})
            message = self._wait_for_message(self._resolve_timeout(timeout))
            if message.get("type") != "final_answer_reset":
                raise REPLError("Invalid final-answer reset response from the REPL worker")
            self._final_answer = None

    def close(self) -> None:
        """Stop the worker process and release its communication channel."""
        with self._lock:
            connection = self._connection
            process = self._process
            self._connection = None
            self._process = None
            if connection is not None:
                try:
                    connection.send({"command": "close"})
                except (BrokenPipeError, EOFError, OSError):
                    pass
                connection.close()
            if process is not None:
                process.join(timeout=0.2)
                if process.is_alive():
                    process.terminate()
                    process.join(timeout=1)
                if process.is_alive():
                    process.kill()
                    process.join(timeout=1)

    def abort(self) -> None:
        """Interrupt the worker without waiting for a running exchange's lock.

        The executor cannot be reused after an abort. Normal ``close`` still
        owns connection cleanup and joining after the blocked exchange wakes.
        """
        self._aborted.set()
        process = self._process
        if process is not None:
            try:
                # Cancellation must also stop workers with a slow SIGTERM handler.
                process.kill()
            except (OSError, ValueError):
                pass  # The exchange may already have terminated the worker.

    def _ensure_worker(self, env: Dict[str, Any], *, timeout: Optional[float] = None) -> None:
        if self._aborted.is_set():
            raise REPLError("REPL execution was aborted")
        if self._process is not None and self._process.is_alive():
            return
        self.close()

        callbacks = {name: value for name, value in env.items() if callable(value)}
        initial_env = {
            name: value
            for name, value in env.items()
            if name not in callbacks and not isinstance(value, ModuleType) and _is_picklable(value)
        }
        parent_connection, child_connection = multiprocessing.get_context("spawn").Pipe()
        process = multiprocessing.get_context("spawn").Process(
            target=_worker_main,
            args=(
                child_connection,
                initial_env,
                set(callbacks),
                self.max_output_chars,
                self.max_snapshot_bytes,
                self.resource_limits,
            ),
            daemon=True,
        )
        process.start()
        child_connection.close()
        self._callbacks = callbacks
        self._connection = parent_connection
        self._process = process
        if self._aborted.is_set():
            self._terminate_timed_out_worker()
            raise REPLError("REPL execution was aborted")
        startup_timeout = 10.0 if timeout is None else min(10.0, timeout)
        if not parent_connection.poll(startup_timeout):
            self._terminate_timed_out_worker()
            raise REPLTimeoutError(f"REPL worker did not start within {startup_timeout:g} seconds")
        try:
            ready_message = parent_connection.recv()
        except (EOFError, OSError) as exc:
            self._terminate_timed_out_worker()
            raise REPLError("REPL worker exited during startup") from exc
        if ready_message.get("type") == "startup_error":
            self._terminate_timed_out_worker()
            raise REPLError(
                f"REPL worker startup failed: {ready_message.get('error', 'unknown error')}"
            )
        if ready_message.get("type") != "ready":
            self._terminate_timed_out_worker()
            raise REPLError("REPL worker returned an invalid startup response")

    def _wait_for_message(self, budget: float) -> Dict[str, Any]:
        connection = self._require_connection()
        remaining = budget
        while remaining > 0:
            started = time.monotonic()
            if not connection.poll(remaining):
                self._terminate_timed_out_worker()
                raise REPLTimeoutError(f"Execution timed out after {budget:g} seconds")
            remaining -= time.monotonic() - started
            try:
                message = connection.recv()
            except (EOFError, OSError) as exc:
                self.close()
                raise REPLError("REPL worker exited unexpectedly") from exc

            if message.get("type") == "source_event":
                handling_started = time.monotonic()
                if self._source_event_handler is not None:
                    try:
                        self._source_event_handler(str(message["kind"]), message["data"])
                    except Exception:
                        pass
                remaining -= time.monotonic() - handling_started
                continue

            if message.get("type") != "callback":
                return cast(Dict[str, Any], message)

            name = str(message.get("name", ""))
            callback = self._callbacks.get(name)
            if callback is None:
                connection.send({"type": "callback_result", "error": f"Unknown callback: {name}"})
                continue
            try:
                value = callback(*message.get("args", ()), **message.get("kwargs", {}))
                if not _is_picklable(value):
                    raise TypeError(f"Callback {name} returned a non-serializable value")
                connection.send({"type": "callback_result", "value": value, "error": None})
            except BaseException as exc:
                connection.send({"type": "callback_result", "value": None, "error": str(exc)})
                if getattr(exc, "abort_repl", False):
                    raise

        self._terminate_timed_out_worker()
        raise REPLTimeoutError(f"Execution timed out after {budget:g} seconds")

    def _resolve_timeout(self, timeout: Optional[float]) -> float:
        """Return a positive timeout capped by the executor's local limit."""
        if timeout is None:
            return self.timeout
        if timeout <= 0:
            raise ValueError("timeout must be greater than zero")
        return min(self.timeout, float(timeout))

    def _terminate_timed_out_worker(self) -> None:
        process = self._process
        connection = self._connection
        self._process = None
        self._connection = None
        if connection is not None:
            connection.close()
        if process is not None and process.is_alive():
            process.terminate()
            process.join(timeout=1)
            if process.is_alive():
                process.kill()
                process.join(timeout=1)

    def _require_connection(self) -> Connection:
        if self._connection is None:
            raise REPLError("REPL worker is not running")
        return self._connection

    def __enter__(self) -> "REPLExecutor":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
