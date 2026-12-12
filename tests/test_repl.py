"""Tests for REPL executor."""

import pytest
import re
import time
from unittest.mock import patch

from rlm.repl import (
    REPLError,
    REPLExecutor,
    REPLTimeoutError,
    WorkerResourceLimits,
    _apply_resource_limits,
    _extract_code,
    _is_picklable,
    _resource,
)


@pytest.fixture
def repl():
    """Create REPL executor."""
    executor = REPLExecutor()
    yield executor
    executor.close()


def test_simple_expression(repl):
    """Test simple expression."""
    env = {}
    repl.execute("x = 5 + 3", env)
    assert env["x"] == 8


def test_augmented_assignment_in_aggregation_preserves_list_aliases(repl):
    env = {"context": "30 10 2"}
    repl.execute("total = 0\nrows = []\nalias = rows", env)
    repl.execute(
        "for value in context.split():\n"
        "    total += int(value)\n"
        "    rows += [value]\n"
        "total //= 2",
        env,
    )
    assert env["total"] == 21
    assert env["alias"] == ["30", "10", "2"]
    assert "_inplacevar_" not in env


def test_augmented_assignment_keeps_restricted_targets(repl):
    for target in ("items[0]", "items.value"):
        with pytest.raises(REPLError, match="Augmented assignment"):
            repl.execute(f"{target} += 1", {})
    with pytest.raises(REPLError, match="Unsupported augmented assignment"):
        repl.execute("value = None\nvalue += 1", {})


def test_string_operations(repl):
    """Test string operations on context."""
    env = {"context": "Hello World"}
    repl.execute("result = context[:5]", env)
    assert env["result"] == "Hello"


def test_regex_operations(repl):
    """Test regex operations."""
    env = {"context": "The year is 2025", "re": re}
    repl.execute("matches = re.findall(r'\\d+', context)", env)
    assert env["matches"] == ["2025"]


def test_print_output(repl):
    """Test capturing print output."""
    env = {}
    result = repl.execute("print('Hello')", env)
    assert "Hello" in result


def test_multiline_code(repl):
    """Test multiline code."""
    code = """
x = 10
y = 20
z = x + y
print(z)
"""
    env = {}
    result = repl.execute(code, env)
    assert "30" in result


def test_code_block_extraction(repl):
    """Test extracting code from markdown blocks."""
    text = """
Here's some code:
```python
x = 5
print(x)
```
"""
    env = {}
    repl.execute(text, env)
    assert env["x"] == 5


def test_list_operations(repl):
    """Test list operations."""
    env = {}
    repl.execute("items = [1, 2, 3, 4, 5]", env)
    assert env["items"] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        ("amount, ident = max([(10, 'A'), (20, 'B')])", {"amount": 20, "ident": "B"}),
        ("first, (second, third) = [1, (2, 3)]", {"first": 1, "second": 2, "third": 3}),
        ("first, *middle, last = range(5)", {"first": 0, "middle": [1, 2, 3], "last": 4}),
    ],
)
def test_assignment_unpacking_preserves_python_semantics(repl, code, expected):
    env = {}
    repl.execute(code, env)
    assert env == expected


@pytest.mark.parametrize("raise_after_delete", [False, True])
def test_deleted_variables_are_removed_from_recovery_snapshot(repl, raise_after_delete):
    def callback():
        return "callback works"

    env = {"initial": "remove me", "context": "source", "callback": callback}
    repl.execute("del initial; result = 'old answer'", env)
    assert "initial" not in env
    code = "del result"
    if raise_after_delete:
        with pytest.raises(REPLError, match="division by zero"):
            repl.execute(code + "; 1 / 0", env)
    else:
        repl.execute(code, env)
    assert env == {"context": "source", "callback": callback}
    assert repl.get_variable("result") == (False, None)
    # A replacement worker must inherit the reconciled snapshot, not deleted values.
    repl.close()
    assert repl.execute("callback()", env) == "callback works"
    assert repl.get_variable("result") == (False, None)


def test_forbidden_import(repl):
    """Test that arbitrary imports are forbidden."""
    env = {}
    with pytest.raises(REPLError):
        repl.execute("import os", env)


def test_whitelisted_helper_imports(repl):
    """Test compatibility imports for the already exposed safe helpers."""
    env = {}
    result = repl.execute("import re, json; json.dumps(re.findall(r'\\d+', 'a12'))", env)

    assert result == '["12"]'


def test_safe_builtins(repl):
    """Test safe built-in functions."""
    env = {}
    repl.execute("result = len([1, 2, 3])", env)
    assert env["result"] == 3


def test_comprehension(repl):
    """Test list comprehension."""
    env = {"context": "Hello World"}
    repl.execute("chars = [c for c in context if c.isupper()]", env)
    assert env["chars"] == ["H", "W"]


def test_comprehension_body_can_access_repl_variables(repl):
    """Nested comprehension scopes must see persistent REPL variables."""
    env = {"context": "abcdefghij"}

    repl.execute(
        "chunks = [context[i:i+2] for i in range(0, len(context), 2)]",
        env,
    )

    assert env["chunks"] == ["ab", "cd", "ef", "gh", "ij"]


def test_runtime_helpers_stay_out_of_parent_snapshot(repl):
    """The unified namespace must not expose worker runtime helpers as user state."""
    env = {}

    repl.execute("meaning = len([40, 2])", env)

    assert env == {"meaning": 2}
    assert "len" not in repl.execute("SHOW_VARS()", env)


def test_large_snapshot_value_stays_in_worker_without_stale_parent_copy():
    """Large state remains usable in the worker but is not copied after every step."""
    executor = REPLExecutor(max_snapshot_bytes=1024)
    env = {}
    try:
        executor.execute("payload = 'small'", env)
        assert env["payload"] == "small"

        executor.execute("payload = 'x' * 5000; payload_size = len(payload)", env)

        assert "payload" not in env
        assert env["payload_size"] == 5000
        assert executor.get_variable("payload") == (True, "x" * 5000)
    finally:
        executor.close()


def test_empty_code(repl):
    """Test empty code."""
    env = {}
    result = repl.execute("", env)
    assert "No code" in result


def test_syntax_error(repl):
    """Test syntax error handling."""
    env = {}
    with pytest.raises(REPLError):
        repl.execute("x = ", env)


def test_runtime_error(repl):
    """Test runtime error handling."""
    env = {}
    with pytest.raises(REPLError):
        repl.execute("x = 1 / 0", env)


def test_final_expression_runs_once(repl):
    """Test that a stateful final expression is not evaluated twice."""
    env = {"items": [1, 2, 3]}

    result = repl.execute("items.pop()", env)

    assert result == "3"
    assert env["items"] == [1, 2]


def test_callback_runs_once(repl):
    """Test that a final callback expression has one side effect."""
    calls = []

    def callback(value):
        calls.append(value)
        return value.upper()

    env = {"callback": callback}
    result = repl.execute("callback('one')", env)

    assert result == "ONE"
    assert calls == ["one"]


def test_print_output_does_not_leak_between_steps(repl):
    """Test that every step receives a fresh print collector."""
    env = {}

    assert repl.execute("print('first')", env) == "first"
    assert repl.execute("x = 1", env) == "Code executed successfully (no output)"


def test_answer_object_publishes_final_result(repl):
    """Test the paper-compatible mutable answer object."""
    env = {"answer": {"content": "", "ready": False}}

    repl.execute("answer['content'] = 'done'; answer['ready'] = True", env)

    assert repl.pop_final_answer() == "done"
    assert repl.pop_final_answer() is None


def test_failed_step_does_not_publish_an_answer_on_the_next_success(repl):
    env = {}
    with pytest.raises(REPLError, match="bad evidence"):
        repl.execute(
            "hits = [7]\nanswer = {'content': 'stale', 'ready': True}\n"
            "raise ValueError('bad evidence')",
            env,
        )
    assert repl.execute("print(hits)", env) == "[7]"
    assert repl.pop_final_answer() is None
    repl.execute("answer.update(content='checked', ready=True)", env)
    assert repl.pop_final_answer() == "checked"


def test_rejected_answer_object_can_be_reset(repl):
    """Resetting a publication should clear readiness in the persistent worker."""
    env = {"answer": {"content": "", "ready": False}}
    repl.execute("answer['content'] = 'bad'; answer['ready'] = True", env)

    repl.reset_final_answer()
    repl.execute("answer['content'] = 'good'", env)

    assert repl.pop_final_answer() is None


def test_hard_timeout_terminates_and_recovers():
    """Test that non-terminating local code is killed and the executor restarts."""
    executor = REPLExecutor(timeout=0.5)
    try:
        executor.execute("1", {})
        started = time.monotonic()
        with pytest.raises(REPLTimeoutError, match="timed out"):
            executor.execute("while True: pass", {})
        assert time.monotonic() - started < 2
        assert executor.execute("6 * 7", {}) == "42"
    finally:
        executor.close()


def test_callback_time_is_not_charged_to_local_code_timeout():
    """Test that provider latency does not consume the Python execution budget."""
    executor = REPLExecutor(timeout=0.5)

    def slow_callback():
        time.sleep(0.7)
        return "finished"

    try:
        assert executor.execute("slow_callback()", {"slow_callback": slow_callback}) == "finished"
    finally:
        executor.close()


def test_worker_variable_lookup_and_show_vars(repl):
    """Test explicit access to persistent worker state."""
    repl.execute("meaning = 42", {})

    assert repl.get_variable("meaning") == (True, 42)
    assert repl.get_variable("missing") == (False, None)
    assert "meaning" in repl.execute("SHOW_VARS()", {})


def test_callback_errors_and_non_serializable_results(repl):
    """Test that callback boundary failures become ordinary REPL errors."""

    def raises():
        raise RuntimeError("callback failed")

    def returns_lambda():
        return lambda: None

    with pytest.raises(REPLError, match="callback failed"):
        repl.execute("raises()", {"raises": raises, "returns_lambda": returns_lambda})
    with pytest.raises(REPLError, match="non-serializable"):
        repl.execute("returns_lambda()", {"raises": raises, "returns_lambda": returns_lambda})


def test_output_truncation():
    """Test the bounded observation returned to the model."""
    executor = REPLExecutor(max_output_chars=10)
    try:
        result = executor.execute("'x' * 50", {})
        assert result.startswith("xxxxxxxxxx")
        assert "Output truncated: 50 chars total" in result
    finally:
        executor.close()


def test_error_truncation_preserves_worker_state():
    """A long exception should be clipped like print output, leaving variables intact."""
    with REPLExecutor(max_output_chars=10) as executor:
        env = {"context": "x" * 50}
        expected = executor.execute("print(context)", env)
        with pytest.raises(REPLError) as raised:
            executor.execute("size = len(context); raise ValueError(context)", env)

        assert str(raised.value) == f"Execution error: {expected}"
        assert executor.execute("size", env) == "50"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"timeout": 0}, "timeout"), ({"max_output_chars": 0}, "max_output_chars")],
)
def test_invalid_executor_configuration(kwargs, message):
    """Test executor configuration validation."""
    with pytest.raises(ValueError, match=message):
        REPLExecutor(**kwargs)


def test_executor_requires_a_running_worker_for_variable_access():
    """Test the explicit precondition for worker-only operations."""
    executor = REPLExecutor()
    with pytest.raises(REPLError, match="not running"):
        executor.get_variable("missing")


def test_helper_edge_cases():
    """Test serialization and incomplete Markdown extraction edge cases."""
    assert not _is_picklable(lambda: None)
    assert _extract_code("```\nvalue = 1\n```") == "value = 1"
    assert _extract_code("```python\nvalue = 1") == "```python\nvalue = 1"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"memory_mb": 0},
        {"cpu_time_seconds": 0},
        {"max_open_files": 0},
        {"max_open_files": 15},
    ],
)
def test_invalid_worker_resource_limits_are_rejected(kwargs):
    """Resource limits must be positive and leave enough worker descriptors."""
    with pytest.raises(ValueError):
        WorkerResourceLimits(**kwargs)


def test_resource_limit_units_and_kinds_are_applied():
    """Configured limits must map to the expected POSIX setrlimit calls."""

    class FakeResource:
        RLIM_INFINITY = -1
        RLIMIT_AS = 1
        RLIMIT_CPU = 2
        RLIMIT_NOFILE = 3

        def __init__(self):
            self.calls = []

        def getrlimit(self, _kind):
            return (-1, self.RLIM_INFINITY)

        def setrlimit(self, kind, limits):
            self.calls.append((kind, limits))

    fake = FakeResource()
    with patch("rlm.repl._resource", fake):
        _apply_resource_limits(
            WorkerResourceLimits(memory_mb=128, cpu_time_seconds=3, max_open_files=64)
        )

    assert fake.calls == [
        (fake.RLIMIT_AS, (128 * 1024 * 1024, 128 * 1024 * 1024)),
        (fake.RLIMIT_CPU, (3, 3)),
        (fake.RLIMIT_NOFILE, (64, 64)),
    ]


def test_configured_limits_fail_explicitly_when_platform_support_is_missing():
    """Unsupported resource limits must never be silently ignored."""
    with patch("rlm.repl._resource", None):
        with pytest.raises(RuntimeError, match="unavailable"):
            _apply_resource_limits(WorkerResourceLimits(max_open_files=64))


@pytest.mark.skipif(_resource is None, reason="POSIX setrlimit is unavailable")
def test_open_file_limit_allows_normal_worker_execution():
    """A practical descriptor limit should preserve ordinary REPL behavior."""
    executor = REPLExecutor(resource_limits=WorkerResourceLimits(max_open_files=64))
    try:
        assert executor.execute("6 * 7", {}) == "42"
    finally:
        executor.close()
