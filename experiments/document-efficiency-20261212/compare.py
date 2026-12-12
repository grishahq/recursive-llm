"""Paired live document prompts. Consumes Codex allowance, stores full traces locally."""

import argparse
import asyncio
import json
from contextvars import ContextVar
from pathlib import Path
from unittest.mock import patch

from benchmarks import deep_document_validation as deep
from benchmarks import grounded_documents as grounded
from rlm.codex import CodexCompletion

HERE = Path(__file__).resolve().parent
ASTRA = {
    "cloud-workforce",
    "cloud-free-cash-flow",
    "cloud-distributed-profile",
    "sqlite-thread-contract",
}
VARIANT = ContextVar("variant")


async def compare(output, synthetic, scoped, sol62_cap=None):
    names = ("baseline", "scoped" if scoped else "candidate")
    prompts = {key: (HERE / f"{key}.txt").read_text(encoding="utf-8") for key in names}
    output.mkdir(exist_ok=False, parents=True)
    await CodexCompletion().check_login()
    if synthetic:
        tasks = [(task, None) for task in grounded.synthetic_tasks()]
    else:
        manifest = deep.prepare(output)
        if (
            manifest["gold_sha256"]
            != "29c1cfff1f5b1c260b5e1ab3312adb7d753807576ae0e79728003de5118acec3"
        ):
            raise ValueError("Unexpected gold dataset")
        tasks = [
            (item.task, item)
            for item in deep.build_tasks(grounded.load_public_documents(grounded.DEFAULT_DIRECTORY))
        ]

    sem = asyncio.Semaphore(1 if sol62_cap else (2 if synthetic else 3))
    rate_limited = asyncio.Event()

    async def run(task, item, model, effort, name):
        async with sem:
            if rate_limited.is_set():
                return
            VARIANT.set(name)
            args = argparse.Namespace(
                model=model,
                reasoning_effort=effort,
                max_calls=10,
                max_iterations=10,
                max_tokens=150000,
                max_output_chars=sol62_cap or 16000,
                timeout=240,
                call_timeout=150,
            )
            record = await grounded.run_one(task, "rlm", args)
            if "429" in (record.get("error") or {}).get("message", ""):
                rate_limited.set()
            if item is not None:
                record["grade"] = (
                    deep.grade(item, record["raw_answer"])
                    if record["raw_answer"]
                    else {"passed": False}
                )
                record["dataset_version"] = deep.DATASET_VERSION
                record["grader_version"] = deep.GRADER_VERSION
            record["variant"] = name
            path = output / f"{effort}_{task.name}_{name}.json"
            path.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
            print(
                path.name,
                record["grade"]["passed"],
                record["transport_usage"]["total_tokens"],
                flush=True,
            )

    jobs = []
    models = (("gpt-6.3-astra", "ultra"), ("gpt-6.1-sol", "low"))
    if sol62_cap:
        models = (("gpt-6.2-sol", "low"),)
    for model, effort in models:
        for task, item in tasks:
            if effort == "ultra" and task.name not in ASTRA:
                continue
            order = names if len(jobs) % 4 == 0 else reversed(names)
            jobs.extend(run(task, item, model, effort, name) for name in order)
    # Task-local choice keeps concurrent model conversations independent.
    with patch("rlm.core.build_document_prompt", new=lambda **kwargs: prompts[VARIANT.get()]):
        await asyncio.gather(*jobs)
    if rate_limited.is_set():
        raise SystemExit("Stopped after HTTP 429. Incomplete attempts are retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--scoped",
        action="store_true",
        help="Compare the multi-document follow-up against baseline",
    )
    parser.add_argument(
        "--sol62-cap",
        type=int,
        choices=(2000, 16000),
        help="Run the 12 public pairs with GPT-6.2 Sol at this observation limit",
    )
    options = parser.parse_args()
    if options.sol62_cap and (options.synthetic or options.scoped):
        parser.error("--sol62-cap requires the public suite")
    asyncio.run(
        compare(
            options.output, options.synthetic or options.scoped, options.scoped, options.sol62_cap
        )
    )
