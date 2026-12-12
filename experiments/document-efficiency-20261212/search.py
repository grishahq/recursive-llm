"""Measure one cold batch of searches in a fresh worker. No model calls."""

import argparse
import hashlib
import json
import time

from rlm import SourceCorpus, SourceDocument
from rlm.repl import REPLExecutor, REPLTimeoutError

TERMS = (
    "taxation",
    "subsidiary",
    "capitalization",
    "penalties",
    "supervision",
    "contractual",
    "royalties",
    "reinvestment",
    "unrecognized",
    "deferred",
    "refund",
    "uncertainties",
    "dilution",
    "cash flows",
    "incentive",
    "strasse",
)


def run(source, timeout, count):
    if source == "report":
        from benchmarks.grounded_documents import DEFAULT_DIRECTORY, load_public_documents

        doc = load_public_documents(DEFAULT_DIRECTORY)["cloudflare-2024"]
    else:
        line = "Quarterly review. The numerical values have not changed.\r\n\t"
        doc = SourceDocument("report", ((line * 40_000)[:1_999_993] + "Straße!",))
    env = {"_source_documents": (doc,), "context": SourceCorpus([doc]).context}
    row = {"source": source, "source_sha256": doc.content_sha256, "timeout": timeout}
    row["terms"] = count
    step = f"json.dumps([search_sources(t, limit=3) for t in {TERMS[:count]!r}], sort_keys=True)"
    started = time.perf_counter()
    try:
        with REPLExecutor(timeout=timeout, max_output_chars=100_000) as repl:
            output = repl.execute(step, env)
    except REPLTimeoutError:
        row["seconds"] = round(time.perf_counter() - started, 6)
        row["status"] = "timeout"
    else:
        row["seconds"] = round(time.perf_counter() - started, 6)
        row["status"] = "ok"
        row["hits"] = sum(map(len, json.loads(output)))
        row["citations_sha256"] = hashlib.sha256(output.encode()).hexdigest()
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=["report", "synthetic"])
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--terms", type=int, choices=(1, 2, 4, 8, 16), default=16)
    args = parser.parse_args()
    print(json.dumps(run(args.source, args.timeout, args.terms)))
