# Can the document loop use fewer calls?

12 December 2026. The goal was to reduce work per answer while keeping the same
checks for fields, sources and literal evidence. The previous evaluation's 48 Sol
attempts all opened with a separate `print(source_manifest())` call. Those calls
accounted for 275,308 of 1,150,773 reported tokens. We tested whether a different
first step and a shorter way of submitting evidence could reduce that overhead.

## Paired prompt runs

The [baseline](baseline.txt) asks for the manifest first. The [candidate](candidate.txt)
encourages targeted search in that first step. It also encourages the model to keep
citation dictionaries in the REPL and submit the completed result using the existing
`answer` object. These two instructions were tested together. Their individual
effects are unknown.

| Task group | Prompt | Strict passes | Calls | Total tokens | Cached input | Output tokens | Median seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Public, Sol low | Baseline | 11/12 | 40 | 283,058 | 119,808 | 9,867 | 32.65 |
| Public, Sol low | Candidate | 11/12 | 30 | 221,457 | 92,160 | 4,649 | 21.18 |
| Public, Astra ultra | Baseline | 4/4 | 11 | 78,802 | 26,624 | 2,503 | 29.73 |
| Public, Astra ultra | Candidate | 4/4 | 10 | 70,501 | 23,296 | 1,320 | 23.17 |
| Two synthetic policies, Sol low | Baseline | 5/5 | 16 | 100,494 | 49,152 | 1,964 | 23.45 |
| Two synthetic policies, Sol low | Candidate | 5/5 | 14 | 109,084 | 43,008 | 1,120 | 16.77 |

On the public questions the candidate used 21.8% fewer total tokens with
`gpt-6.1-sol` and 10.5% fewer with `gpt-6.3-astra`. It used fewer tokens in
10/12 and 3/4 pairs respectively. Sol opened with a manifest-only step in 12/12
baseline attempts and 0/12 candidate attempts. Astra had no manifest-only steps
in either arm. It used the answer object on all four candidate attempts.

Every public attempt returned the correct field values and valid source spans.
The two strict misses remain failures under the [frozen gold](../publication-20261102/deep-gold.json).

- Sol baseline, customer counts. The page 80 quote starts at “ number of paying
  customers”, cutting off the initial “The” required by the literal check.
- Sol candidate, contract terms. Page 22 gives the one-to-three-year range as
  “typically ranging from one to three years”. The grader accepts “typically range
  from one to three years” on pages 33, 74, 81 or 105.

On the synthetic cases the candidate used 8.5% more tokens despite two fewer calls.
Four of its five first searches used the program name “Aurora”, which appears on
every page of the target policy. This made some observations much longer.

### Multi-document follow-up

The [follow-up](scoped.txt) requested document selection, scoped searches and
short numbered excerpts in the same Python step. We ran a fresh baseline for
all five synthetic tasks. Both arms passed 5/5. Calls fell from 15 to 13 and
median seconds from 19.05 to 16.99, but token use rose from 93,138 to 95,806
(+2.9%). The model still searched for the program name in several first steps.

**Decision.** Use the candidate for a single document. Keep the original prompt
for multiple documents. Neither multi-document trial improved both token usage
and latency on this small policy set. A useful next check would measure the
default 2,000-character observation cap on a broader set with several relevant
documents per question.

### Replay against the final runtime

We replayed the recorded model responses for all 52 attempts through fresh REPL
workers without new inference. Every query, intermediate observation and final
serialized answer matched the capture. The final runtime selected the same system
prompt as the recording in 26 cases, with the remaining 26 covering the comparison
prompts. Replaying fixed responses checks execution compatibility only.

## Search inside the worker

![All six times for 16 local searches of the same 157-page report](search-evidence.svg)

[search.py](search.py) issues 16 different queries in one cold Python step and
returns up to three matches per term. Each timing includes a new REPL worker,
execution and cleanup. Only `sources.py` changed between the two runtimes.
The measurements use three runs per cell, alternating which version ran first.
A timeout counts as a failure. [Individual results and citation hashes](search-results.jsonl).

| Source | Step limit | Baseline median | Cached median | Matching citations |
| --- | ---: | ---: | ---: | ---: |
| Cloudflare report, 157 pages | 5 s | 1.432 s | 0.273 s | 38 |
| Generated text, 2,000,000 characters | 5 s | 3/3 timed out | 0.636 s | 1 in cached runs |
| Same generated text | 30 s | 8.939 s | 0.615 s | 1 |

Every completed batch for a given source had the same SHA-256 over the full set
of returned citation dictionaries. The cache retains normalized text and packed
offsets for up to 512 pages and 2 million normalized characters per corpus.
For documents with many small pages, this trades retained worker memory for
faster repeated scans. Single queries still normalize the pages they visit.

### Independent check

We extracted the original PDF again with pypdf 6.18.0. Its 157 pages and
591,696 characters matched the pinned snapshot. [Five more runs per version](search-recheck.jsonl)
compared the full source trees at `a85779a` and in this checkout, using the same
16 terms. Median times were 1.479 s and 0.214 s. Every batch produced the
same citation digest as the original six runs. We checked the returned text
against each page and offset. The headline figures above use the original
three runs per version.

### When does caching help?

In a separate [50-run check](search-sweep.jsonl) we started a fresh worker for
each batch and used the first N terms in the same order. The table shows medians
of five runs per version and batch size. We alternated which version ran first.
For every batch size the full citation hashes matched across all ten runs.

| Terms | Original | With caching |
| ---: | ---: | ---: |
| 1 | 0.201 s | 0.215 s |
| 2 | 0.342 s | 0.217 s |
| 4 | 0.480 s | 0.223 s |
| 8 | 0.919 s | 0.219 s |
| 16 | 1.527 s | 0.219 s |

In this test the first search was slightly slower. The two-term batch already
benefited from reuse. The crossover depends on the terms, page overlap and worker
lifetime. The small difference for one search could include timing noise.

### GPT-6.2 Sol follow-up

We also tried the 12 public pairs at the default 2,000-character observation
limit with `gpt-6.2-sol` and low reasoning. Of 24 initial attempts, only the
candidate patent question completed. All four fields and their evidence passed.
HTTP 429 interrupted 23 attempts. Two serial restarts also stopped on HTTP 429.
A separate CLI diagnostic timed out after 120 seconds.

After a longer cooldown we repeated just the patent question. The baseline
reported 5,907 tokens on its first call and hit a model capacity error on its
second. The candidate passed again. Both completed candidate runs used two
calls (12,660 and 12,548 reported tokens). Each reproduced its original answer
and all four verified fields when replayed in fresh workers. These are two
observations on one question. No complete pair was available, so there is no
comparative score or savings estimate for this model.

[Attempt records](sol62.jsonl) distinguish unknown usage from reported tokens.
These attempts are excluded from the earlier 52-run analysis. The runner now
runs this follow-up serially and stops launching work on either HTTP 429 or a
model capacity error. The last baseline failure prompted the capacity check.

## Runtime controls

- In a fixed-response run, `raise ValueError(context)` on a million characters
  sent 1,000,024 characters of feedback with a 2,000-character output limit.
  The same step now sends 2,085 including the error prefix and truncation notice.
- An application validator exception after REPL submission previously consumed
  all three permitted calls. The run now stops after the first call. A Python
  step that raises after setting `ready` no longer publishes its answer when the
  following step succeeds.
- Replaying the third model step of the [recorded aggregation](../codex-luna-20260908/comparison-10k.raw.json)
  previously failed at `total += amount`. It now returns all four expected
  values, `3 2220828 TX-0000002 821526`.
- A simulated slow completion event handler now triggers the elapsed budget
  before a late answer is accepted. Synchronous handlers can still delay error
  delivery.

## Protocol and limits

The public matrix used the runtime from `a85779a` with the same Codex transport
extension for ultra effort in both arms. The only difference within a pair was the
document prompt. Each public task uses one of the two SHA-pinned sources, the
Cloudflare 2024 Form 10-K and Python 3.12 sqlite3 documentation. Sol ran all twelve
questions. Astra ran workforce, free cash flow, distributed profile and thread
contract. The [dataset and grading version](../publication-20261102/deep-dataset-manifest.json)
were unchanged. The synthetic pairs used the working tree and the existing five
two-policy tasks from `benchmarks.grounded_documents`, including abstention and
a generated function graded on 16 inputs.

Each prompt had one attempt per task and model in each comparison. Submission order
alternated by task. Up to three public and two synthetic attempts ran concurrently,
with overlapping batches. Each attempt allowed depth two, ten calls, ten iterations,
150,000 reported tokens, 16,000 observation characters, 240 seconds overall and
150 seconds per call. There was no grader feedback or provider retry.
The CLI was Codex 0.177.1 with ChatGPT login. Local checks used Python 3.12.16 on macOS.
Across both trials and the follow-up, all 52 attempts completed. All 149 calls
reported usage, totaling 1,052,340 tokens. No child calls were made.

[Attempt data](attempts.jsonl) includes each answer, grade, first model step, final
method, token counts, timings and a hash of its local capture. Full prompts,
source corpora and raw CLI logs are excluded. Token totals include cached input
and CLI overhead. Subscription credits and dollar savings were not measured.
Wall times include startup, network and scheduling variability. The samples are
small, overlap in source facts and have only one observation per condition.
These questions test the document loop. They cannot establish a model ranking,
a gain from recursion or an improvement in semantic accuracy.

## Reproduce

From the repository root, install the project and the pinned PDF extraction
dependency. The preparation step downloads the public inputs if absent and
verifies them. Search runs make no model calls.

```sh
python -m pip install -e '.[documents]' 'pypdf==6.18.0'
python -m benchmarks.grounded_documents --prepare
e=experiments/document-efficiency-20261212
export PYTHONPATH="$PWD/src:$PWD"
python "$e/search.py" report
python "$e/search.py" report --terms 2
python "$e/search.py" synthetic
python "$e/search.py" synthetic --timeout 30
```

To isolate the search change, replace only the source module in a temporary copy.
The other modules must match the benchmark imports.

```sh
old=$(mktemp -d)
cp -R src/rlm "$old/"
git show a85779a:src/rlm/sources.py > "$old/rlm/sources.py"
PYTHONPATH="$old:$PWD" python "$e/search.py" report
```

The following runs consume Codex subscription allowance. Each output directory
must be new. The runner compares saved prompts on the selected runtime, so
running on a later checkout can also change how Python steps execute.

```sh
out=$(mktemp -d)
python "$e/compare.py" "$out/public"
python "$e/compare.py" "$out/synthetic" --synthetic
python "$e/compare.py" "$out/scoped" --scoped
python "$e/compare.py" "$out/sol62" --sol62-cap 2000
```

To test one public pair in isolation, add `--sol62-task cloud-patents` to the
last command and use a fresh output directory.
