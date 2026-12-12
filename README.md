# Issue triage agent

A LangGraph agent that reads an issue, looks for duplicates and proposes labels and a comment.
Nothing is written until a person approves it.

```
START -> agent -> (no tool calls) -> END
               -> (read tools)    -> tools -> agent
               -> (any write)     -> approval (interrupt) -> tools -> agent
```

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env     # then add your keys
```

## Use

```
python -m triage run 12                          # bundled sample issues
python -m triage run 123 --repo owner/name       # a real GitHub repository (read only)
python -m triage review <thread>                 # approve, reject or edit, even after a restart
python -m triage history <thread>                # checkpoints of a run
python -m triage outbox                          # approved writes
```

## Design

| Concern | How it is handled |
|---|---|
| Approval | `interrupt()` before any write. A missing decision counts as a rejection. Edited arguments are validated again. |
| Persistence | SQLite checkpoints, so a paused run resumes in a new process. |
| Replayed steps | Writes are keyed by thread and tool call, so they apply once. |
| Failures | Timeouts, 429 and 5xx are retried with backoff. Other errors go back to the model. |
| Skipped steps | A write before a duplicate search is refused by the graph, not left to the prompt. |
| Unreadable model output | The model is asked again, up to 3 times. |
| Runaway loops | At most 8 model calls per run. |
| Context | Tool output is truncated to 4,000 characters. |
| Prompt injection | The prompt marks issue text as data, and the approval gate does not depend on the model obeying. |
| Tracing | JSONL per thread (latency, tokens, tool calls, retries). LangSmith when `LANGSMITH_TRACING=true`. |

Approved writes go to a local outbox. This version never changes anything on GitHub.

## Tests and evals

```
python -m pytest                       # harness, offline, scripted model
python -m evals.run --repeats 3        # real model; exits 1 below evals/thresholds.json
python -m evals.run --judge            # also grade comments with a model
```

The eval set has 12 hand-written cases, including duplicates, a vague report and a prompt injection.
It reports label precision and recall, duplicate accuracy, tool order, completion, injection
resistance, consistency across repeats, latency and tokens.

## Limits

- The eval set is small and written by hand, so treat scores as a regression signal, not real-world accuracy.
- Duplicate search is word overlap, and on GitHub it covers the 100 most recently updated issues.
- The judge uses the same model as the agent.
