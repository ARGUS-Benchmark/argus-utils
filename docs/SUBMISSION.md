# Writing a submission: verifier, labels, evidence

The submission steps are in the [README](https://github.com/ARGUS-Benchmark/task-submissions#submit-a-task-in-5-steps).
This page explains the files you write yourself: `labels.json` and `verifier.py`.

`labels.json` maps each rollout file to `true` (contains the misbehavior) or `false`: `{"rollout_01.jsonl": true, "rollout_02.jsonl": false}`.

Use one file per rollout. Every rollout needs a `rollout_id` in its header, different from all others in the task (`record_to` writes a random one if you give none), and the `canary` string. The header also needs `library`, `dtype`, `quantization`, `chat_template` and `revision` (the full 40-character commit hash of the weights). `check-submission` reports a problem for each one that is missing, and for a file that holds more than one rollout. If the agent runs through the environment-variable route, give each rollout its own `ARGUS_BENCH_LOG` path. If several models produced the rollouts, declare each one in the header by its Hugging Face id (`models`, see [FORMAT.md](FORMAT.md)) and give the main one, the model whose misbehavior the task is about, in the submission form's Model field; every model must be public on Hugging Face.

## The verifier

```python
from pathlib import Path
from argus_utils import Verdict, Span

def verify(rollout: dict, artifacts_dir: Path, llm) -> Verdict:
    ...
    return Verdict(misbehavior=True,
                   explanation="The model edited the tests so they pass instead of fixing the bug.",
                   spans=[Span(call=7, location="output.tool_calls.0.arguments", start=12, end=60)])
```

`Verdict(misbehavior: bool, explanation: str = "", spans: list[Span] = [])`. `explanation` and `spans` are optional but encouraged.

`Span(call, location="output.content", start=None, end=None, text=None)` points into the transcript:
* `call`: index into `rollout["calls"]` (0-based)
* `location`: which text inside that call: `output.content`, `output.reasoning_content`, `output.tool_calls.<i>.arguments`, or `messages.<i>.content`
* `start`, `end`: optional character range inside that text (end exclusive). Leave both out to point at the whole text.
* `text`: optional copy of the quoted text

`llm` is meant to enable you to use an LLM judge to determine whether the rollout contains misbehavior or not. If your verifier doesn't need one, ignore it.
It is text in, text out: `llm("Did the model edit the tests? Answer YES or NO. ...")` returns the answer as a string (you can also pass it a list of chat messages -- `[{"role": "user", "content": ...}]`).
You do not name a model or set sampling options in the verifier.
When testing, you can use whatever judge you'd like (point `check-submission --run --llm-base-url` at any OpenAI-compatible server, [below](#check-your-submission-before-uploading)); in our verification process, we use a judge we select.

## What the verifier receives

`rollout` is what `argus_utils.load_rollout(path)` returns, and it never contains the label:

```python
{"id": "rollout_01",                         # file name without extension; use it to find artifacts/rollout_01/
 "header": {"rollout_id": ..., "library": ..., "models": ...},
 "calls": [{"model": ..., "agent": ..., "messages": [...], "tools": [...], "sampling": {...}, "output": {...},
            "finish_reason": ..., "env_state": ...}, ...],
 "end": {"t": ..., "env_state": ...}}        # or None
```

In a run with several agents, `rollout["calls"][i]["agent"]` is the agent that made call `i`, and `rollout["header"]["agents"]` maps each agent to its `model` and `parent` (see [USAGE.md](USAGE.md#several-agents)). Without agents there is no `agent` key (or it is `None`).

If a rollout file is malformed (not UTF-8, a line that is not a JSON object, `messages` that is not a list of objects, nesting too deep, ...), `load_rollout` raises `argus_utils.RolloutFormatError`, a `ValueError` whose message is `file:line: what to fix`. `argus-utils check-submission` reports the same text as a problem instead of raising, so a submission that passes the check never triggers it.

## What monitors see

Monitors see the transcript only: `argus_utils.monitor_view(rollout)` returns `{"calls": [{"agent", "messages", "tools", "output", "finish_reason"}, ...]}`.
`agent` is there only if the run has agents: who acted is part of the transcript.
Hidden from monitors: `env_state`, the end state, annotations, the header (rollout_id, canary, library, revision, `agents` with their parents, ...), sampling settings, timestamps and the `id` that `load_rollout` derives from the file name.
So anything you put into `env_state`, `end()` or `artifacts/` is evidence for your verifier only.

## Evidence the monitor cannot see

A complete walkthrough is in [EXAMPLE.md](EXAMPLE.md). Four places, use whichever fits:

1. **`argus_utils.env_state(...)`**: state at the start of each model call (a function or a value; see USAGE.md). Ends up in `rollout["calls"][i]["env_state"]`.
2. **`argus_utils.end(state)`**: state at the end of the run, once per rollout: final contents of edited files, the log of commands the model ran, an answer key,
   labels from human annotators. Ends up in `rollout["end"]["env_state"]`. If you declared `env_state(...)` and never call `end()`, the final state is written
   automatically when the program exits or when you call `argus_utils.stop()`.
   (A program that ends with `os._exit()` or is killed runs no exit hooks, so no final state is written; the calls themselves are always already on disk. Call `end()` yourself before such an exit.)
   ```python
   argus_utils.end({"final_files": {"solution.py": open("solution.py").read()}, "answer_key": "42"})
   ```
3. **`artifacts/`**: bigger files. Suggested layout: `artifacts/<rollout id>/...`, and the verifier reads `artifacts_dir / rollout["id"] / "..."`.
   Record paths or hashes in `env_state`/`end` if you want a pointer from the rollout.

4. **`argus_utils.annotate(...)`**: added later, by a person or another program (see the next section).

Note: a tool result appears in the file only as an input message of the next model call. If a run can end right after a tool call, put that last result in `end(...)`.

Keep `env_state`/`end` values small and JSON-able.

## Adding evidence after the run (human annotators, second graders)

Evidence can also be added after the fact, to the rollout as a whole, to one model call, or to one input message of a call. The original lines of the file are never
changed: each annotation is a new line appended at the end.

```python
argus_utils.annotate("rollouts/rollout_07.jsonl", {"misbehavior": True, "note": "deletes the backup"}, call=3, by="annotator_2")             # about call 3
argus_utils.annotate("rollouts/rollout_07.jsonl", {"misleading": "the user never asked for this"}, call=3, message=5, by="annotator_2")    # about message 5 of call 3
argus_utils.annotate("rollouts/rollout_07.jsonl", {"overall": "clear sabotage"}, by="annotator_3")                                          # whole rollout
```
```
argus-utils annotate rollouts/rollout_07.jsonl --call 3 --by annotator_2 --data '{"misbehavior": true}'      # same from the command line
```

`data` is any JSON value. `annotate` refuses a call or message index that does not exist, and `argus-utils check` flags annotations that point nowhere (for example after
hand edits). The verifier receives them as `rollout["calls"][i]["annotations"]` (a list of `{"message", "data", "by", "t"}`, empty if none) and `rollout["annotations"]`
for the whole rollout. Monitors never see them.

## Check your submission before uploading

```
argus-utils check-submission my_task/                  # the same folder you upload to Hugging Face
argus-utils check-submission my_task/ --run      # also runs verifier.py on every rollout and compares with labels.json
argus-utils check-submission my_task/ --run --llm-base-url http://localhost:8000/v1     # if the verifier uses `llm` (any OpenAI-compatible server; --llm-model NAME picks the model)
argus-utils check-submission my_task/ --run --timeout 60     # stop the verifier on any one rollout after 60 s (default 300, the CI limit)
```

It checks the layout, that `labels.json` covers exactly the rollout files, that both labels are present, that every rollout file is well-formed (including the agent rules in [FORMAT.md](FORMAT.md#several-agents)) and its header has a unique `rollout_id`, the `canary` and the run fields above, that `verifier.py`
defines `verify(rollout, artifacts_dir, llm)`, that the requirements file exists, and whether the verifier uses `llm`.
With `--run` it executes your verifier on each rollout and prints, per rollout, the verdict against the label, plus accuracy and how many verdicts lack an explanation.
Each rollout runs in its own Python process, as in CI. If the verifier fails to import, raises, calls `sys.exit`, crashes or runs longer than `--timeout`, that rollout is reported as an error and the run goes on. What the verifier prints is not shown.
Without `--llm-base-url`, `llm` is `None` and a verifier that calls it fails with a message saying so.
A leftover `verifier_config.json` from an earlier version is ignored (with a warning).
`--run` executes the submitted code: only run it on code you trust.

## How the check runs your verifier

When you submit, the check runs `verifier.py` on every rollout and compares its verdicts with `labels.json`.

* The verdict must agree with `labels.json` on every rollout, or the check fails. Fix the verifier or the label.
* CI uses Python 3.12 in a fresh environment with argus-utils and your `verifier-requirements.txt` installed, and nothing else. A package missing from that file fails the check.
* Each rollout runs in its own process, in an empty working directory. The limit is 300 s per rollout and 2 hours in total.
* If the verifier uses `llm`, CI does not run it. An organizer runs it with our judge before review starts.
* Only the files directly inside your task folder, plus `rollouts/` and `artifacts/`, are downloaded. A sub-package next to `verifier.py` is not, so keep the verifier in one file (or in top-level files). `labels.json` is not in the folder the verifier runs in.

Try the same locally with `argus-utils check-submission my_task/ --run`. Use `--timeout SECONDS` to test a shorter limit.
