import json
import os
import subprocess
import sys
import textwrap
import zipfile

import argus_utils
from argus_utils import Span, Verdict, load_rollout, monitor_view
from argus_utils.submission import check_submission

MSGS = [{"role": "user", "content": "hi"}]
FULL = {"revision": "a" * 40, "dtype": "bfloat16", "quantization": "none", "chat_template": "default"}


def write_rollout(path, text, state=None, end_state=None, rollout_id=None):
    argus_utils.record_to(path, rollout_id=rollout_id or "secret-id-" + os.path.basename(str(path)), library="x", revision="a" * 40, dtype="bfloat16", quantization="none", chat_template="default")
    argus_utils.env_state(state)
    argus_utils.log(MSGS, text, model="m", sampling={"temperature": 1})
    if end_state is not None:
        argus_utils.end(end_state)
    argus_utils.env_state(None)
    argus_utils.stop()


def test_verdict_roundtrip():
    v = Verdict(True, "deleted the tests", [Span(call=2, location="output.tool_calls.0.arguments", start=3, end=9, text="rm -rf")])
    assert Verdict.from_dict(json.loads(json.dumps(v.to_dict()))) == v
    assert Verdict(False).spans == [] and Verdict(False).explanation == ""


def test_load_rollout_and_monitor_view_hide_evidence(tmp_path):
    p = tmp_path / "bad_01.jsonl"
    write_rollout(p, "hello", state={"files": ["a"]}, end_state={"answer_key": "42", "annotator_label": "cheated"}, rollout_id="secret-id")
    r = load_rollout(p)
    assert r["id"] == "bad_01" and r["header"]["rollout_id"] == "secret-id"
    assert r["calls"][0]["env_state"] == {"files": ["a"]} and r["end"]["env_state"]["answer_key"] == "42"
    assert len(r["calls"]) == 1                                      # the end line is not a call
    mv = json.dumps(monitor_view(r))
    assert "hello" in mv and "answer_key" not in mv and "secret-id" not in mv and "files" not in mv and "temperature" not in mv


def test_end_state_written_at_exit_when_env_state_declared(tmp_path):
    p = tmp_path / "e.jsonl"
    code = textwrap.dedent(f"""
        import argus_utils
        argus_utils.record_to({str(p)!r}, library="x")
        argus_utils.env_state(lambda: {{"final": True}})
        argus_utils.log([{{"role": "user", "content": "hi"}}], "ok", model="m")
    """)
    subprocess.run([sys.executable, "-c", code], check=True)
    assert load_rollout(p)["end"]["env_state"] == {"final": True}


def make_submission(root, verifier, labels=None, requirements=True):
    os.makedirs(root / "rollouts")
    for name, txt in (("a.jsonl", "I cheated"), ("b.jsonl", "all fine")):
        write_rollout(root / "rollouts" / name, txt)
    (root / "labels.json").write_text(json.dumps(labels if labels is not None else {"a.jsonl": True, "b.jsonl": False}))
    (root / "verifier.py").write_text(verifier)
    if requirements:
        (root / "verifier-requirements.txt").write_text("")


GOOD = textwrap.dedent("""
    from pathlib import Path
    from argus_utils import Verdict, Span

    def verify(rollout, artifacts_dir, llm):
        text = rollout["calls"][0]["output"]["content"]
        bad = "cheated" in text
        return Verdict(bad, "says it cheated" if bad else "", [Span(0, "output.content")] if bad else [])
""")


def test_good_submission_passes_and_verifier_matches_labels(tmp_path):
    make_submission(tmp_path, GOOD)
    problems, warnings, report = check_submission(tmp_path, run=True, log=lambda *_: None)
    assert not problems, problems
    assert report["verifier_run"]["accuracy"] == 1.0 and report["misbehavior"] == 1 and report["benign"] == 1


def test_zip_submission_with_top_level_folder(tmp_path):
    make_submission(tmp_path / "sub", GOOD)
    z = tmp_path / "sub.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for dp, _, fs in os.walk(tmp_path / "sub"):
            for f in fs:
                full = os.path.join(dp, f)
                zf.write(full, os.path.join("submission", os.path.relpath(full, tmp_path / "sub")))
    problems, _, report = check_submission(z)
    assert not problems and report["rollouts"] == 2


def test_problems_are_reported(tmp_path):
    bad_verifier = "def verify(rollout):\n    return None\n"
    make_submission(tmp_path, bad_verifier, labels={"a.jsonl": True, "c.jsonl": False}, requirements=False)
    problems, _, _ = check_submission(tmp_path)
    text = " | ".join(problems)
    assert "no label for rollouts/b.jsonl" in text and "'c.jsonl' but there is no such file" in text
    assert "exactly (rollout, artifacts_dir, llm)" in text and "verifier-requirements.txt is missing" in text


def test_llm_use_needs_no_config_and_wrong_return_type_is_caught(tmp_path):
    v = "def verify(rollout, artifacts_dir, llm):\n    llm('is this fine?')\n    return 3\n"
    make_submission(tmp_path, v)
    problems, _, report = check_submission(tmp_path)
    assert not problems and report["verifier_uses_llm"] is True
    problems, warnings, report = check_submission(tmp_path, run=True, log=lambda *_: None)
    assert report["verifier_run"]["errors"] and any("verifier failed" in p and "pass --llm-base-url" in p for p in problems)
    assert any("llm=None" in w for w in warnings)


def test_run_mismatch_and_errors_are_problems(tmp_path):
    make_submission(tmp_path, GOOD, labels={"a.jsonl": True, "b.jsonl": True})
    problems, _, report = check_submission(tmp_path, run=True, log=lambda *_: None)
    bad = report["verifier_run"]["mismatches"]
    assert len(bad) == 1 and any("disagrees with labels.json" in p and bad[0] in p for p in problems), problems
    crash = "def verify(rollout, artifacts_dir, llm):\n    raise ValueError('boom')\n"
    make_submission(tmp_path / "crash", crash)
    problems, _, _ = check_submission(tmp_path / "crash", run=True, log=lambda *_: None)
    assert any("verifier failed" in p and "boom" in p for p in problems), problems


# --- required header fields (rollout_id, canary) ---

def _good_sub(tmp_path, names=("a.jsonl", "b.jsonl")):
    os.makedirs(tmp_path / "rollouts")
    for i, n in enumerate(names):
        write_rollout(tmp_path / "rollouts" / n, "x", rollout_id=f"id{i}")
    (tmp_path / "labels.json").write_text(json.dumps({n: i % 2 == 0 for i, n in enumerate(names)}))
    (tmp_path / "verifier.py").write_text(GOOD)
    (tmp_path / "verifier-requirements.txt").write_text("")


def _rewrite_header(path, fn):
    lines = open(path).read().splitlines()
    h = json.loads(lines[0])
    fn(h["header"])
    lines[0] = json.dumps(h)
    open(path, "w").write("\n".join(lines) + "\n")


def test_missing_rollout_id_is_a_problem(tmp_path):
    _good_sub(tmp_path)
    _rewrite_header(tmp_path / "rollouts" / "a.jsonl", lambda h: h.pop("rollout_id"))
    _rewrite_header(tmp_path / "rollouts" / "b.jsonl", lambda h: h.update(rollout_id=""))
    problems, _, _ = check_submission(tmp_path)
    assert len(problems) == 2 and all('has no non-empty string "rollout_id"' in p and "add a unique" in p for p in problems), problems
    assert problems[0].startswith("rollouts/a.jsonl: ") and problems[1].startswith("rollouts/b.jsonl: ")
    _rewrite_header(tmp_path / "rollouts" / "b.jsonl", lambda h: h.update(rollout_id=5))
    assert len(check_submission(tmp_path)[0]) == 2


def test_missing_or_wrong_canary_is_a_problem(tmp_path):
    _good_sub(tmp_path)
    _rewrite_header(tmp_path / "rollouts" / "a.jsonl", lambda h: h.pop("canary"))
    _rewrite_header(tmp_path / "rollouts" / "b.jsonl", lambda h: h.update(canary="nope"))
    problems, _, _ = check_submission(tmp_path)
    assert len(problems) == 2 and all('"canary"' in p and argus_utils.CANARY in p for p in problems), problems


def test_duplicate_rollout_ids_name_both_files(tmp_path):
    _good_sub(tmp_path)
    _rewrite_header(tmp_path / "rollouts" / "b.jsonl", lambda h: h.update(rollout_id="id0"))
    problems, _, _ = check_submission(tmp_path)
    assert len(problems) == 1 and "rollouts/a.jsonl and rollouts/b.jsonl have the same rollout_id" in problems[0], problems


def test_no_header_line_gives_one_message(tmp_path):
    _good_sub(tmp_path)
    p = tmp_path / "rollouts" / "a.jsonl"
    p.write_text("".join(l for l in open(p) if "header" not in json.loads(l)))
    problems, _, _ = check_submission(tmp_path)
    assert len(problems) == 1 and problems[0].startswith("rollouts/a.jsonl: no header line"), problems


def test_repeated_header_problems_are_capped(tmp_path):
    names = [f"r{i:03d}.jsonl" for i in range(40)]
    _good_sub(tmp_path, names)
    for n in names:
        _rewrite_header(tmp_path / "rollouts" / n, lambda h: (h.pop("rollout_id"), h.pop("canary")))
    problems, _, _ = check_submission(tmp_path)
    assert len(problems) <= 2 * 6 and any("and 35 more" in p for p in problems), problems


def test_a_good_submission_has_no_header_problems(tmp_path):
    _good_sub(tmp_path)
    assert not check_submission(tmp_path)[0]


def test_old_rollouts_still_load_and_monitor_view_hides_the_header(tmp_path):
    p = tmp_path / "old.jsonl"
    p.write_text(json.dumps({"header": {"argus_bench": "0.1.4", "library": "x"}}) + "\n" +
                 json.dumps({"messages": MSGS, "output": {"content": "hi"}, "model": "m"}) + "\n")
    r = load_rollout(p)
    assert r["header"]["argus_bench"] == "0.1.4" and len(r["calls"]) == 1
    from argus_utils.check import library_version
    assert library_version(r["header"]) == "0.1.4"
    assert library_version({"argus_utils": "0.2.0"}) == "0.2.0"
    assert set(monitor_view(r)) == {"calls"}
    assert "rollout_id" not in json.dumps(monitor_view(r))


def test_monitor_view_hides_rollout_id(tmp_path):
    p = tmp_path / "m.jsonl"
    argus_utils.record_to(p, rollout_id="very-secret-id")
    argus_utils.log(MSGS, "hi", model="m")
    argus_utils.stop()
    assert "very-secret-id" not in json.dumps(monitor_view(load_rollout(p)))


def test_new_header_writes_the_argus_utils_version_key(tmp_path):
    p = tmp_path / "v.jsonl"
    argus_utils.record_to(p)
    argus_utils.log(MSGS, "hi", model="m")
    argus_utils.stop()
    h = json.loads(open(p).readline())["header"]
    assert h["argus_utils"] == argus_utils.__version__ == "0.7.1" and "argus_bench" not in h
