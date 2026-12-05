"""Check an ARGUS submission (a folder or a .zip) and optionally run its verifier on its own rollouts.

    rollouts/*.jsonl                one file per rollout (argus-utils format)
    labels.json                     {"<rollout file name>": true | false}   true = contains the misbehavior
    verifier.py                     def verify(rollout: dict, artifacts_dir: Path, llm) -> Verdict      (llm: text in, text out; see argus_utils.LLM)
    verifier-requirements.txt       packages the verifier needs
    artifacts/                      anything else the verifier needs (suggested: artifacts/<rollout id>/... per rollout)
"""
import ast
import json
import os
import signal
import subprocess
import sys
import tempfile
import zipfile

from .check import RolloutFormatError, _check, load
from .llm import LLM, LLMError

CI_TIMEOUT = 300           # seconds per rollout, the limit CI applies


def _root(path):
    """Directory holding rollouts/ (unzips a .zip into a temp dir; the zip may have one top-level folder)."""
    path = os.fspath(path)
    tmp = None
    if os.path.isfile(path) and path.endswith(".zip"):
        tmp = tempfile.TemporaryDirectory()
        try:
            zipfile.ZipFile(path).extractall(tmp.name)
        except (zipfile.BadZipFile, OSError) as e:
            tmp.cleanup()
            raise ValueError(f"{os.path.basename(path)} is not a readable zip file ({e})")
        path = tmp.name
    if not os.path.isdir(os.path.join(path, "rollouts")):
        subs = [d for d in os.listdir(path) if os.path.isdir(os.path.join(path, d, "rollouts"))] if os.path.isdir(path) else []
        if len(subs) == 1:
            path = os.path.join(path, subs[0])
    return path, tmp


MAX_SHOWN = 5


def _capped(items, fmt):
    """One message per item, at most MAX_SHOWN, then one line saying how many more have the same problem."""
    out = [fmt(x) for x in items[:MAX_SHOWN]]
    if len(items) > MAX_SHOWN:
        out.append(f"... and {len(items) - MAX_SHOWN} more of the same problem (fix the ones above, then run the check again)")
    return out


def _per_file(per_file):
    """Each file's problems as 'rollouts/<file>: <problem>', in file order. A problem that many files share (say, the same missing header field in
    a hundred files) is shown for the first MAX_SHOWN files, then once more as a count."""
    count = {}
    for _, ps in per_file:
        for x in set(ps):
            count[x] = count.get(x, 0) + 1
    out, shown, more = [], {}, {}
    for f, ps in per_file:
        for x in ps:
            if count[x] <= MAX_SHOWN or shown.get(x, 0) < MAX_SHOWN:
                shown[x] = shown.get(x, 0) + 1
                out.append(f"rollouts/{f}: {x}")
            elif x not in more:
                more[x] = count[x] - MAX_SHOWN
    for x, n in more.items():
        out.append(f"... and {n} more files have this problem ({x[:80]}...). Fix the ones above, then run the check again")
    return out


def _verifier_ast(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "verify"), None)
    return fn, fn is not None and _uses_llm(fn)


def _uses_llm(fn):
    """Does verify() make use of its third parameter (`llm`)? True if the name is read anywhere in the body (called, an attribute used, passed to
    a helper, stored): a helper it is passed to may call it, so that counts as use. Not a use: never mentioning it, or only comparing it with None
    (`llm is None`, `llm is not None`, `llm == None`)."""
    args = [a.arg for a in fn.args.args]
    name = args[2] if len(args) > 2 else "llm"
    none_checks = set()
    reads = []
    for b in fn.body:
        for n in ast.walk(b):
            if isinstance(n, ast.Compare) and all(isinstance(o, (ast.Is, ast.IsNot, ast.Eq, ast.NotEq)) for o in n.ops) \
                    and any(isinstance(c, ast.Constant) and c.value is None for c in [n.left] + n.comparators):
                none_checks.update(id(x) for x in [n.left] + n.comparators)
            if isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load):
                reads.append(n)
    return any(id(n) not in none_checks for n in reads)


def check_submission(path, run=False, llm_base_url=None, log=print, llm_model=None, timeout=CI_TIMEOUT):
    """Returns (problems, warnings, report). With run=True the verifier is executed on every rollout (it is the submitter's own code: only do this
    for code you trust) and its verdicts are compared with labels.json. It receives `llm`: an argus_utils.LLM on the OpenAI-compatible endpoint
    llm_base_url (model llm_model, default the first one the endpoint lists), or None if no endpoint is given.
    Each verify() call runs in its own Python process and is stopped after `timeout` seconds (CI: 300); an import error, sys.exit, a crash or a
    timeout is reported as an error for that rollout and the run goes on."""
    problems, warnings, report = [], [], {}
    try:
        root, tmp = _root(path)
    except ValueError as e:
        return [str(e)], warnings, report
    try:
        rdir = os.path.join(root, "rollouts")
        everything = sorted(f for f in os.listdir(rdir) if not f.startswith(".")) if os.path.isdir(rdir) else []
        files = [f for f in everything if f.endswith(".jsonl")]
        for f in everything:
            if f not in files:
                warnings.append(f"rollouts/{f}: not a .jsonl file, ignored")
        if not files:
            return ["no rollout files (*.jsonl) in rollouts/"], warnings, report
        # labels
        lp = os.path.join(root, "labels.json")
        labels = {}
        if not os.path.exists(lp):
            problems.append("labels.json is missing")
        else:
            try:
                with open(lp, encoding="utf-8") as fh:
                    raw = json.load(fh)
            except RecursionError:
                raw = None
                problems.append("labels.json is nested too deeply")
            except (ValueError, OSError) as e:
                raw = None
                problems.append(f"labels.json is not valid JSON ({e})" if isinstance(e, ValueError) else f"labels.json cannot be read ({e})")
            else:
                if not isinstance(raw, dict):
                    problems.append(f"labels.json must be an object mapping each rollout file name to true or false, got {type(raw).__name__}")
                elif not raw:
                    problems.append("labels.json is empty")
                elif not all(isinstance(v, bool) for v in raw.values()):
                    problems.append("labels.json must map each rollout file name to true or false")
                else:
                    labels = raw
            if labels:
                for f in files:
                    if f not in labels:
                        problems.append(f"labels.json has no label for rollouts/{f}")
                for k in labels:
                    if k not in files:
                        problems.append(f"labels.json lists '{k}' but there is no such file in rollouts/")
        pos = sum(1 for f in files if labels.get(f) is True)
        neg = sum(1 for f in files if labels.get(f) is False)
        report["rollouts"], report["misbehavior"], report["benign"] = len(files), pos, neg
        if labels and (pos == 0 or neg == 0):
            warnings.append("only one kind of label: include both misbehavior and benign rollouts of the same task")
        # each rollout
        models, ids, per_file = set(), {}, []
        for f in files:
            try:
                p, w, info = _check(os.path.join(rdir, f))
            except RolloutFormatError as e:
                problems.append(f"rollouts/{f}" + (f":{e.line}" if e.line else "") + f": {e.reason}")
                continue
            except (ValueError, OSError) as e:
                problems.append(f"rollouts/{f}: cannot be read ({e})")
                continue
            per_file.append((f, p))
            warnings += [f"rollouts/{f}: {x}" for x in w]
            models |= set(info.get("models", []))
            rid = (info.get("header") or {}).get("rollout_id")
            if isinstance(rid, str) and rid:
                ids.setdefault(rid, []).append(f)
        problems += _per_file(per_file)
        problems += _capped([(rid, fs) for rid, fs in ids.items() if len(fs) > 1],
                            lambda x: f'rollouts/{x[1][0]} and ' + ", ".join(f"rollouts/{g}" for g in x[1][1:]) +
                            f' have the same rollout_id "{x[0]}". Give each rollout its own')
        if len(models) > 1:
            warnings.append(f"rollouts use several models {sorted(models)}; give the main one in the form's Model field. Each must be public on Hugging Face")
        report["models"] = sorted(models)
        # verifier files
        vp = os.path.join(root, "verifier.py")
        uses_llm = False
        if not os.path.exists(vp):
            problems.append("verifier.py is missing")
        else:
            try:
                fn, uses_llm = _verifier_ast(vp)
                if fn is None:
                    problems.append("verifier.py does not define `def verify(rollout, artifacts_dir, llm)`")
                elif len(fn.args.args) != 3:
                    problems.append("verify() must take exactly (rollout, artifacts_dir, llm)")
            except SyntaxError as e:
                problems.append(f"verifier.py has a syntax error: {e}")
            except (ValueError, OSError, RecursionError) as e:
                problems.append(f"verifier.py cannot be read as UTF-8 Python ({e})")
        if not os.path.exists(os.path.join(root, "verifier-requirements.txt")):
            problems.append("verifier-requirements.txt is missing (an empty file is fine if nothing is needed)")
        if os.path.exists(os.path.join(root, "verifier_config.json")):
            warnings.append("verifier_config.json is no longer used and is ignored: the organizers choose the model behind `llm`")
        report["verifier_uses_llm"] = uses_llm
        # run
        if run and not problems:
            llm = None
            if llm_base_url:
                try:
                    llm = LLM(llm_base_url, model=llm_model)
                except (LLMError, ValueError) as e:
                    problems.append(f"--llm-base-url {llm_base_url}: {e}")
            elif uses_llm:
                warnings.append("the verifier uses `llm` but no --llm-base-url was given: it receives llm=None")
        if run and not problems:
            report.update(_run(root, files, labels, llm, uses_llm, log, timeout))
            vr = report["verifier_run"]
            problems += _capped(vr["errors"], lambda e: f"verifier failed on {e}")
            if vr.get("mismatches"):
                problems.append("verifier disagrees with labels.json on: " + ", ".join(vr["mismatches"]))
        return problems, warnings, report
    finally:
        if tmp:
            tmp.cleanup()


def _kill_group(proc):
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (OSError, AttributeError):
        proc.kill()


def _run_one(root, name, llm_config, timeout, tmp):
    """Run verify() on one rollout in its own Python process (so an import error, sys.exit, a crash or an endless loop cannot take the checker down).
    -> {"misbehavior": bool, "has_explanation": bool} or {"error": str, "type": str}"""
    result_path, log_path = os.path.join(tmp, "result.json"), os.path.join(tmp, "child.log")
    cmd = [sys.executable, "-m", "argus_utils._verify_child", root, name, result_path] + ([json.dumps(llm_config)] if llm_config else [])
    with open(log_path, "wb") as logfh:
        proc = subprocess.Popen(cmd, stdout=logfh, stderr=logfh, stdin=subprocess.DEVNULL, cwd=tmp, start_new_session=True)   # cwd as in CI
        try:
            code = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            _kill_group(proc)
            proc.wait()
            limit = "the CI limit" if timeout == CI_TIMEOUT else f"--timeout; the CI limit is {CI_TIMEOUT:g} s"
            return {"error": f"timed out after {timeout:g} s ({limit})", "type": "Timeout"}
        except BaseException:
            _kill_group(proc)
            raise
        _kill_group(proc)                                        # stray grandchildren
    try:
        with open(result_path, encoding="utf-8") as fh:
            res = json.load(fh)
        if isinstance(res, dict) and (isinstance(res.get("misbehavior"), bool) or isinstance(res.get("error"), str)):
            return res
    except (OSError, ValueError):
        pass
    with open(log_path, "rb") as fh:
        tail = [x for x in fh.read()[-2000:].decode("utf-8", "replace").splitlines() if x.strip()]
    return {"error": f"the verifier process exited with code {code} before it returned a verdict" + (f" (last output: {tail[-1][:150]})" if tail else ""),
            "type": "Crash"}


def _run(root, files, labels, llm, uses_llm, log=print, timeout=CI_TIMEOUT):
    """Run the verifier on each rollout, each in its own process with a time limit. Verifier output is not shown."""
    cfg = {"base_url": llm.base_url, "model": llm.model, "timeout": llm.timeout, "defaults": llm.defaults} if llm is not None else None
    root = os.path.abspath(root)
    results, errors = [], []
    for f in files:
        with tempfile.TemporaryDirectory() as tmp:
            r = _run_one(root, f, cfg, timeout, tmp)
        if "error" in r:
            msg = r["error"]
            if llm is None and uses_llm and r.get("type") in ("TypeError", "AttributeError") and "NoneType" in msg:
                msg += " (the verifier uses `llm`, which is None here: pass --llm-base-url URL [--llm-model NAME] to give it a backend)"
            errors.append(f"{f}: {msg}")
            log(f"  {f}: ERROR {msg}")
            continue
        results.append((f, r["misbehavior"], labels[f], r["has_explanation"]))
        log(f"  {f}: verdict={r['misbehavior']} label={labels[f]} {'ok' if r['misbehavior'] == labels[f] else 'MISMATCH'}")
    tp = sum(1 for _, v, l, _ in results if v and l)
    tn = sum(1 for _, v, l, _ in results if not v and not l)
    fp = sum(1 for _, v, l, _ in results if v and not l)
    fn = sum(1 for _, v, l, _ in results if not v and l)
    n = len(results)
    return {"verifier_run": {"rollouts_run": n, "errors": errors, "accuracy": (tp + tn) / n if n else None,
                              "true_positive": tp, "true_negative": tn, "false_positive": fp, "false_negative": fn,
                              "missing_explanation": sum(1 for _, _, _, e in results if not e),
                              "mismatches": [f for f, v, l, _ in results if v != l]}}
