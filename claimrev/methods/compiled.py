"""No-trace dependency-graph revision: an agent compiles the report's claims into a verified program.

Without the analysis code, an agent reconstructs how each claim was computed:
  compile   (once per report, cached) the agent writes claims.py (reads the input files from its working
            directory, writes results.json) and claims_spec.json (a template + check per sentence), using a
            verify.py tool that reports, claim by claim, whether the original numbers are reproduced; the agent
            never sees the correction
  verify    we re-run claims.py on the original inputs; a claim is verified only if its template reproduces the
            sentence's numbers and its check holds
  rerun     claims.py is re-run on the corrected inputs
  decide    as in the with-trace method (checks and re-rendered templates); unverified claims go to one LLM call
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import shutil
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ValidationError

from claimrev.agents import Usage, make_agent
from claimrev.methods.depgraph import LinkedClaims, _Llm, _verified, decide_and_rewrite
from claimrev.sandbox import Sandbox, make_readonly, remove_tree
from claimrev.schema import ClaimType, RevisedReport

COMPILE_PROMPT = """# Reconstruct how a report's numbers were computed

{intro} The input files it used are in
`original/` (read-only). Write two files in the current directory:

1. `claims.py`: a self-contained script that reads the input files from ITS CURRENT WORKING DIRECTORY by file
   name (for example `pd.read_csv("heart_disease.csv")`) and writes `results.json`: a flat JSON object holding
   every value the report states (numbers and data-derived category names) under snake_case keys. Work out the
   cleaning, grouping, tests and models the analysis must have used so that the numbers match. Fix random seeds.
   Never hard-code a number.
2. `claims_spec.json`: {{"claims": [{{"id": "C1", "type": "comparison", "template": "...", "cites": [...],
   "check": "..."}}]}} with one entry per report sentence:
   - "template": the sentence with every number and category name replaced by a placeholder {{key}} or
     {{key:format}} over results.json keys, so that str.format(**results) reproduces the sentence
   - "type": numeric, comparison, significance, ranking, figure, or judgment
   - "cites": the results.json keys used (judgment claims: the ids of the claims they rest on)
   - "check": a Python boolean expression over r (the results dict) that is true exactly when the sentence's
     qualitative content holds (direction, significance, which group ranks first); null for purely descriptive
     numbers and for judgment claims

Run `python verify.py` to test your work: it runs claims.py on a copy of the original inputs and reports, for
every claim, whether the rendered template reproduces the sentence's numbers and whether its check holds.
Iterate until every claim you can reproduce passes, then call finish. Keep your best attempt for any claim you
cannot reproduce.

{script_note}
## Report

{report}
"""

REFERENCES = {
    "noexport": ("The report below came from a data analysis whose script is available but exports nothing by name.",
                 """The analysis script is available as `original/analysis.py` (read-only). It computes everything but
exports nothing under meaningful names: its outputs use opaque ids and its export goes to /dev/null. Use it
to find how each number is computed; your claims.py may copy code from it.
"""),
    "stale": ("The report below came from a data analysis; a possibly outdated version of its script is available.",
              """`original/analysis.py` (read-only) is a script from the analyst's working folder. It may be an older version of
the script that produced the report and may not reproduce every number in it. Use it to find how the numbers are
computed and change your copy where they do not match; your claims.py may copy code from it.
"""),
    "buried": ("The report below came from a data analysis; the analyst's working folder is available.",
               """`original/scripts/` (read-only) holds the Python scripts from the analyst's working folder: drafts and possibly
other analyses of the same data. The script that produced the report is among them, but nothing records which
one. Each script reads its input files from its current working directory. Your claims.py may copy code from
any of them.
"""),
}
"""Settings in which the compiling agent sees analysis code: (prompt intro, note on the code)."""
NO_CODE_INTRO = "The report below came from a data analysis whose code is not available."


class Reference(BaseModel):
    """Code shown to the compiling agent under original/ (path under original/ -> source file)."""

    setting: Literal["noexport", "stale", "buried"]
    files: dict[str, Path]

VERIFY_PY = r'''"""Runs claims.py on a copy of original/ and checks every claim in claims_spec.json against the report."""
import json, re, shutil, subprocess, sys, tempfile
from pathlib import Path

NUM = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")

def numbers(text):
    out = []
    for m in NUM.findall(text):
        s = m.replace(",", ""); mant, _, exp = s.lower().partition("e")
        d = len(mant.split(".")[1]) if "." in mant else 0
        out.append((float(s), d - int(exp) if exp else d))
    return out

def match(gold, pred):
    tol = lambda v, d: (10.0 ** -d if d > 0 else 0.5) + 1e-12 * abs(v)
    p = [v for v, _ in numbers(pred)]
    return all(any(abs(x - g) <= tol(g, d) for x in p) for g, d in numbers(gold))

report = json.loads(Path("report.json").read_text())
tmp = Path(tempfile.mkdtemp())
for f in Path("original").rglob("*"):
    if f.is_file():
        (tmp / f.relative_to("original")).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, tmp / f.relative_to("original"))
shutil.copy2("claims.py", tmp / "claims.py")
proc = subprocess.run([sys.executable, "claims.py"], cwd=tmp, capture_output=True, text=True, timeout=600)
if proc.returncode != 0 or not (tmp / "results.json").exists():
    print("claims.py failed:\n", proc.stderr[-3000:]); sys.exit(1)
r = json.loads((tmp / "results.json").read_text())
spec = {c["id"]: c for c in json.loads(Path("claims_spec.json").read_text())["claims"]}
ok = 0
for cid, sentence in report.items():
    c = spec.get(cid)
    if c is None:
        print(f"{cid}: MISSING from claims_spec.json"); continue
    if c.get("type") == "judgment":
        print(f"{cid}: judgment (not checked)"); ok += 1; continue
    try:
        rendered = c["template"].format_map(r)
    except Exception as e:
        print(f"{cid}: template does not render: {e!r}"); continue
    check = c.get("check")
    held = True if not check else bool(eval(check, {"__builtins__": {}, "abs": abs, "min": min, "max": max}, {"r": r}))
    good = match(sentence, rendered) and held
    ok += good
    print(f"{cid}: {'OK' if good else 'MISMATCH'}\n   report:   {sentence}\n   rendered: {rendered}" + ("" if held else "\n   check is False"))
print(f"\n{ok}/{len(report)} claims reproduced")
'''


class Compiled(BaseModel):
    ok: bool
    usage: Usage
    error: str | None = None


def _cache_key(texts: dict[str, str], inputs: dict[str, Path], agent_spec: str, reference: Reference | None) -> str:
    """Everything a compilation depends on: the report, the inputs, the model (not its URL), and the code shown."""
    h = hashlib.sha1(json.dumps(texts, sort_keys=True).encode())
    h.update(agent_spec.split("@")[0].encode())
    code = [reference.files[k] for k in sorted(reference.files)] if reference else []
    for f in sorted(inputs.values()) + code:
        h.update(f.name.encode())
        h.update(hashlib.sha1(f.read_bytes()).digest())
    return h.hexdigest()[:16]


def compile_claims(texts: dict[str, str], title: str, inputs: dict[str, Path], agent_spec: str, cache_root: Path,
                   seed: int, reference: Reference | None = None) -> tuple[Path, Compiled]:
    """Compile once per (report, inputs); concurrent callers wait on a lock and reuse the result."""
    d = cache_root / _cache_key(texts, inputs, agent_spec, reference)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (d / "compiled.json").exists():
            return d, Compiled.model_validate_json((d / "compiled.json").read_text())
        work = d / "work"
        remove_tree(work)
        (work / "original").mkdir(parents=True)
        for name, src in {**inputs, **(reference.files if reference else {})}.items():
            (work / "original" / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, work / "original" / name)
        make_readonly(work / "original")
        (work / "report.json").write_text(json.dumps(texts, indent=2))
        (work / "verify.py").write_text(VERIFY_PY)
        report = "\n".join([f"**{title}**", "", *(f"- {cid}: {t}" for cid, t in texts.items())])
        agent = make_agent(agent_spec, transcript_path=d / "transcript.jsonl", seed=seed)
        intro, note = REFERENCES[reference.setting] if reference else (NO_CODE_INTRO, "")
        prompt = COMPILE_PROMPT.format(intro=intro, report=report, script_note=note)
        result = agent.run(prompt, work, required_files=("claims.py", "claims_spec.json"))
        ok = (work / "claims.py").is_file() and (work / "claims_spec.json").is_file()
        compiled = Compiled(ok=ok, usage=result.usage, error=None if ok else (result.error or "no claims.py/claims_spec.json"))
        (d / "compiled.json").write_text(compiled.model_dump_json(indent=2))
        return d, compiled


def revise_by_compiling(texts: dict[str, str], title: str, changelog: str, original_inputs: dict[str, Path],
                        corrected_inputs: dict[str, Path], out: Path, agent_spec: str, seed: int, rerun_fn,
                        reference: Reference | None = None, cache_root: Path | None = None
                        ) -> tuple[RevisedReport | None, Usage, dict]:
    """``cache_root`` is shared by every correction, changelog mode and suite of the same analysis."""
    endpoint = agent_spec.partition(":")[2]  # react:<endpoint> -> <endpoint> for the rewrite call
    cache, compiled = compile_claims(texts, title, original_inputs, agent_spec, cache_root or out.parent / "_compiled",
                                     seed, reference)
    diag: dict = {"compile_dir": str(cache), "compile_ok": compiled.ok, "compile_usage": compiled.usage.model_dump()}
    if not compiled.ok:
        return None, Usage(), {**diag, "error": compiled.error}
    work = cache / "work"
    try:
        links = {c.id: c for c in LinkedClaims.model_validate_json((work / "claims_spec.json").read_text()).claims
                 if c.id in texts}
    except (ValidationError, json.JSONDecodeError) as e:
        return None, Usage(), {**diag, "error": f"claims_spec.json invalid: {e}"[:500]}
    sandbox = Sandbox()
    original = rerun_fn(work / "claims.py", original_inputs, out / "rerun_original", sandbox) or {}
    new = rerun_fn(work / "claims.py", corrected_inputs, out / "rerun_corrected", sandbox) or {}
    verified = {cid for cid, c in links.items() if c.type != ClaimType.JUDGMENT and _verified(c, texts[cid], original)}
    llm = _Llm(endpoint, seed, Usage())
    revised, attention = decide_and_rewrite(texts, links, verified, original, new, changelog, llm)
    return revised, llm.usage, {**diag, "verified": sorted(verified), "attention": attention,
                                "links": {cid: c.model_dump() for cid, c in links.items()}}
