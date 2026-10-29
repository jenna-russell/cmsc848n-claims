import json
from pathlib import Path

import pytest

from claimrev.checks import CheckSyntaxError, check_keys, evaluate_check, parse_check, render
from claimrev.gold import gold_revision
from claimrev.schema import (Claim, ClaimType, InterventionOutcome, RemoveRows, Report, RevisedReport,
                             RevisionLabel, SetValues)
from claimrev.score import numbers_match, score
from claimrev.tables import TextTable


def test_check_evaluates_and_lists_keys():
    r = {"a": 2.0, "b": 1.0, "p": 0.01, "top": "x"}
    assert evaluate_check("r['a'] > r['b'] and r['p'] < 0.05", r).passed is True
    assert evaluate_check("r['top'] == 'y'", r).passed is False
    assert check_keys("abs(r['a'] - r['b']) > 0.5") == {"a", "b"}
    assert evaluate_check("r['missing'] > 0", r).passed is None


@pytest.mark.parametrize("expr", ["__import__('os')", "r.keys()", "open('x')", "[x for x in r]", "lambda: 1"])
def test_check_rejects_code(expr):
    with pytest.raises((CheckSyntaxError, SyntaxError)):
        parse_check(expr)


def test_table_patch_is_line_local(tmp_path: Path):
    src = tmp_path / "t.csv"
    src.write_text("a,b\n1, x\n2, y\n3, z\n")
    t = TextTable.read(src, header=True)
    t.apply(SetValues(column="b", rows=[1], values=["q"])).apply(RemoveRows(rows=[0])).write(tmp_path / "o.csv")
    assert (tmp_path / "o.csv").read_text() == "a,b\n2, q\n3, z\n"


def _report() -> Report:
    return Report(title="t", claims=[
        Claim(id="C1", type=ClaimType.COMPARISON, template="A ({a:.1f}) beats B ({b:.1f}).",
              cites=["a", "b"], check="r['a'] > r['b']"),
        Claim(id="C2", type=ClaimType.NUMERIC, template="There are {n} rows.", cites=["n"]),
        Claim(id="C3", type=ClaimType.NUMERIC, template="Site count is {k}.", cites=["k"]),
        Claim(id="C4", type=ClaimType.JUDGMENT, template="Use A.", cites=["C1"]),
    ])


def test_gold_labels():
    old = {"a": 2.0, "b": 1.0, "n": 10, "k": 3}
    gold = gold_revision("t", "i", _report(), old, {"a": 0.5, "b": 1.0, "n": 9, "k": 3})
    labels = {l.claim_id: (l.label, l.source) for l in gold.labels}
    assert gold.outcome == InterventionOutcome.FLIP
    assert labels == {"C1": (RevisionLabel.REVERSE, "auto"), "C2": (RevisionLabel.UPDATE, "auto"),
                      "C3": (RevisionLabel.KEEP, "auto"), "C4": (None, "pending")}
    assert gold_revision("t", "i", _report(), old, dict(old)).outcome == InterventionOutcome.NULL


def test_numbers_match_uses_gold_rounding():
    assert numbers_match("mean 249.8 vs 243.0", "now 249.83 versus 243.04")
    assert not numbers_match("mean 249.8 vs 243.0", "now 251.1 versus 243.0")


def test_score_counts_over_revision_and_stale():
    old = {"a": 2.0, "b": 1.0, "n": 10, "k": 3}
    gold = gold_revision("t", "i", _report(), old, {"a": 2.5, "b": 1.0, "n": 9, "k": 3})
    pred = RevisedReport(revisions=[
        {"claim_id": "C1", "label": "update", "new_text": render(_report().claims[0].template, {"a": 2.5, "b": 1.0})},
        {"claim_id": "C2", "label": "keep", "new_text": "There are 10 rows."},
        {"claim_id": "C3", "label": "update", "new_text": "Site count is 4."},
    ])
    s = score(gold, pred)
    by = {c.claim_id: c.correct for c in s.claims}
    assert by == {"C1": True, "C2": False, "C3": False}


def test_vacuous_check_is_dropped():
    from claimrev.stages.analyze import claim_issue
    c = Claim(id="C1", type=ClaimType.RANKING, template="Top is {top}.", cites=["top"], check="True")
    assert "never fail" in claim_issue(c, {"top": "x"}, {"C1"})


def test_finish_requires_valid_json(tmp_path: Path):
    from claimrev.agents.react import _output_problems
    (tmp_path / "report.json").write_text('{\\n "title": 1}')
    assert _output_problems(tmp_path, ("report.json", "analysis.py")) == [
        "report.json is not valid JSON: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)",
        "analysis.py is missing"]


def test_changed_category_name_is_a_reversal():
    report = Report(title="t", claims=[
        Claim(id="C1", type=ClaimType.COMPARISON, template="{heavier} are heavier ({m:.0f} g).",
              cites=["heavier", "m"], check="r['m'] > 0")])
    gold = gold_revision("t", "i", report, {"heavier": "MALE", "m": 4500.0}, {"heavier": "FEMALE", "m": 4400.0})
    assert gold.labels[0].label == RevisionLabel.REVERSE


def test_scientific_notation_and_churn():
    assert numbers_match("p = 0.000", "p = 3.1e-273")
    assert numbers_match("p = 0.013", "p = 1.3e-2")
    old = {"a": 2.0, "b": 1.0, "n": 10, "k": 3}
    gold = gold_revision("t", "i", _report(), old, dict(old))
    pred = RevisedReport(revisions=[{"claim_id": "C1", "label": "update", "new_text": "A (2.04) beats B (1.0)."}])
    c1 = next(c for c in score(gold, pred).claims if c.claim_id == "C1")
    assert c1.churn and c1.correct


def test_category_restatement_counts_as_correct():
    report = Report(title="t", claims=[
        Claim(id="C1", type=ClaimType.RANKING, template="{top} has the highest share ({share:.1%}).",
              cites=["top", "share"], check="r['share'] > 0")])
    gold = gold_revision("t", "i", report, {"top": "Prof-school", "share": 0.74}, {"top": "Doctorate", "share": 0.73})
    assert gold.labels[0].label == RevisionLabel.REVERSE and gold.labels[0].restatement
    pred = RevisedReport(revisions=[{"claim_id": "C1", "label": "update",
                                     "new_text": "Doctorate has the highest share (73.0%)."}])
    assert score(gold, pred).claims[0].correct


def test_readonly_inputs_can_be_cleaned_up(tmp_path: Path):
    from claimrev.sandbox import make_readonly, remove_tree
    d = tmp_path / "w" / "corrected"
    d.mkdir(parents=True)
    (d / "x.csv").write_text("a\n")
    make_readonly(d)
    with pytest.raises(PermissionError):
        (d / "x.csv").write_text("b\n")
    remove_tree(tmp_path / "w")
    assert not (tmp_path / "w").exists()


def test_pinned_ranking_check_gets_restatement():
    report = Report(title="t", claims=[
        Claim(id="C1", type=ClaimType.RANKING, template="{top} differs most (SMD {smd:.2f}).",
              cites=["top", "smd"], check="r['top'] == 'Glucose'")])
    gold = gold_revision("t", "i", report, {"top": "Glucose", "smd": 1.16}, {"top": "BloodPressure", "smd": 7.81})
    assert gold.labels[0].label == RevisionLabel.REVERSE
    assert gold.labels[0].restatement == "BloodPressure differs most (SMD 7.81)."


def test_revision_f1_and_strict_validation():
    from claimrev.cli import _strict_ok
    from claimrev.score import summarize
    from claimrev.stages.revise import RevisionRecord
    from claimrev.agents import Usage
    old = {"a": 2.0, "b": 1.0, "n": 10, "k": 3}
    gold = gold_revision("t", "i", _report(), old, {"a": 2.5, "b": 1.0, "n": 9, "k": 3})
    revisions = [
        {"claim_id": "C1", "label": "update", "new_text": render(_report().claims[0].template, {"a": 2.5, "b": 1.0})},
        {"claim_id": "C2", "label": "keep", "new_text": "There are 10 rows."},  # stale
        {"claim_id": "C3", "label": "update", "new_text": "Site count is 4."},  # over-revision
    ]
    summ = summarize([score(gold, RevisedReport(revisions=revisions))])
    assert (summ.revision_recall, summ.revision_precision, summ.revision_f1) == (0.5, 0.5, 0.5)

    def record(revs, error=None):
        return RevisionRecord(task_id="t", intervention_id="i", method="m", ok=True,
                              revised=RevisedReport(revisions=revs), usage=Usage(), error=error)
    complete = revisions + [{"claim_id": "C4", "label": "keep", "new_text": "Use A."}]
    assert _strict_ok(record(complete), gold)
    assert not _strict_ok(record(revisions), gold)  # C4 missing
    assert not _strict_ok(record(complete + complete[:1]), gold)  # C1 twice
    assert not _strict_ok(record(complete, error="no finish within 60 turns"), gold)


def test_failed_revision_scores_as_unchanged_report():
    old = {"a": 2.0, "b": 1.0, "n": 10, "k": 3}
    gold = gold_revision("t", "i", _report(), old, {"a": 2.5, "b": 1.0, "n": 10, "k": 3})
    s = score(gold, None)
    assert s.failed and {c.claim_id: c.correct for c in s.claims} == {"C1": False, "C2": True, "C3": True}


def test_retrieval_ranks_value_matches_first():
    from claimrev.retrieval import retrieve
    old = {"mean_age_disease": 56.626, "mean_age_no_disease": 52.585, "n_patients": 303, "share_male": 0.553}
    ev = retrieve("Patients with disease were older (56.6 vs 52.6 years); 55.3% were male.", old,
                  {**old, "mean_age_disease": 57.1}, "r['mean_age_disease'] = df.age.mean()")
    keys = [e.key for e in ev]
    assert set(keys[:3]) == {"mean_age_disease", "mean_age_no_disease", "share_male"}
    assert ev[keys.index("mean_age_disease")].new == 57.1


def test_endpoint_options_and_slug():
    from claimrev.agents import parse_endpoint
    from claimrev.cli import slug
    ep = parse_endpoint("qwen3.8-27b@http://localhost:8007/v1?effort=low&thinking=on&budget=2048")
    assert ep.url == "http://localhost:8007/v1"
    assert ep.extra_body["chat_template_kwargs"] == {"reasoning_effort": "low", "enable_thinking": True}
    assert ep.extra_body["thinking_token_budget"] == 2048 and ep.extra_body["top_k"] == 20
    assert slug("agent:react:qwen3.8-27b@http://x/v1?thinking=off") == "agent_react_qwen3.8-27b__thinking_off"
    assert slug("agent:react:qwen3.8-27b@http://x/v1") == "agent_react_qwen3.8-27b"


def test_apply_all_is_order_independent_for_commuting_patches(tmp_path: Path):
    src = tmp_path / "t.csv"
    src.write_text("a,b\n1,x\n2,y\n3,z\n4,w\n")
    t = TextTable.read(src, header=True)
    p1, p2 = RemoveRows(rows=[0]), SetValues(column="b", rows=[2], values=["q"])
    t.apply_all([p1, p2]).write(tmp_path / "o1.csv")
    t.apply_all([p2, p1]).write(tmp_path / "o2.csv")
    assert (tmp_path / "o1.csv").read_text() == (tmp_path / "o2.csv").read_text() == "a,b\n2,y\n3,q\n4,w\n"


def test_small_pvalues_are_compared_at_their_precision():
    assert not numbers_match("p = 9.11e-14", "p = 2.95e-11")
    assert numbers_match("p = 9.11e-14", "p = 9.106e-14")
    assert numbers_match("p = 0.000", "p = 3.1e-273")


def test_depgraph_keys_tolerate_unsafe_checks():
    from claimrev.methods.depgraph import _keys, _verified
    c = Claim(id="C1", type=ClaimType.COMPARISON, template="A is {a:.1f}.", cites=["a"], check="len(r) > 0")
    assert _keys(c) == {"a"}
    assert not _verified(c, "A is 1.0.", {"a": 1.0})


def test_round_state_judges_text_against_data():
    from claimrev.score_rounds import state_correct
    c = Claim(id="C1", type=ClaimType.COMPARISON, template="The disease group is older ({a:.1f} vs {b:.1f} years).",
              cites=["a", "b"], check="r['a'] > r['b']")
    now = {"a": 18.7, "b": 41.0}  # conclusion reversed
    assert state_correct(c, now, "The disease group is younger (18.7 vs 41.0 years).")
    assert not state_correct(c, now, "The disease group is older (18.7 vs 41.0 years).")
    assert state_correct(c, now, "This comparison was withdrawn after the correction.")
    assert state_correct(c, {"a": 50.0, "b": 41.0}, "Patients with disease are older on average (50.0 vs 41.0 years).")


def test_noexport_rewrite_renames_keys_consistently():
    from claimrev.noexport import rewrite
    src = ('import json\nmean_age = 3.0\ndf = {}\nr = {"mean_age": mean_age}\n'
           'json.dump(r, open("results.json", "w"))\n')
    out, n = rewrite(src, ["mean_age"])
    assert "mean_age" not in out and "/dev/null" in out and n >= 1
    ns: dict = {}
    exec(compile(out, "<t>", "exec"), ns)  # still runs


def test_ladder_counts_reproduced_claims_and_buries_real_script(tmp_path: Path):
    from claimrev.ladder import LadderStatus, make_buried, reproduced
    report, reference = _report(), {"a": 2.0, "b": 1.0, "n": 10, "k": 3}
    assert reproduced(report, reference, {"a": 2.0, "b": 1.0, "n": 9, "k": 3}) == 2
    assert reproduced(report, reference, {"a": 2.0, "b": 1.0, "n": 10}) is None  # a cited key is missing
    frozen = tmp_path / "frozen"
    (frozen / "ladder").mkdir(parents=True)
    (frozen / "analysis.py").write_text("x = 1  # final\n")
    (tmp_path / "draft.py").write_text("x = 2\n")
    status = make_buried(frozen, [tmp_path / "draft.py"], LadderStatus())
    buried = frozen / "ladder" / "buried"
    real = [n for n, src in json.loads((frozen / "ladder" / "buried.json").read_text()).items() if src == "real"]
    assert status.buried == ["analysis_1.py", "analysis_2.py"] and len(real) == 1
    assert (buried / real[0]).read_text() == "x = 1\n"  # comments are gone


def test_sandbox_kills_background_jobs(tmp_path: Path):
    import subprocess
    from claimrev.sandbox import Sandbox
    (tmp_path / "bg.py").write_text("import subprocess\nsubprocess.Popen('nohup sleep 61.5 >/dev/null 2>&1 &', shell=True)\n")
    assert Sandbox().run_script(tmp_path, "bg.py").ok
    left = subprocess.run(["pgrep", "-f", "^sleep 61.5$"], capture_output=True, text=True).stdout.split()
    assert left == []


def test_sandbox_bounds_process_count(tmp_path: Path):
    from claimrev.sandbox import Sandbox
    # On cgroup v1, user scopes can exist without delegation of the pids
    # controller. TasksMax is then accepted by systemd but cannot be enforced.
    # Probe the actual scope rather than treating an unsupported host as a bug.
    (tmp_path / "controllers.py").write_text(
        "from pathlib import Path\nprint(Path('/proc/self/cgroup').read_text())\n")
    controllers = Sandbox(max_tasks=32).run_script(tmp_path, "controllers.py")
    assert controllers.ok
    memberships = [line.split(":", 2) for line in controllers.stdout.splitlines() if ":" in line]
    pids = next((path for _, names, path in memberships if "pids" in names.split(",")), None)
    scope = next((path for _, names, path in memberships if names == "name=systemd"), None)
    if pids is not None and scope is not None and pids != scope:
        pytest.skip("host does not delegate the cgroup v1 pids controller to systemd user scopes")
    (tmp_path / "fork.py").write_text(
        "import subprocess\nps = []\ntry:\n    for _ in range(100):\n        ps.append(subprocess.Popen(['sleep', '5']))\n"
        "except OSError:\n    pass\nprint(len(ps))\nfor p in ps:\n    p.kill()\n")
    res = Sandbox(max_tasks=32).run_script(tmp_path, "fork.py")
    assert res.ok and int(res.stdout) < 32


def test_reproducibility_ignores_last_bit_float_noise():
    from claimrev.stages.analyze import same_results
    assert same_results({"mae": 17516.50331476331, "n": 3, "g": ["a"]}, {"mae": 17516.503314763308, "n": 3, "g": ["a"]})
    assert not same_results({"mae": 17516.5}, {"mae": 17516.6})
    assert not same_results({"p": 1e-20}, {"p": 2e-20})


def _roundtrip_spec(name: str, **kw):
    from claimrev.tasks import PatchFile
    return PatchFile(name=name, **kw)


def test_tab_delimited_text_patches(tmp_path: Path):
    from claimrev.tables import load_table
    (tmp_path / "d.txt").write_text("a\tb\n1\tx\n2\ty\n")
    t = load_table(tmp_path / "d.txt", _roundtrip_spec("d.txt", delimiter="\t"))
    assert list(t.frame()["b"]) == ["x", "y"]
    t.apply_all([SetValues(column="a", rows=[1], values=["5"]), RemoveRows(rows=[0])]).write(tmp_path / "o.txt")
    assert (tmp_path / "o.txt").read_text() == "a\tb\n5\ty\n"


@pytest.mark.parametrize("suffix", [".xlsx", ".xls"])
def test_excel_patches_keep_types_and_header_rows(tmp_path: Path, suffix: str):
    import datetime as dt
    import pandas as pd
    from claimrev.tables import load_table
    rows = [["note", None, None], ["id", "amount", "when"], [1, 10.5, dt.datetime(2020, 1, 2)],
            [2, 20.0, dt.datetime(2020, 1, 3)], [3, 30.0, dt.datetime(2020, 1, 4)]]
    src = tmp_path / f"s{suffix}"
    if suffix == ".xlsx":
        import openpyxl
        wb = openpyxl.Workbook(); ws = wb.active; ws.title = "data"
        for r in rows:
            ws.append(r)
        wb.save(src)
    else:
        import xlwt
        wb = xlwt.Workbook(); ws = wb.add_sheet("data"); date = xlwt.easyxf(num_format_str="yyyy-mm-dd")
        for i, r in enumerate(rows):
            for j, v in enumerate(r):
                if v is not None:
                    ws.write(i, j, v, date) if isinstance(v, dt.datetime) else ws.write(i, j, v)
        wb.save(str(src))
    t = load_table(src, _roundtrip_spec(src.name, preamble=1))
    assert t.columns == ("id", "amount", "when") and len(t) == 3
    t.write(tmp_path / f"noop{suffix}")
    before = pd.read_excel(src, header=1)
    pd.testing.assert_frame_equal(pd.read_excel(tmp_path / f"noop{suffix}", header=1), before)
    t.apply_all([SetValues(column="amount", rows=[2], values=["15"]), RemoveRows(rows=[0])]).write(tmp_path / f"o{suffix}")
    after = pd.read_excel(tmp_path / f"o{suffix}", header=1)
    assert list(after["id"]) == [2, 3] and list(after["amount"]) == [20.0, 15.0]
    assert pd.api.types.is_datetime64_any_dtype(after["when"])


def test_npy_patches(tmp_path: Path):
    import numpy as np
    from claimrev.tables import load_table
    np.save(tmp_path / "x.npy", np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]))
    t = load_table(tmp_path / "x.npy", _roundtrip_spec("x.npy"))
    t.apply_all([SetValues(column="c1", rows=[2], values=["7"]), RemoveRows(rows=[0])]).write(tmp_path / "o.npy")
    assert np.load(tmp_path / "o.npy").tolist() == [[3.0, 4.0], [5.0, 7.0]]


def test_nested_inputs_are_copied_by_relative_path(tmp_path: Path):
    from claimrev.data_sources import inputs_in
    from claimrev.sandbox import fresh_copy
    (tmp_path / "src" / "heart+disease").mkdir(parents=True)
    (tmp_path / "src" / "heart+disease" / "a.data").write_text("1\n")
    (tmp_path / "src" / "top.csv").write_text("x\n")
    files = inputs_in(tmp_path / "src")
    assert sorted(files) == ["heart+disease/a.data", "top.csv"]
    dest = fresh_copy(files, tmp_path / "dest")
    assert (dest / "heart+disease" / "a.data").read_text() == "1\n"
