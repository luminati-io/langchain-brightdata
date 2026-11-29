"""The CodeQL step in security.yml fails unless the scan really reported no findings.

The first version read the results with `cat ... | jq`. With no results file, `cat`
failed, `jq` printed 0 for its empty input, and the step passed: a scan that never
ran counted as a clean scan.

These tests run the step's own script, taken from the workflow file, against results
folders in each state. They need bash and jq, which the CI runners have.
"""

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "security.yml"
RULE = "py/clear-text-logging-sensitive-data"


def gate_step():
    """The step as written in the workflow file: its shell, and its script without indent."""
    lines = WORKFLOW.read_text("utf-8").splitlines()
    start = lines.index("      - name: Fail on any finding")
    step = []
    for line in lines[start + 1 :]:
        if line.strip() and len(line) - len(line.lstrip()) <= 6:
            break
        step.append(line)
    run = step.index("        run: |")
    shell = [
        line.split(":", 1)[1].strip() for line in step[:run] if line.startswith("        shell:")
    ]
    script = "\n".join(line[10:] for line in step[run + 1 :]).strip() + "\n"
    return {"shell": shell[0] if shell else None, "run": script}


def sarif(*results):
    return json.dumps({"version": "2.1.0", "runs": [{"results": list(results)}]})


FINDING = {
    "ruleId": RULE,
    "message": {"text": "This expression logs sensitive data."},
    "locations": [
        {
            "physicalLocation": {
                "artifactLocation": {"uri": "langchain_brightdata/_utilities.py"},
                "region": {"startLine": 12},
            }
        }
    ],
}

# name -> (files in the results folder, or None for no folder at all; must the step pass?)
CASES = {
    "one clean results file": ({"python.sarif": sarif()}, True),
    "two clean results files": ({"python.sarif": sarif(), "actions.sarif": sarif()}, True),
    "one finding": ({"python.sarif": sarif(FINDING)}, False),
    "two findings": ({"python.sarif": sarif(FINDING, FINDING)}, False),
    "three findings in two files": (
        {"actions.sarif": sarif(FINDING), "python.sarif": sarif(FINDING, FINDING)},
        False,
    ),
    "a finding in the second file": (
        {"actions.sarif": sarif(), "python.sarif": sarif(FINDING)},
        False,
    ),
    "no results folder": (None, False),
    "an empty results folder": ({}, False),
    "a results folder with no results file": ({"notes.txt": "hello"}, False),
    "an empty results file": ({"python.sarif": ""}, False),
    "a results file that is not JSON": ({"python.sarif": "<html>502</html>"}, False),
    "a results file cut off in the middle": ({"python.sarif": sarif(FINDING)[:40]}, False),
    "a results file with no run": ({"python.sarif": json.dumps({"runs": []})}, False),
    "a clean file next to one that is not JSON": (
        {"actions.sarif": sarif(), "python.sarif": "oops"},
        False,
    ),
    "a clean file next to an empty one": ({"actions.sarif": sarif(), "python.sarif": ""}, False),
    "a clean file next to one with no run": (
        {"actions.sarif": sarif(), "python.sarif": json.dumps({"runs": []})},
        False,
    ),
    "a run with no results list": ({"python.sarif": json.dumps({"runs": [{}]})}, False),
    "a file with no runs key": ({"python.sarif": "{}"}, False),
    "a file with only spaces": ({"python.sarif": " \n "}, False),
    "runs that is null": ({"python.sarif": json.dumps({"runs": None})}, False),
    "a results list that is null": (
        {"python.sarif": json.dumps({"runs": [{"results": None}]})},
        False,
    ),
    "results that is not a list": (
        {"python.sarif": json.dumps({"runs": [{"results": {}}]})},
        False,
    ),
    "a list at the top of the file": ({"python.sarif": "[]"}, False),
    "two JSON documents in one file": ({"python.sarif": sarif() + sarif()}, False),
    "a results file with a space in its name": ({"my scan.sarif": sarif()}, True),
}


def run_gate(tmp_path, files):
    bash, jq = shutil.which("bash"), shutil.which("jq")
    if not bash or not jq:
        pytest.skip("needs bash and jq")
    results = tmp_path / "codeql"
    if files is not None:
        results.mkdir()
        for name, text in files.items():
            (results / name).write_text(text, "utf-8")
    # GitHub runs a "shell: bash" step as: bash --noprofile --norc -eo pipefail {0}
    script = tmp_path / "step.sh"
    script.write_bytes(gate_step()["run"].encode("utf-8"))
    return subprocess.run(
        [bash, "--noprofile", "--norc", "-eo", "pipefail", script.as_posix()],
        env={**os.environ, "RESULTS_DIR": results.as_posix()},
        capture_output=True,
        text=True,
        timeout=60,
    )


def test_the_step_runs_with_bash_so_a_failed_command_stops_it():
    # Without "shell: bash" GitHub leaves pipefail off, and a failed command inside a
    # pipe is ignored.
    assert gate_step()["shell"] == "bash"


def test_the_step_never_reads_results_through_a_pipe_from_cat():
    assert "cat " not in gate_step()["run"]


def test_the_script_is_read_whole_from_the_workflow_file():
    script = gate_step()["run"]

    assert script.startswith("shopt -s nullglob\n")
    assert script.rstrip().endswith("fi")
    assert "\r" not in script and "${{" not in script


@pytest.mark.parametrize("files", [None, {}, {"notes.txt": "hello"}])
def test_no_results_file_is_reported_as_a_scan_that_did_not_report(tmp_path, files):
    done = run_gate(tmp_path, files)

    assert done.returncode == 1
    assert "No CodeQL results file" in done.stdout and "did not report" in done.stdout


@pytest.mark.parametrize("text", ["", "oops", "{}", json.dumps({"runs": []})])
def test_a_results_file_without_a_run_is_named(tmp_path, text):
    done = run_gate(tmp_path, {"actions.sarif": sarif(), "python.sarif": text})

    assert done.returncode == 1
    assert "python.sarif holds no CodeQL run with results" in done.stdout


def test_a_clean_scan_says_how_many_files_it_read(tmp_path):
    done = run_gate(tmp_path, {"python.sarif": sarif(), "actions.sarif": sarif()})

    assert "CodeQL results files: 2, findings: 0" in done.stdout


@pytest.mark.parametrize("name", CASES)
def test_the_gate_passes_only_on_a_scan_that_reported_no_findings(tmp_path, name):
    files, must_pass = CASES[name]

    done = run_gate(tmp_path, files)

    assert (done.returncode == 0) is must_pass, done.stdout + done.stderr


def test_a_finding_is_printed_with_its_rule_and_place(tmp_path):
    done = run_gate(tmp_path, {"python.sarif": sarif(FINDING)})

    assert f"{RULE}: This expression logs sensitive data." in done.stdout
    assert "(langchain_brightdata/_utilities.py:12)" in done.stdout
