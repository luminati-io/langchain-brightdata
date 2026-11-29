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
import yaml

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "security.yml"
RULE = "py/clear-text-logging-sensitive-data"


def gate_step():
    steps = yaml.safe_load(WORKFLOW.read_text("utf-8"))["jobs"]["codeql"]["steps"]
    return next(step for step in steps if step["name"] == "Fail on any finding")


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
    script.write_text(gate_step()["run"], "utf-8", newline="\n")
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


@pytest.mark.parametrize("name", CASES)
def test_the_gate_passes_only_on_a_scan_that_reported_no_findings(tmp_path, name):
    files, must_pass = CASES[name]

    done = run_gate(tmp_path, files)

    assert (done.returncode == 0) is must_pass, done.stdout + done.stderr


def test_a_finding_is_printed_with_its_rule_and_place(tmp_path):
    done = run_gate(tmp_path, {"python.sarif": sarif(FINDING)})

    assert f"{RULE}: This expression logs sensitive data." in done.stdout
    assert "(langchain_brightdata/_utilities.py:12)" in done.stdout
