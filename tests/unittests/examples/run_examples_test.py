"""Check output routing without running the scientific examples."""

import os
from pathlib import Path
import subprocess


def test_runner_keeps_generated_comparisons_under_results(tmp_path):
    runner = Path(__file__).resolve().parents[3] / "run_examples.sh"
    folder = tmp_path / "examples/comparisons"
    folder.mkdir(parents=True)
    for name in ("build_curated_preset", "compare_sun_yao_water"):
        (folder / f"{name}.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "assert sys.argv[1] == '--output'\n"
            "assert Path(sys.argv[2]).parts[0] == 'results'\n"
        )
    # Supply the two example names even on CI runners without ripgrep.
    finder = tmp_path / "rg"
    finder.write_text('#!/bin/sh\nprintf "%s\\0" examples/comparisons/*.py\n')
    finder.chmod(0o755)
    completed = subprocess.run(
        ["bash", str(runner), str(finder)],
        cwd=tmp_path,
        env={**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}"},
        capture_output=True, text=True, check=True,
    )
    assert completed.stdout.count("Running examples/comparisons/") == 2
