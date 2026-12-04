import subprocess
from pathlib import Path

import pytest


BUILD_SCRIPT = Path(__file__).resolve().parents[3] / "build.sh"


@pytest.mark.parametrize("option", ["--build-type", "--install-prefix"])
def test_trailing_option_requires_value(option, tmp_path):
    result = subprocess.run(
        ["bash", str(BUILD_SCRIPT), "--dry-run", option],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=3,
    )

    assert result.returncode == 1
    assert option in result.stderr
