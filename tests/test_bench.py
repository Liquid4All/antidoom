"""bench.sh with a stand-in for uv: which HF repo it asks for the GGUFs."""

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("repo", ["org/shipped-GGUF", None])
def test_the_ggufs_come_from_the_repo_the_caller_names(tmp_path, repo):
    log = tmp_path / "uv.log"
    uv = tmp_path / "bin" / "uv"
    uv.parent.mkdir()
    uv.write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" >> {log}\nexit 1\n')
    uv.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if k not in ("REPO", "VOICED", "POOL")}
    env |= {"PATH": f"{uv.parent}:{env['PATH']}", "LLAMA_CPP": "x", "BENCH": str(tmp_path), "TAG": "t"}
    env |= {"MODEL": str(tmp_path / "model")} | ({"REPO": repo} if repo else {})
    run = subprocess.run(["bash", ROOT / "scripts/audio/bench.sh"], env=env, capture_output=True, text=True)
    assert run.returncode != 0
    if repo:
        assert log.read_text().splitlines()[-2:] == [repo, str(tmp_path / "model")]
    else:
        assert not log.exists()
