import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench.experiments import plan  # noqa: E402


def test_loop_order_and_model_alternation():
    runs = plan([5, 50], [1, 2], ["crm", "mixed"], ["embedding", "referencing"])
    assert len(runs) == 2 * 2 * 2 * 2
    assert runs[:4] == [(5, 1, "crm", "embedding"), (5, 1, "crm", "referencing"),
                        (5, 1, "mixed", "embedding"), (5, 1, "mixed", "referencing")]
    assert runs[4:6] == [(5, 2, "crm", "referencing"), (5, 2, "crm", "embedding")]
    assert runs[8][0] == 50


def test_git_commit_ignores_untracked_files(tmp_path, monkeypatch):
    import subprocess
    import bench.experiments as ex

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    (tmp_path / "a.txt").write_text("a")
    git("add", "a.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    monkeypatch.setattr(ex, "ROOT", tmp_path)

    (tmp_path / "session.log").write_text("log")
    assert ex.git_commit()["dirty"] is False
    (tmp_path / "a.txt").write_text("changed")
    assert ex.git_commit()["dirty"] is True
