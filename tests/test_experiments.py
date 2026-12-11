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
