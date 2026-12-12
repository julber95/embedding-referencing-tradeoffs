"""The sequences of the 27 workloads measured in results/raw/ (810 runs, seeds 42-46)
must never change, so that the published runs stay reproducible.

tests/sequence_fingerprints.json holds, for each of these workloads and seeds, a
SHA-256 of the measured and of the warm-up operations (names and arguments), built on
generate(300, 5, seed=42). It was written once, before R5 was added to the workloads, by
code whose bench/sequence.py, bench/workloads.py, workloads.yaml and data/generate.py are
those of the published runs (commit c1ec873, results/raw/environment.json):

    uv run python tests/test_sequence_reproducibility.py --write   # refuses if the file exists
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import generate  # noqa: E402

from bench.sequence import DatasetIndex, build_sequence  # noqa: E402
from bench.workloads import load_workloads  # noqa: E402

FINGERPRINTS = Path(__file__).resolve().parent / "sequence_fingerprints.json"


def digest(ops) -> str:
    payload = json.dumps([[op.name, list(op.args)] for op in ops], sort_keys=True)
    return hashlib.sha256(payload.encode()).hexdigest()


def fingerprints(names, index) -> dict:
    workloads = load_workloads()
    out = {}
    for name in names:
        w = workloads[name]
        for seed in w.seeds:
            seq = build_sequence(w, seed, index)
            out[f"{name}/{seed}"] = {"measured": digest(seq.measured), "warmup": digest(seq.warmup)}
    return out


def small_index() -> DatasetIndex:
    return DatasetIndex.from_records(*generate(300, 5, seed=42))


def test_published_sequences_are_unchanged():
    expected = json.loads(FINGERPRINTS.read_text())
    assert len(expected) == 27 * 5
    names = sorted({key.split("/")[0] for key in expected})
    assert fingerprints(names, small_index()) == expected


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--write", action="store_true", help="overwrite the fingerprint file")
    if not p.parse_args().write:
        raise SystemExit("nothing to do: pass --write to create the fingerprint file")
    if FINGERPRINTS.exists():
        raise SystemExit(f"{FINGERPRINTS} exists: it is the reference, delete it by hand only on purpose")
    fp = fingerprints(list(load_workloads()), small_index())
    FINGERPRINTS.write_text(json.dumps(fp, indent=1, sort_keys=True) + "\n")
    print(f"{len(fp)} fingerprints -> {FINGERPRINTS}")
