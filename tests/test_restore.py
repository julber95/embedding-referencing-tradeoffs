"""restore() must bring the working database back to the reference, indexes included.
Needs a real MongoDB ($out across databases): run with MONGO_URI."""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import generate, write_jsonl  # noqa: E402

from bench.restore import ensure_reference, restore  # noqa: E402
from models import MODELS  # noqa: E402

PREFIX = "test_restore"
pytestmark = pytest.mark.skipif(not os.environ.get("MONGO_URI"), reason="needs a real MongoDB: set MONGO_URI")


@pytest.fixture(scope="module")
def setup(tmp_path_factory):
    from pymongo import MongoClient
    folder = tmp_path_factory.mktemp("card5")
    customers, orders = generate(200, 5, seed=42)
    write_jsonl(folder / "customers.jsonl", customers)
    write_jsonl(folder / "orders.jsonl", orders)
    (folder / "meta.json").write_text(json.dumps({"n_orders": len(orders), "seed": 42}))
    client = MongoClient(os.environ["MONGO_URI"])
    yield client, folder, customers, orders
    for name in client.list_database_names():
        if name.startswith(PREFIX):
            client.drop_database(name)


@pytest.mark.parametrize("name", ["embedding", "referencing", "hybrid"])
def test_restore_undoes_writes(setup, name):
    client, folder, customers, orders = setup
    assert ensure_reference(client, name, 5, folder, PREFIX) is True
    assert ensure_reference(client, name, 5, folder, PREFIX) is False   # already loaded
    restore(client, name, 5, PREFIX)
    m = MODELS[name](client[f"{PREFIX}_{name}_card5"])
    before = (m.get_customer_with_orders(1), m.get_order(3))

    m.update_customer(1, "Nowhere")
    m.update_order(3, "cancelled" if before[1]["status"] != "cancelled" else "paid")
    m.add_order(1, {"_id": 10**9, "date": "2026-12-01T00:00:00", "status": "pending",
                    "amount": 1.0, "items": []})
    assert m.get_customer_with_orders(1) != before[0]

    restore(client, name, 5, PREFIX)
    assert (m.get_customer_with_orders(1), m.get_order(3)) == before
    assert m.get_order(10**9) is None
    indexes = {k for coll in m.collections for k in m.db[coll].index_information()}
    expected = "orders._id_1" if name == "embedding" else "customer_id_1__id_1"
    assert expected in indexes


def test_reference_reloaded_when_data_changes(setup):
    client, folder, _, _ = setup
    ensure_reference(client, "referencing", 5, folder, PREFIX)
    (folder / "meta.json").write_text(json.dumps({"n_orders": 0, "seed": 7}))
    assert ensure_reference(client, "referencing", 5, folder, PREFIX) is True
