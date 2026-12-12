"""Contract 1: common interface shared by all MongoDB models.

All read methods return the SAME structures, whatever the model:
- a customer: {"_id", "name", "email", "city", "signup_date"} (without its orders)
- an order: {"_id", "customer_id", "date", "status", "amount", "items"}
- a customer's orders: list of orders sorted by _id

Each database call increments self.n_queries, to measure any extra queries
needed by referencing.
"""
from abc import ABC, abstractmethod
from datetime import datetime

# Number of orders returned by get_recent_orders (operation R5).
RECENT_ORDERS = 5


def convert_dates(doc: dict, fields=("date", "signup_date")) -> dict:
    """JSONL files store dates as ISO 8601 strings; MongoDB stores them as Date."""
    for f in fields:
        if f in doc and isinstance(doc[f], str):
            doc[f] = datetime.fromisoformat(doc[f])
    return doc


class Model(ABC):
    name: str = "abstract"

    def __init__(self, db):
        """db: a pymongo database (client[db_name])."""
        self.db = db
        self.n_queries = 0

    # --- setup ---------------------------------------------------------------
    @abstractmethod
    def load(self, customers, orders, batch_size: int = 1000):
        """Drop the model's collections and load the data into them (lists of dicts)."""

    @abstractmethod
    def create_indexes(self):
        ...

    # --- workload operations -------------------------------------------------
    @abstractmethod
    def get_customer(self, customer_id): ...

    @abstractmethod
    def get_customer_orders(self, customer_id): ...

    @abstractmethod
    def get_order(self, order_id): ...

    @abstractmethod
    def get_customer_with_orders(self, customer_id):
        """The customer with all its orders in an "orders" list (None if unknown)."""

    @abstractmethod
    def get_recent_orders(self, customer_id):
        """The customer's RECENT_ORDERS orders with the largest _id (fewer if it has
        fewer), sorted by ascending _id, in the common order format ([] if unknown)."""

    @abstractmethod
    def update_order(self, order_id, new_status): ...

    @abstractmethod
    def update_customer(self, customer_id, new_city): ...

    @abstractmethod
    def add_order(self, customer_id, order): ...

    # --- measurements ----------------------------------------------------------
    collections: tuple = ()

    def storage_stats(self) -> dict:
        """Data and index size, per collection and in total (in bytes)."""
        res, total = {}, {"size": 0, "storageSize": 0, "totalIndexSize": 0, "count": 0}
        for name in self.collections:
            s = self.db.command("collStats", name)
            res[name] = {k: s.get(k, 0) for k in total}
            for k in total:
                total[k] += res[name][k]
        res["total"] = total
        return res

    def reset_counter(self):
        self.n_queries = 0


class FakeModel(Model):
    """Model that does nothing: lets P2 write the runner without a database."""
    name = "fake"

    def __init__(self, db=None):
        super().__init__(db)

    def load(self, customers, orders, batch_size=1000): pass
    def create_indexes(self): pass

    def _op(self):
        self.n_queries += 1
        return None

    def get_customer(self, customer_id): return self._op()
    def get_customer_orders(self, customer_id): return self._op()
    def get_order(self, order_id): return self._op()
    def get_customer_with_orders(self, customer_id): return self._op()
    def get_recent_orders(self, customer_id): return self._op()
    def update_order(self, order_id, new_status): return self._op()
    def update_customer(self, customer_id, new_city): return self._op()
    def add_order(self, customer_id, order): return self._op()
    def storage_stats(self): return {"total": {"size": 0, "storageSize": 0, "totalIndexSize": 0, "count": 0}}
