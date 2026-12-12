"""HYBRID model (Subset Pattern): referencing + bounded embedding.

Collection customers: customer information, n_orders and recent_orders
(at most K full orders, without the redundant customer_id).
Collection orders: full history, source of truth, with customer_id.

"Recent" orders are the customer's K largest _id, in line with the increasing
ids of the protocol. Returned lists are sorted by ascending _id, as in the
two other models.

Writes to the two collections are not atomic together.
This model assumes sequential execution without failures (standalone MongoDB
provided by Docker). A failure or concurrent writes may require rebuilding
the subset from the orders collection.
"""
from collections import defaultdict

from pymongo import ASCENDING

from .base import RECENT_ORDERS, Model, convert_dates


WITHOUT_SUBSET = {"recent_orders": 0, "n_orders": 0}


class HybridModel(Model):
    name = "hybrid"
    collections = ("customers", "orders")

    def __init__(self, db, subset_size: int = RECENT_ORDERS):
        super().__init__(db)
        if not isinstance(subset_size, int) or isinstance(subset_size, bool) or subset_size < 1:
            raise ValueError("subset_size must be a strictly positive integer")
        self.subset_size = subset_size
        self.customers = db["customers"]
        self.orders = db["orders"]

    @staticmethod
    def _embed(order):
        """Copy of an order, without the parent customer's id."""
        doc = dict(order)
        doc.pop("customer_id", None)
        return doc

    @staticmethod
    def _restore(orders, customer_id):
        """Return orders in the common contract format."""
        return [dict(o, customer_id=customer_id) for o in orders]

    # --- setup ---------------------------------------------------------------
    def load(self, customers, orders, batch_size: int = 1000):
        if batch_size < 1:
            raise ValueError("batch_size must be strictly positive")
        self.customers.drop()
        self.orders.drop()

        # Keep only K orders per customer in memory, on top of the batch.
        recent = defaultdict(list)
        counts = defaultdict(int)
        batch = []
        for o in orders:
            doc = convert_dates(dict(o))
            cid = doc["customer_id"]
            counts[cid] += 1
            subset = recent[cid]
            subset.append(self._embed(doc))
            subset.sort(key=lambda x: x["_id"])
            if len(subset) > self.subset_size:
                subset.pop(0)

            batch.append(doc)
            if len(batch) >= batch_size:
                self.orders.insert_many(batch, ordered=False)
                batch = []
        if batch:
            self.orders.insert_many(batch, ordered=False)

        batch = []
        for cu in customers:
            doc = convert_dates(dict(cu))
            cid = doc["_id"]
            doc["n_orders"] = counts.get(cid, 0)
            doc["recent_orders"] = recent.get(cid, [])
            batch.append(doc)
            if len(batch) >= batch_size:
                self.customers.insert_many(batch, ordered=False)
                batch = []
        if batch:
            self.customers.insert_many(batch, ordered=False)
        self.create_indexes()

    def create_indexes(self):
        # Same index as referencing, for the full history and sorting.
        # Subset access uses the customer's _id index (automatic).
        self.orders.create_index([("customer_id", ASCENDING), ("_id", ASCENDING)])

    # --- reads ---------------------------------------------------------------
    def get_customer(self, customer_id):
        self.n_queries += 1
        return self.customers.find_one({"_id": customer_id}, WITHOUT_SUBSET)

    def get_customer_orders(self, customer_id):
        """Full history: direct access to the reference collection."""
        self.n_queries += 1
        return list(self.orders.find({"customer_id": customer_id}).sort("_id", ASCENDING))

    def get_order(self, order_id):
        self.n_queries += 1
        return self.orders.find_one({"_id": order_id})

    def get_customer_with_orders(self, customer_id):
        """Full profile: 1 call if the subset holds everything, otherwise 2.

        The result always contains ALL orders, not only K.
        """
        self.n_queries += 1
        doc = self.customers.find_one({"_id": customer_id})
        if doc is None:
            return None
        recent = doc.pop("recent_orders")
        n = doc.pop("n_orders")
        if n <= self.subset_size and len(recent) == n:
            doc["orders"] = self._restore(recent, customer_id)
        else:
            doc["orders"] = self.get_customer_orders(customer_id)
        return doc

    def get_recent_orders(self, customer_id):
        """R5: the RECENT_ORDERS last orders of the subset, sorted by _id.

        Served from the subset only, so the subset must hold at least RECENT_ORDERS orders.
        """
        if self.subset_size < RECENT_ORDERS:
            raise ValueError(f"subset_size={self.subset_size} < RECENT_ORDERS={RECENT_ORDERS}: "
                             "the subset cannot answer get_recent_orders")
        self.n_queries += 1
        doc = self.customers.find_one({"_id": customer_id}, {"recent_orders": 1})
        if doc is None:
            return []
        return self._restore(doc["recent_orders"][-RECENT_ORDERS:], customer_id)

    # --- writes --------------------------------------------------------------
    def update_order(self, order_id, new_status):
        """Update the source of truth, then the copy if it exists.

        Return 1 if the status actually changed, otherwise 0, like the
        two other models. No extra index on the subset.
        """
        self.n_queries += 1
        previous = self.orders.find_one_and_update(
            {"_id": order_id, "status": {"$ne": new_status}},
            {"$set": {"status": new_status}},
            projection={"customer_id": 1},
        )
        if previous is None:
            return 0
        self.n_queries += 1
        self.customers.update_one(
            {"_id": previous["customer_id"], "recent_orders._id": order_id},
            {"$set": {"recent_orders.$.status": new_status}},
        )
        return 1

    def update_customer(self, customer_id, new_city):
        self.n_queries += 1
        r = self.customers.update_one({"_id": customer_id}, {"$set": {"city": new_city}})
        return r.modified_count

    def add_order(self, customer_id, order):
        """Insert into the history, increment the counter and bound the subset.

        The existence check prevents creating an orphan order.
        An _id already in use is rejected by the orders collection.
        The two writes are separate: see the module's limitations.
        """
        self.n_queries += 1
        if self.customers.find_one({"_id": customer_id}, {"_id": 1}) is None:
            return 0

        doc = convert_dates(dict(order))
        doc["customer_id"] = customer_id
        self.n_queries += 1
        self.orders.insert_one(doc)

        # MongoDB sorts the array then keeps only its last K elements.
        # The counter and the array are updated atomically inside the
        # customer document (but not together with the insertion).
        self.n_queries += 1
        r = self.customers.update_one(
            {"_id": customer_id},
            {
                "$inc": {"n_orders": 1},
                "$push": {"recent_orders": {
                    "$each": [self._embed(doc)],
                    "$sort": {"_id": 1},
                    "$slice": -self.subset_size,
                }},
            },
        )
        if r.matched_count != 1:
            raise RuntimeError("Customer disappeared after insertion; check subset consistency")
        return 1
