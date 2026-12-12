"""EMBEDDING model: orders are stored in an array inside the customer document.

Collection `customers`:
{
  "_id": 1, "name": "...", "email": "...", "city": "...", "signup_date": Date,
  "orders": [
    {"_id": 101, "date": Date, "status": "delivered", "amount": 45.0, "items": [...]},
    ...
  ]
}
customer_id is not repeated in the orders: it is the _id of the parent document.
"""
from collections import defaultdict

from pymongo import ASCENDING

from .base import RECENT_ORDERS, Model, convert_dates

WITHOUT_ORDERS = {"orders": 0}


class EmbeddingModel(Model):
    name = "embedding"
    collections = ("customers",)

    def __init__(self, db):
        super().__init__(db)
        self.customers = db["customers"]

    # --- setup ---------------------------------------------------------------
    def load(self, customers, orders, batch_size=1000):
        self.customers.drop()
        per_customer = defaultdict(list)
        for o in orders:
            o = convert_dates(dict(o))
            customer_id = o.pop("customer_id")
            per_customer[customer_id].append(o)
        batch = []
        for cu in customers:
            doc = convert_dates(dict(cu))
            doc["orders"] = sorted(per_customer.get(doc["_id"], []), key=lambda o: o["_id"])
            batch.append(doc)
            if len(batch) >= batch_size:
                self.customers.insert_many(batch, ordered=False)
                batch = []
        if batch:
            self.customers.insert_many(batch, ordered=False)
        self.create_indexes()

    def create_indexes(self):
        # Find a customer from one of its orders (read / update an order).
        self.customers.create_index([("orders._id", ASCENDING)])

    # --- reads ---------------------------------------------------------------
    def get_customer(self, customer_id):
        self.n_queries += 1
        return self.customers.find_one({"_id": customer_id}, WITHOUT_ORDERS)

    def get_customer_orders(self, customer_id):
        self.n_queries += 1
        doc = self.customers.find_one({"_id": customer_id}, {"orders": 1})
        if doc is None:
            return []
        return [dict(o, customer_id=customer_id) for o in doc.get("orders", [])]

    def get_order(self, order_id):
        self.n_queries += 1
        # The $elemMatch projection returns only the requested order, not the whole array.
        # (Equivalent to {"orders.$": 1}, which mongomock cannot simulate.)
        doc = self.customers.find_one({"orders._id": order_id},
                                      {"orders": {"$elemMatch": {"_id": order_id}}})
        if doc is None:
            return None
        return dict(doc["orders"][0], customer_id=doc["_id"])

    def get_customer_with_orders(self, customer_id):
        """"Customer profile + orders" operation: a single query with embedding."""
        self.n_queries += 1
        doc = self.customers.find_one({"_id": customer_id})
        if doc is not None:
            doc["orders"] = [dict(o, customer_id=customer_id) for o in doc.get("orders", [])]
        return doc

    def get_recent_orders(self, customer_id):
        """The last RECENT_ORDERS elements of the array, which is sorted by _id."""
        self.n_queries += 1
        # "_id": 1 is required: with $slice alone, MongoDB returns all other fields.
        doc = self.customers.find_one({"_id": customer_id},
                                      {"_id": 1, "orders": {"$slice": -RECENT_ORDERS}})
        if doc is None:
            return []
        return [dict(o, customer_id=customer_id) for o in doc["orders"]]

    # --- writes --------------------------------------------------------------
    def update_order(self, order_id, new_status):
        self.n_queries += 1
        r = self.customers.update_one({"orders._id": order_id},
                                      {"$set": {"orders.$.status": new_status}})
        return r.modified_count

    def update_customer(self, customer_id, new_city):
        self.n_queries += 1
        r = self.customers.update_one({"_id": customer_id}, {"$set": {"city": new_city}})
        return r.modified_count

    def add_order(self, customer_id, order):
        """Append an order to the end of the array: the customer document grows."""
        self.n_queries += 1
        o = convert_dates(dict(order))
        o.pop("customer_id", None)
        r = self.customers.update_one({"_id": customer_id}, {"$push": {"orders": o}})
        return r.modified_count
