"""REFERENCING model: customers and orders in two collections, linked by customer_id.

Collection `customers`: {"_id": 1, "name": "...", "email": "...", "city": "...", "signup_date": Date}
Collection `orders`:    {"_id": 101, "customer_id": 1, "date": Date, "status": "...", "amount": 45.0, "items": [...]}
"""
from pymongo import ASCENDING, DESCENDING

from .base import RECENT_ORDERS, Model, convert_dates


class ReferencingModel(Model):
    name = "referencing"
    collections = ("customers", "orders")

    def __init__(self, db):
        super().__init__(db)
        self.customers = db["customers"]
        self.orders = db["orders"]

    # --- setup ---------------------------------------------------------------
    def load(self, customers, orders, batch_size=1000):
        self.customers.drop()
        self.orders.drop()
        for coll, docs in ((self.customers, customers), (self.orders, orders)):
            batch = []
            for d in docs:
                batch.append(convert_dates(dict(d)))
                if len(batch) >= batch_size:
                    coll.insert_many(batch, ordered=False)
                    batch = []
            if batch:
                coll.insert_many(batch, ordered=False)
        self.create_indexes()

    def create_indexes(self):
        # Compound index: finds a customer's orders AND returns them sorted by _id.
        self.orders.create_index([("customer_id", ASCENDING), ("_id", ASCENDING)])

    # --- reads ---------------------------------------------------------------
    def get_customer(self, customer_id):
        self.n_queries += 1
        return self.customers.find_one({"_id": customer_id})

    def get_customer_orders(self, customer_id):
        self.n_queries += 1
        return list(self.orders.find({"customer_id": customer_id}).sort("_id", ASCENDING))

    def get_order(self, order_id):
        self.n_queries += 1
        return self.orders.find_one({"_id": order_id})

    def get_customer_with_orders(self, customer_id):
        """"Customer profile + orders" operation: 2 queries with referencing
        (a single $lookup would also work)."""
        customer = self.get_customer(customer_id)
        if customer is not None:
            customer["orders"] = self.get_customer_orders(customer_id)
        return customer

    def get_recent_orders(self, customer_id):
        """Index (customer_id, _id) walked backwards: the RECENT_ORDERS largest _id."""
        self.n_queries += 1
        recent = list(self.orders.find({"customer_id": customer_id})
                      .sort("_id", DESCENDING).limit(RECENT_ORDERS))
        recent.reverse()
        return recent

    # --- writes --------------------------------------------------------------
    def update_order(self, order_id, new_status):
        self.n_queries += 1
        r = self.orders.update_one({"_id": order_id}, {"$set": {"status": new_status}})
        return r.modified_count

    def update_customer(self, customer_id, new_city):
        self.n_queries += 1
        r = self.customers.update_one({"_id": customer_id}, {"$set": {"city": new_city}})
        return r.modified_count

    def add_order(self, customer_id, order):
        self.n_queries += 1
        o = convert_dates(dict(order))
        o["customer_id"] = customer_id
        self.orders.insert_one(o)
        return 1
