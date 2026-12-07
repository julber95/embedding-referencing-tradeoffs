"""Modèle REFERENCING : clients et commandes dans deux collections, reliées par client_id.

Collection `clients`   : {"_id": 1, "nom": "...", "email": "...", "ville": "...", "date_inscription": Date}
Collection `commandes` : {"_id": 101, "client_id": 1, "date": Date, "statut": "...", "montant": 45.0, "articles": [...]}
"""
from pymongo import ASCENDING

from .base import Modele, convertir_dates


class ModeleReferencing(Modele):
    nom = "referencing"
    collections = ("clients", "commandes")

    def __init__(self, db):
        super().__init__(db)
        self.clients = db["clients"]
        self.commandes = db["commandes"]

    # --- mise en place -------------------------------------------------------
    def charger(self, clients, commandes, taille_lot=1000):
        self.clients.drop()
        self.commandes.drop()
        for coll, docs in ((self.clients, clients), (self.commandes, commandes)):
            lot = []
            for d in docs:
                lot.append(convertir_dates(dict(d)))
                if len(lot) >= taille_lot:
                    coll.insert_many(lot, ordered=False)
                    lot = []
            if lot:
                coll.insert_many(lot, ordered=False)
        self.creer_index()

    def creer_index(self):
        # Index composé : retrouve les commandes d'un client ET les renvoie triées par _id.
        self.commandes.create_index([("client_id", ASCENDING), ("_id", ASCENDING)])

    # --- lectures ------------------------------------------------------------
    def lire_client(self, client_id):
        self.nb_requetes += 1
        return self.clients.find_one({"_id": client_id})

    def lire_commandes_client(self, client_id):
        self.nb_requetes += 1
        return list(self.commandes.find({"client_id": client_id}).sort("_id", ASCENDING))

    def lire_commande(self, commande_id):
        self.nb_requetes += 1
        return self.commandes.find_one({"_id": commande_id})

    def lire_client_avec_commandes(self, client_id):
        """Opération « fiche client + commandes » : 2 requêtes en referencing
        (on pourrait aussi faire un seul $lookup)."""
        client = self.lire_client(client_id)
        if client is not None:
            client["commandes"] = self.lire_commandes_client(client_id)
        return client

    # --- écritures -----------------------------------------------------------
    def modifier_commande(self, commande_id, nouveau_statut):
        self.nb_requetes += 1
        r = self.commandes.update_one({"_id": commande_id}, {"$set": {"statut": nouveau_statut}})
        return r.modified_count

    def modifier_client(self, client_id, nouvelle_ville):
        self.nb_requetes += 1
        r = self.clients.update_one({"_id": client_id}, {"$set": {"ville": nouvelle_ville}})
        return r.modified_count

    def ajouter_commande(self, client_id, commande):
        self.nb_requetes += 1
        c = convertir_dates(dict(commande))
        c["client_id"] = client_id
        self.commandes.insert_one(c)
        return 1
