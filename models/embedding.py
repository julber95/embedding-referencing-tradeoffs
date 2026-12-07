"""Modèle EMBEDDING : les commandes sont stockées dans un tableau à l'intérieur du client.

Collection `clients` :
{
  "_id": 1, "nom": "...", "email": "...", "ville": "...", "date_inscription": Date,
  "commandes": [
    {"_id": 101, "date": Date, "statut": "livree", "montant": 45.0, "articles": [...]},
    ...
  ]
}
Le client_id n'est pas répété dans les commandes : c'est le _id du document parent.
"""
from collections import defaultdict

from pymongo import ASCENDING

from .base import Modele, convertir_dates

SANS_COMMANDES = {"commandes": 0}


class ModeleEmbedding(Modele):
    nom = "embedding"
    collections = ("clients",)

    def __init__(self, db):
        super().__init__(db)
        self.clients = db["clients"]

    # --- mise en place -------------------------------------------------------
    def charger(self, clients, commandes, taille_lot=1000):
        self.clients.drop()
        par_client = defaultdict(list)
        for c in commandes:
            c = convertir_dates(dict(c))
            client_id = c.pop("client_id")
            par_client[client_id].append(c)
        lot = []
        for cl in clients:
            doc = convertir_dates(dict(cl))
            doc["commandes"] = sorted(par_client.get(doc["_id"], []), key=lambda c: c["_id"])
            lot.append(doc)
            if len(lot) >= taille_lot:
                self.clients.insert_many(lot, ordered=False)
                lot = []
        if lot:
            self.clients.insert_many(lot, ordered=False)
        self.creer_index()

    def creer_index(self):
        # Retrouver un client à partir d'une de ses commandes (lire / modifier une commande).
        self.clients.create_index([("commandes._id", ASCENDING)])

    # --- lectures ------------------------------------------------------------
    def lire_client(self, client_id):
        self.nb_requetes += 1
        return self.clients.find_one({"_id": client_id}, SANS_COMMANDES)

    def lire_commandes_client(self, client_id):
        self.nb_requetes += 1
        doc = self.clients.find_one({"_id": client_id}, {"commandes": 1})
        if doc is None:
            return []
        return [dict(c, client_id=client_id) for c in doc.get("commandes", [])]

    def lire_commande(self, commande_id):
        self.nb_requetes += 1
        # La projection $elemMatch ne renvoie que la commande demandée, pas tout le tableau.
        # (Équivalent à {"commandes.$": 1}, que mongomock ne sait pas simuler.)
        doc = self.clients.find_one({"commandes._id": commande_id},
                                    {"commandes": {"$elemMatch": {"_id": commande_id}}})
        if doc is None:
            return None
        return dict(doc["commandes"][0], client_id=doc["_id"])

    def lire_client_avec_commandes(self, client_id):
        """Opération « fiche client + commandes » : 1 seule requête en embedding."""
        self.nb_requetes += 1
        doc = self.clients.find_one({"_id": client_id})
        if doc is not None:
            doc["commandes"] = [dict(c, client_id=client_id) for c in doc.get("commandes", [])]
        return doc

    # --- écritures -----------------------------------------------------------
    def modifier_commande(self, commande_id, nouveau_statut):
        self.nb_requetes += 1
        r = self.clients.update_one({"commandes._id": commande_id},
                                    {"$set": {"commandes.$.statut": nouveau_statut}})
        return r.modified_count

    def modifier_client(self, client_id, nouvelle_ville):
        self.nb_requetes += 1
        r = self.clients.update_one({"_id": client_id}, {"$set": {"ville": nouvelle_ville}})
        return r.modified_count

    def ajouter_commande(self, client_id, commande):
        """Ajoute une commande à la fin du tableau : le document client grossit."""
        self.nb_requetes += 1
        c = convertir_dates(dict(commande))
        c.pop("client_id", None)
        r = self.clients.update_one({"_id": client_id}, {"$push": {"commandes": c}})
        return r.modified_count
