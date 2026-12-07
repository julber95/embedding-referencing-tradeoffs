"""Contrat 1 : interface commune à tous les modèles MongoDB.

Toutes les méthodes de lecture renvoient les MÊMES structures, quel que soit le modèle :
- un client : {"_id", "nom", "email", "ville", "date_inscription"} (sans ses commandes)
- une commande : {"_id", "client_id", "date", "statut", "montant", "articles"}
- les commandes d'un client : liste de commandes triée par _id

Chaque appel à la base incrémente self.nb_requetes, pour mesurer les requêtes
supplémentaires éventuelles du referencing.
"""
from abc import ABC, abstractmethod
from datetime import datetime


def convertir_dates(doc: dict, champs=("date", "date_inscription")) -> dict:
    """Les fichiers JSONL stockent les dates en ISO 8601 ; MongoDB les stocke en Date."""
    for c in champs:
        if c in doc and isinstance(doc[c], str):
            doc[c] = datetime.fromisoformat(doc[c])
    return doc


class Modele(ABC):
    nom: str = "abstrait"

    def __init__(self, db):
        """db : une base pymongo (client[nom_base])."""
        self.db = db
        self.nb_requetes = 0

    # --- mise en place -------------------------------------------------------
    @abstractmethod
    def charger(self, clients, commandes, taille_lot: int = 1000):
        """Vide les collections du modèle et y charge les données (listes de dicts)."""

    @abstractmethod
    def creer_index(self):
        ...

    # --- les opérations du workload -----------------------------------------
    @abstractmethod
    def lire_client(self, client_id): ...

    @abstractmethod
    def lire_commandes_client(self, client_id): ...

    @abstractmethod
    def lire_commande(self, commande_id): ...

    @abstractmethod
    def modifier_commande(self, commande_id, nouveau_statut): ...

    @abstractmethod
    def modifier_client(self, client_id, nouvelle_ville): ...

    @abstractmethod
    def ajouter_commande(self, client_id, commande): ...

    # --- mesures ---------------------------------------------------------------
    collections: tuple = ()

    def stats_stockage(self) -> dict:
        """Taille des données et des index, par collection et au total (en octets)."""
        res, total = {}, {"size": 0, "storageSize": 0, "totalIndexSize": 0, "count": 0}
        for nom in self.collections:
            s = self.db.command("collStats", nom)
            res[nom] = {k: s.get(k, 0) for k in total}
            for k in total:
                total[k] += res[nom][k]
        res["total"] = total
        return res

    def reinitialiser_compteur(self):
        self.nb_requetes = 0


class FauxModele(Modele):
    """Modèle qui ne fait rien : permet à P2 de coder le runner sans base."""
    nom = "faux"

    def __init__(self, db=None):
        super().__init__(db)

    def charger(self, clients, commandes, taille_lot=1000): pass
    def creer_index(self): pass

    def _op(self):
        self.nb_requetes += 1
        return None

    def lire_client(self, client_id): return self._op()
    def lire_commandes_client(self, client_id): return self._op()
    def lire_commande(self, commande_id): return self._op()
    def modifier_commande(self, commande_id, nouveau_statut): return self._op()
    def modifier_client(self, client_id, nouvelle_ville): return self._op()
    def ajouter_commande(self, client_id, commande): return self._op()
    def stats_stockage(self): return {"total": {"size": 0, "storageSize": 0, "totalIndexSize": 0, "count": 0}}
