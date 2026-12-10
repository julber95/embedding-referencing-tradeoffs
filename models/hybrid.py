"""Modèle HYBRIDE (Subset Pattern) : referencing + embedding borné.

Collection clients : informations client, nb_commandes et commandes_recentes
(au plus K commandes complètes, sans client_id redondant).
Collection commandes : historique complet, source de vérité, avec client_id.

Les commandes « récentes » sont les K plus grands _id du client, conformément
aux identifiants croissants du protocole. Les listes retournées sont triées
par _id croissant, comme dans les deux autres modèles.

Les écritures dans les deux collections ne sont pas atomiques ensemble.
Ce modèle suppose une exécution séquentielle sans panne (MongoDB standalone
fourni par Docker). Une panne ou des écritures concurrentes peuvent nécessiter
une reconstruction du sous-ensemble à partir de la collection commandes.
"""
from collections import defaultdict

from pymongo import ASCENDING

from .base import Modele, convertir_dates


SANS_SUBSET = {"commandes_recentes": 0, "nb_commandes": 0}


class ModeleHybrid(Modele):
    nom = "hybrid"
    collections = ("clients", "commandes")

    def __init__(self, db, taille_subset: int = 5):
        super().__init__(db)
        if not isinstance(taille_subset, int) or isinstance(taille_subset, bool) or taille_subset < 1:
            raise ValueError("taille_subset doit être un entier strictement positif")
        self.taille_subset = taille_subset
        self.clients = db["clients"]
        self.commandes = db["commandes"]

    @staticmethod
    def _embarquer(commande):
        """Copie d'une commande, sans identifiant du client parent."""
        doc = dict(commande)
        doc.pop("client_id", None)
        return doc

    @staticmethod
    def _restaurer(commandes, client_id):
        """Restitue les commandes au format du contrat commun."""
        return [dict(c, client_id=client_id) for c in commandes]

    # --- mise en place -------------------------------------------------------
    def charger(self, clients, commandes, taille_lot: int = 1000):
        if taille_lot < 1:
            raise ValueError("taille_lot doit être strictement positive")
        self.clients.drop()
        self.commandes.drop()

        # Ne conserve en mémoire que K commandes par client, en plus du lot.
        recentes = defaultdict(list)
        compteurs = defaultdict(int)
        lot = []
        for c in commandes:
            doc = convertir_dates(dict(c))
            cid = doc["client_id"]
            compteurs[cid] += 1
            subset = recentes[cid]
            subset.append(self._embarquer(doc))
            subset.sort(key=lambda x: x["_id"])
            if len(subset) > self.taille_subset:
                subset.pop(0)

            lot.append(doc)
            if len(lot) >= taille_lot:
                self.commandes.insert_many(lot, ordered=False)
                lot = []
        if lot:
            self.commandes.insert_many(lot, ordered=False)

        lot = []
        for cl in clients:
            doc = convertir_dates(dict(cl))
            cid = doc["_id"]
            doc["nb_commandes"] = compteurs.get(cid, 0)
            doc["commandes_recentes"] = recentes.get(cid, [])
            lot.append(doc)
            if len(lot) >= taille_lot:
                self.clients.insert_many(lot, ordered=False)
                lot = []
        if lot:
            self.clients.insert_many(lot, ordered=False)
        self.creer_index()

    def creer_index(self):
        # Même index que le referencing pour l'historique complet et les tris.
        # Les accès au subset utilisent l'index _id du client (automatique).
        self.commandes.create_index([("client_id", ASCENDING), ("_id", ASCENDING)])

    # --- lectures ------------------------------------------------------------
    def lire_client(self, client_id):
        self.nb_requetes += 1
        return self.clients.find_one({"_id": client_id}, SANS_SUBSET)

    def lire_commandes_client(self, client_id):
        """Historique complet : accès direct à la collection de référence."""
        self.nb_requetes += 1
        return list(self.commandes.find({"client_id": client_id}).sort("_id", ASCENDING))

    def lire_commande(self, commande_id):
        self.nb_requetes += 1
        return self.commandes.find_one({"_id": commande_id})

    def lire_client_avec_commandes(self, client_id):
        """Fiche complète : 1 appel si le subset contient tout, sinon 2.

        Le résultat contient toujours TOUTES les commandes, pas seulement K.
        """
        self.nb_requetes += 1
        doc = self.clients.find_one({"_id": client_id})
        if doc is None:
            return None
        recentes = doc.pop("commandes_recentes")
        nb = doc.pop("nb_commandes")
        if nb <= self.taille_subset and len(recentes) == nb:
            doc["commandes"] = self._restaurer(recentes, client_id)
        else:
            doc["commandes"] = self.lire_commandes_client(client_id)
        return doc

    def lire_commandes_recentes(self, client_id):
        """Extension du contrat : au plus K commandes, triées par _id."""
        self.nb_requetes += 1
        doc = self.clients.find_one({"_id": client_id}, {"commandes_recentes": 1})
        if doc is None:
            return []
        return self._restaurer(doc["commandes_recentes"], client_id)

    # --- écritures -----------------------------------------------------------
    def modifier_commande(self, commande_id, nouveau_statut):
        """Met à jour la source de vérité, puis la copie si elle existe.

        Renvoie 1 si le statut a effectivement changé, sinon 0, comme les
        deux autres modèles. Aucun index supplémentaire sur le subset.
        """
        self.nb_requetes += 1
        ancienne = self.commandes.find_one_and_update(
            {"_id": commande_id, "statut": {"$ne": nouveau_statut}},
            {"$set": {"statut": nouveau_statut}},
            projection={"client_id": 1},
        )
        if ancienne is None:
            return 0
        self.nb_requetes += 1
        self.clients.update_one(
            {"_id": ancienne["client_id"], "commandes_recentes._id": commande_id},
            {"$set": {"commandes_recentes.$.statut": nouveau_statut}},
        )
        return 1

    def modifier_client(self, client_id, nouvelle_ville):
        self.nb_requetes += 1
        r = self.clients.update_one({"_id": client_id}, {"$set": {"ville": nouvelle_ville}})
        return r.modified_count

    def ajouter_commande(self, client_id, commande):
        """Insère l'historique, incrémente le compteur et borne le subset.

        Le contrôle d'existence empêche de créer une commande orpheline.
        Un _id déjà utilisé est refusé par la collection commandes.
        Les deux écritures sont distinctes : voir les limites du module.
        """
        self.nb_requetes += 1
        if self.clients.find_one({"_id": client_id}, {"_id": 1}) is None:
            return 0

        doc = convertir_dates(dict(commande))
        doc["client_id"] = client_id
        self.nb_requetes += 1
        self.commandes.insert_one(doc)

        # MongoDB trie le tableau puis conserve uniquement ses K derniers
        # éléments. Le compteur et le tableau sont modifiés atomiquement
        # à l'intérieur du document client (mais pas avec l'insertion).
        self.nb_requetes += 1
        r = self.clients.update_one(
            {"_id": client_id},
            {
                "$inc": {"nb_commandes": 1},
                "$push": {"commandes_recentes": {
                    "$each": [self._embarquer(doc)],
                    "$sort": {"_id": 1},
                    "$slice": -self.taille_subset,
                }},
            },
        )
        if r.matched_count != 1:
            raise RuntimeError("Client disparu après insertion ; vérifier la cohérence du subset")
        return 1


# Alias français facultatif ; le registre utilise ModeleHybrid.
ModeleHybride = ModeleHybrid
