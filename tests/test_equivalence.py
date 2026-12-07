"""Le sujet exige que les modèles représentent les mêmes informations et permettent
les mêmes opérations. Ces tests le vérifient sur 100 identifiants tirés au hasard,
avant ET après une série d'écritures identiques.

    pytest tests/                                         # base simulée (mongomock)
    MONGO_URI=mongodb://localhost:27017 pytest tests/     # vrai MongoDB (Docker)
"""
import os
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from generate import generer  # noqa: E402
from models import FauxModele, ModeleEmbedding, ModeleReferencing  # noqa: E402

N_CLIENTS, CARDINALITE, N_TIRAGES = 300, 5, 100


def ouvrir_client():
    uri = os.environ.get("MONGO_URI")
    if uri:
        from pymongo import MongoClient
        return MongoClient(uri), True
    import mongomock
    return mongomock.MongoClient(), False


@pytest.fixture(scope="module")
def modeles():
    clients, commandes = generer(N_CLIENTS, CARDINALITE, seed=42)
    mc, reel = ouvrir_client()
    emb = ModeleEmbedding(mc["test_nosql_embedding"])
    ref = ModeleReferencing(mc["test_nosql_referencing"])
    emb.charger(clients, commandes)
    ref.charger(clients, commandes)
    yield emb, ref, clients, commandes, reel
    if reel:
        mc.drop_database("test_nosql_embedding")
        mc.drop_database("test_nosql_referencing")


def comparer_lectures(emb, ref, clients, commandes, rng):
    for cid in rng.sample([c["_id"] for c in clients], N_TIRAGES):
        assert emb.lire_client(cid) == ref.lire_client(cid)
        assert emb.lire_commandes_client(cid) == ref.lire_commandes_client(cid)
        assert emb.lire_client_avec_commandes(cid) == ref.lire_client_avec_commandes(cid)
    for oid in rng.sample([c["_id"] for c in commandes], N_TIRAGES):
        a, b = emb.lire_commande(oid), ref.lire_commande(oid)
        assert a is not None and a == b


def test_meme_nombre_de_documents(modeles):
    emb, ref, clients, commandes, _ = modeles
    assert emb.clients.count_documents({}) == len(clients)
    assert ref.clients.count_documents({}) == len(clients)
    assert ref.commandes.count_documents({}) == len(commandes)
    n_embarquees = sum(len(d["commandes"]) for d in emb.clients.find({}, {"commandes._id": 1}))
    assert n_embarquees == len(commandes)


def test_lectures_identiques(modeles):
    emb, ref, clients, commandes, _ = modeles
    comparer_lectures(emb, ref, clients, commandes, random.Random(1))


def test_ecritures_identiques(modeles):
    emb, ref, clients, commandes, _ = modeles
    rng = random.Random(2)
    ids_clients = [c["_id"] for c in clients]
    ids_commandes = [c["_id"] for c in commandes]
    prochain_id = max(ids_commandes) + 1
    for _ in range(N_TIRAGES):
        oid, statut = rng.choice(ids_commandes), rng.choice(["payee", "livree", "annulee"])
        assert emb.modifier_commande(oid, statut) == ref.modifier_commande(oid, statut)
        cid, ville = rng.choice(ids_clients), f"Ville-{rng.randint(1, 10**6)}"
        assert emb.modifier_client(cid, ville) == ref.modifier_client(cid, ville) == 1
        nouvelle = {"_id": prochain_id, "date": "2026-12-07T10:00:00", "statut": "en_attente",
                    "montant": 10.0, "articles": []}
        emb.ajouter_commande(cid, dict(nouvelle))
        ref.ajouter_commande(cid, dict(nouvelle))
        assert emb.lire_commande(prochain_id) == ref.lire_commande(prochain_id)
        prochain_id += 1
    # Après les écritures, les deux modèles doivent toujours renvoyer la même chose.
    comparer_lectures(emb, ref, clients, commandes, random.Random(3))


def test_nombre_de_requetes(modeles):
    emb, ref, clients, _, _ = modeles
    cid = clients[0]["_id"]
    emb.reinitialiser_compteur(); ref.reinitialiser_compteur()
    emb.lire_client_avec_commandes(cid)
    ref.lire_client_avec_commandes(cid)
    assert (emb.nb_requetes, ref.nb_requetes) == (1, 2)


def test_stats_stockage(modeles):
    emb, ref, _, _, reel = modeles
    if not reel:
        pytest.skip("collStats n'existe pas dans mongomock : lancer avec MONGO_URI")
    for m in (emb, ref):
        s = m.stats_stockage()["total"]
        assert s["size"] > 0 and s["count"] > 0


def test_faux_modele():
    f = FauxModele()
    f.lire_client(1); f.modifier_commande(1, "payee")
    assert f.nb_requetes == 2
