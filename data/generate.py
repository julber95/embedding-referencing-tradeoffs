"""Générateur de données clients / commandes pour le projet embedding vs referencing.

Usage :
    python data/generate.py --n-clients 100000 --cardinalite 5   --seed 42
    python data/generate.py --n-clients 10000  --cardinalite 50  --seed 42
    python data/generate.py --n-clients 1000   --cardinalite 500 --seed 42

Avec ces réglages, chaque jeu contient environ 500 000 commandes (~380 Mo de JSONL) :
seule la répartition des commandes entre clients change d'un jeu à l'autre.

Sortie (JSON Lines, une ligne = un document) :
    data/out/card<C>/clients.jsonl
    data/out/card<C>/commandes.jsonl
    data/out/card<C>/meta.json      (paramètres + statistiques)

Les données sont identiques pour une même seed : les deux modèles chargent exactement
les mêmes fichiers.
"""
import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from faker import Faker

STATUTS = ["en_attente", "payee", "expediee", "livree", "annulee"]
N_PRODUITS = 200
DATE_DEBUT = datetime(2022, 1, 1)
DATE_FIN = datetime(2026, 11, 30)


def generer_produits(rng: random.Random, fake: Faker):
    produits = []
    for i in range(1, N_PRODUITS + 1):
        produits.append({
            "produit_id": i,
            "nom": fake.unique.catch_phrase()[:40],
            "prix": round(rng.uniform(2, 300), 2),
        })
    return produits


def date_aleatoire(rng: random.Random, debut: datetime, fin: datetime) -> datetime:
    secondes = int((fin - debut).total_seconds())
    return debut + timedelta(seconds=rng.randint(0, secondes))


def generer(n_clients: int, cardinalite: int, seed: int = 42):
    """Renvoie (clients, commandes). Le nombre de commandes par client suit une loi
    uniforme sur [1, 2*cardinalite - 1] : moyenne = cardinalite."""
    rng = random.Random(seed)
    fake = Faker("fr_FR")
    fake.seed_instance(seed)
    produits = generer_produits(rng, fake)

    clients, commandes = [], []
    commande_id = 1
    for client_id in range(1, n_clients + 1):
        inscription = date_aleatoire(rng, DATE_DEBUT, DATE_FIN - timedelta(days=30))
        clients.append({
            "_id": client_id,
            "nom": fake.name(),
            "email": fake.email(),
            "ville": fake.city(),
            "date_inscription": inscription.isoformat(),
        })
        nb = rng.randint(1, 2 * cardinalite - 1)
        dates = sorted(date_aleatoire(rng, inscription, DATE_FIN) for _ in range(nb))
        for d in dates:
            articles = []
            for p in rng.sample(produits, rng.randint(2, 10)):
                articles.append({
                    "produit_id": p["produit_id"],
                    "nom": p["nom"],
                    "quantite": rng.randint(1, 5),
                    "prix_unitaire": p["prix"],
                })
            commandes.append({
                "_id": commande_id,
                "client_id": client_id,
                "date": d.isoformat(),
                "statut": rng.choice(STATUTS),
                "montant": round(sum(a["quantite"] * a["prix_unitaire"] for a in articles), 2),
                "articles": articles,
            })
            commande_id += 1
    return clients, commandes


def ecrire_jsonl(chemin: Path, docs):
    with chemin.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--n-clients", type=int, default=100_000)
    p.add_argument("--cardinalite", type=int, default=5,
                   help="nombre moyen de commandes par client (5, 50 ou 500 dans le protocole)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=Path(__file__).parent / "out")
    args = p.parse_args()

    clients, commandes = generer(args.n_clients, args.cardinalite, args.seed)
    dossier = args.out / f"card{args.cardinalite}"
    dossier.mkdir(parents=True, exist_ok=True)
    ecrire_jsonl(dossier / "clients.jsonl", clients)
    ecrire_jsonl(dossier / "commandes.jsonl", commandes)

    taille = sum(f.stat().st_size for f in dossier.glob("*.jsonl"))
    par_client = {}
    for c in commandes:
        par_client[c["client_id"]] = par_client.get(c["client_id"], 0) + 1
    meta = {
        "n_clients": args.n_clients,
        "cardinalite_cible": args.cardinalite,
        "seed": args.seed,
        "n_commandes": len(commandes),
        "commandes_par_client_moyenne": round(len(commandes) / len(clients), 2),
        "commandes_par_client_max": max(par_client.values()),
        "taille_jsonl_mo": round(taille / 1e6, 1),
    }
    (dossier / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    if taille > 1.5e9:
        print("Attention : plus de 1,5 Go de données, réduire --n-clients pour tenir en mémoire.")


if __name__ == "__main__":
    main()
