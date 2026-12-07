from .base import FauxModele, Modele
from .embedding import ModeleEmbedding
from .referencing import ModeleReferencing

MODELES = {
    "embedding": ModeleEmbedding,
    "referencing": ModeleReferencing,
    "faux": FauxModele,
}
