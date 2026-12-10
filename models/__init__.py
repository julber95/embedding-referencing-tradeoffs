from .base import FauxModele, Modele
from .embedding import ModeleEmbedding
from .referencing import ModeleReferencing
from .hybrid import ModeleHybrid

MODELES = {
    "embedding": ModeleEmbedding,
    "referencing": ModeleReferencing,
    "hybrid": ModeleHybrid,
    "faux": FauxModele,
}
