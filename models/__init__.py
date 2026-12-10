from .base import FakeModel, Model
from .embedding import EmbeddingModel
from .hybrid import HybridModel
from .referencing import ReferencingModel

MODELS = {
    "embedding": EmbeddingModel,
    "referencing": ReferencingModel,
    "hybrid": HybridModel,
    "fake": FakeModel,
}
