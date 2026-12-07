from .base import FakeModel, Model
from .embedding import EmbeddingModel
from .referencing import ReferencingModel

MODELS = {
    "embedding": EmbeddingModel,
    "referencing": ReferencingModel,
    "fake": FakeModel,
}
