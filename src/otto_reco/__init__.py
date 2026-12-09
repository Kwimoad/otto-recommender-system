"""OTTO – recommandation multi-objectifs par co-visitation + re-ranking."""

from .covisitation import covisitation, popular_items
from .data import find_file, load_train, make_eval_split
from .metrics import evaluate, recall_at
from .rerank import predict

__all__ = [
    "covisitation", "popular_items", "find_file", "load_train",
    "make_eval_split", "evaluate", "recall_at", "predict",
]
__version__ = "1.0.0"
