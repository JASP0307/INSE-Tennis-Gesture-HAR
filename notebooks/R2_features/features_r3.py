"""Extractor R2 de 85 variables, validado con el arnés LOSO de R1."""
import numpy as np
from challenge_utils import compute_functionals, FUNCTIONAL_FEATURE_NAMES
from r2_features import features as balances, nombres_features
from r2_fases import fases_energia, NOMBRES_FASES

CONJUNTO = "energia_fases"
NOMBRES = tuple(FUNCTIONAL_FEATURE_NAMES) + nombres_features("energia_relativa") + NOMBRES_FASES


def features(X):
    """Transforma ventanas (N, 200, 12) a (N, 85) en el orden indicado por NOMBRES."""
    X = np.asarray(X)
    energia = balances(X, "energia_relativa")
    return np.column_stack((compute_functionals(X), energia, fases_energia(X)))
