"""Bivariate and trivariate copula families."""
from .base import Copula
from .independence import IndependenceCopula
from .frechet import ComonotonicCopula, CountermonotonicCopula
from .clayton import ClaytonCopula
from .frank import FrankCopula
from .gumbel import GumbelCopula
from .gaussian import GaussianCopula
from .empirical import EmpiricalCopula, EmpiricalBetaCopula
