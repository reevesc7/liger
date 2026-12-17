# liger - Helper functions for the Likert General Regressor project
# Copyright (C) 2024  Chris Reeves
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.


from cfgspec import Derived, searched_c, searched_f, searched_i
import numpy as np
from numpy.typing import ArrayLike

from liger.tpot.specs import ensemble as specs


def mean_mse(y: ArrayLike, **_) -> float:
    y = np.asarray(y)
    means = y.mean(axis=0)
    return np.mean((y - means) ** 2)


BAGGING_REGRESSOR = specs.BaggingRegressorSpec(
    n_estimators=searched_i(3, 100),
    max_samples=searched_f(0.1, 1.0),
    max_features=searched_f(0.1, 1.0),
    bootstrap=searched_c(True, False),
    bootstrap_features=searched_c(True, False),
)

BAGGING_REGRESSOR_MORE_SAMPLES = BAGGING_REGRESSOR.replace(
    max_samples=searched_f(0.2, 1.0),
)

BAGGING_REGRESSOR_LESS_ESTIMATORS = BAGGING_REGRESSOR.replace(
    n_estimators=searched_i(3, 30),
)

HIST_GRADIENT_BOOSTING_REGRESSOR = specs.HistGradientBoostingRegressorSpec(
    learning_rate=searched_f(1e-2, 0.5, log=True),
    max_iter=400,
    min_samples_leaf=searched_i(5, 100, log=True),
    max_leaf_nodes=searched_i(4, 64, log=True),
    max_features=searched_f(0.05, 0.8),
    validation_fraction=searched_f(0.1, 0.3),
    n_iter_no_change=searched_i(5, 30),
    tol=Derived(lambda **c: 1e-4 * mean_mse(**c)),
)
