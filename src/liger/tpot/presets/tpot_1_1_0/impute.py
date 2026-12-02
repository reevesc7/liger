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


from sklearn import (
    ensemble,
    linear_model,
    neighbors,
)
from liger.tpot.spaces import (
    Derived,
    searched_b,
    searched_c,
    searched_i,
    N_FEATURES,
)
from liger.tpot.specs import impute as specs


ITERATIVE_IMPUTER = specs.IterativeImputerSpec(
    sample_posterior=searched_b(),
    n_nearest_features=searched_i((1, N_FEATURES)),
    initial_strategy=searched_c(("mean", "median", "most_frequent", "constant")),
    imputation_order=searched_c((
        "ascending",
        "descending",
        "roman",
        "arabic",
        "random",
    )),
)

ITERATIVE_IMPUTER_WRAPPING = ITERATIVE_IMPUTER.replace(
    estimator=searched_c((
        ensemble.RandomForestRegressor(),
        linear_model.BayesianRidge(),
        linear_model.Ridge(),
        neighbors.KNeighborsRegressor(),
    )),
)

KNN_IMPUTER = specs.KNNImputerSpec(
    n_neighbors=searched_i((1, Derived(lambda c: max(c["n_samples"], 100)))),
    weights=searched_c(("uniform", "distance"))
)

SIMPLE_IMPUTER = specs.SimpleImputerSpec(
    strategy=searched_c(("mean", "median", "most_frequent", "constant")),
)
