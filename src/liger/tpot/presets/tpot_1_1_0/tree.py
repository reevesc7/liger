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


from liger.tpot.spaces import (
    Derived,
    searched_c,
    searched_i,
)
from liger.tpot.specs import tree as specs


DECISION_TREE_CLASSIFIER = specs.DecisionTreeClassifierSpec(
    criterion=searched_c(("gini", "entropy")),
    max_depth=searched_i((1, Derived(lambda c: min(20, 2 * c["n_features"])))),
    min_samples_split=searched_i((2, 20)),
    min_samples_leaf=searched_i((1, 20)),
    min_weight_fraction_leaf=0.0,
    max_features=searched_c((None, "sqrt", "log2")),
    class_weight=searched_c((None, "balanced")),
)

DECISION_TREE_REGRESSOR = specs.DecisionTreeRegressorSpec(
    criterion=searched_c((
        "friedman_mse",
        "poisson",
        "absolute_error",
        "squared_error",
    )),
    min_samples_split=searched_i((2, 21)),
    min_samples_leaf=searched_i((1, 21)),
)
