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


from types import MappingProxyType
from liger.tpot.spaces import (
    composers,
    Composed,
    Derived,
    searched_b,
    searched_c,
    searched_f,
    searched_i,
)
from liger.tpot.specs import ensemble as specs


ADA_BOOST_CLASSIFIER = specs.AdaBoostClassifierSpec(
    n_estimators=searched_i((50, 500)),
    learning_rate=searched_f((0.1, 2.0), log=True),
)

ADA_BOOST_REGRESSOR = specs.AdaBoostRegressorSpec(
    n_estimators=searched_i((50, 500)),
    learning_rate=searched_f((1.0e-3, 2.0), log=True),
    loss=searched_c(("linear", "square", "exponential")),
)

BAGGING_CLASSIFIER = specs.BaggingClassifierSpec(
    n_estimators=searched_i((3, 100)),
    max_samples=searched_f((0.1, 1.0)),
    max_features=searched_f((0.1, 1.0)),
    bootstrap=searched_b(),
    bootstrap_features=searched_b(),
    oob_score=searched_b(),
)

BAGGING_REGRESSOR = specs.BaggingRegressorSpec(
    n_estimators=searched_i((3, 100)),
    max_samples=searched_f((0.1, 1.0)),
    max_features=searched_f((0.1, 1.0)),
    bootstrap=searched_b(),
    bootstrap_features=searched_b(),
    oob_score=searched_b(),
)

EXTRA_TREES_CLASSIFIER = specs.ExtraTreesClassifierSpec(
    n_estimators=100,
    criterion=searched_c(("gini", "entropy")),
    min_samples_split=searched_i((2, 20)),
    min_samples_leaf=searched_i((1, 20)),
    max_features=searched_f((0.01, 1.00)),
    bootstrap=searched_b(),
    class_weight=searched_c(('balanced', None)),
)

EXTRA_TREES_REGRESSOR = specs.ExtraTreesRegressorSpec(
    n_estimators=100,
    criterion=searched_c((
        "friedman_mse",
        "poisson",
        "absolute_error",
        "squared_error",
    )),
    max_features=searched_f((0.05, 1.0)),
    min_samples_split=searched_i((2, 21)),
    min_samples_leaf=searched_i((1, 21)),
    bootstrap=searched_b(),
)

GRADIENT_BOOSTING_CLASSIFIER = specs.GradientBoostingClassifierSpec(
    loss=Derived(lambda c: searched_c((
        "log_loss",
        "exponential",
    )) if c["n_classes"] == 2 else "log_loss"),
    learning_rate=searched_f((1.0e-3, 1.0), log=True),
    subsample=searched_f((0.1, 1.0)),
    min_samples_split=searched_i((2, 20)),
    min_samples_leaf=searched_i((1, 200)),
    max_depth=None,
    max_features=searched_f((0.01, 1.0)),
    max_leaf_nodes=searched_i((3, 2047)),
    validation_fraction=Composed(MappingProxyType({
        "searched": searched_f((0.01, 0.4)),
        "active": searched_b(),
    }), composers.SearchedOrValue(None)),
    n_iter_no_change=Composed(MappingProxyType({
        "searched": searched_i((1, 20)),
        "active": searched_b(weights=(2.0, 1.0)),
    }), composers.SearchedOrValue(None)),
    tol=1.0e-4,
)

GRADIENT_BOOSTING_REGRESSOR = specs.GradientBoostingRegressorSpec(
    loss=searched_c(("log_loss", "exponential")),
    learning_rate=searched_f((1.0e-3, 1.0), log=True),
    subsample=searched_f((0.1, 1.0)),
    min_samples_split=searched_i((2, 20)),
    min_samples_leaf=searched_i((1, 200)),
    max_depth=None,
    max_features=searched_f((0.01, 1.0)),
    max_leaf_nodes=searched_i((3, 2047)),
    validation_fraction=Composed(MappingProxyType({
        "searched": searched_f((0.01, 0.4)),
        "active": searched_b(),
    }), composers.SearchedOrValue(None)),
    n_iter_no_change=Composed(MappingProxyType({
        "searched": searched_i((1, 20)),
        "active": searched_b(weights=(2.0, 1.0)),
    }), composers.SearchedOrValue(None)),
    tol=1.0e-4,
)

HIST_GRADIENT_BOOSTING_CLASSIFIER = specs.HistGradientBoostingClassifierSpec(
    loss=searched_c(("log_loss", "exponential")),
    learning_rate=searched_f((1.0e-3, 1.0), log=True),
    max_leaf_nodes=searched_i((3, 2047)),
    max_depth=None,
    min_samples_leaf=searched_i((1, 200)),
    l2_regularization=searched_f((1.0e-10, 1.0), log=True),
    max_features=searched_f((0.1, 1.0)),
    early_stopping=searched_b(weights=(2.0, 1.0)),
    validation_fraction=Composed(MappingProxyType({
        "searched": searched_f((0.01, 0.4)),
        "active": searched_b(),
    }), composers.SearchedOrValue(None)),
    n_iter_no_change=searched_i((1, 20)),
    tol=1.0e-4,
)

HIST_GRADIENT_BOOSTING_REGRESSOR = specs.HistGradientBoostingRegressorSpec(
    loss=searched_c(("log_loss", "exponential")),
    learning_rate=searched_f((1.0e-3, 1.0), log=True),
    max_leaf_nodes=searched_i((3, 2047)),
    max_depth=None,
    min_samples_leaf=searched_i((1, 200)),
    l2_regularization=searched_f((1.0e-10, 1.0), log=True),
    max_features=searched_f((0.1, 1.0)),
    early_stopping=searched_b(weights=(2.0, 1.0)),
    validation_fraction=Composed(MappingProxyType({
        "searched": searched_f((0.01, 0.4)),
        "active": searched_b(),
    }), composers.SearchedOrValue(None)),
    n_iter_no_change=searched_i((1, 20)),
    tol=1.0e-4,
)

RANDOM_FOREST_CLASSIFIER = specs.RandomForestClassifierSpec(
    n_estimators=128,
    criterion=searched_c(("gini", "entropy")),
    min_samples_split=searched_i((2, 20)),
    min_samples_leaf=searched_i((1, 20)),
    max_features=searched_f((0.01,1.0), log=True),
    bootstrap=searched_b(),
    class_weight=searched_c(("balanced", None)),
)

RANDOM_FOREST_REGRESSOR = specs.RandomForestRegressorSpec(
    n_estimators=100,
    criterion=searched_c((
        "friedman_mse",
        "poisson",
        "absolute_error",
        "squared_error",
    )),
    min_samples_split=searched_i((2, 21)),
    min_samples_leaf=searched_i((1, 21)),
    max_features=searched_f((0.05, 1.0)),
    bootstrap=searched_b(),
)
