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


from functools import singledispatch, wraps
import inspect
from typing import Callable

from sklearn import (
    cross_decomposition,
    ensemble,
    kernel_ridge,
    linear_model,
    multioutput,
    pipeline,
)
from sklearn.base import BaseEstimator
from tpot import GraphPipeline
from tpot.objectives import complexity


LinearEst = (cross_decomposition.PLSRegression
    | linear_model.BayesianRidge)
WrapperEst = (ensemble.AdaBoostClassifier
    | ensemble.AdaBoostRegressor
    | ensemble.BaggingClassifier
    | ensemble.BaggingRegressor
    | multioutput.MultiOutputClassifier
    | multioutput.MultiOutputRegressor)


def scorer_no_X_y_dispatch[_T](func: Callable[..., _T]):
    dispatcher = singledispatch(func)
    @wraps(dispatcher)
    def wrapper(arg, _X = None, _y = None, /, *_, **__):
        return dispatcher(arg)
    setattr(wrapper, "__signature__", inspect.signature(wrapper, follow_wrapped=False))
    return wrapper


def _is_unaccounted_for(est: BaseEstimator) -> bool:
    return (
        (complexity.is_classifier(est) or complexity.is_regressor(est))
        and type(est) not in complexity.complexity_objective_per_estimator
    )


@scorer_no_X_y_dispatch
def score_complexity(est: BaseEstimator) -> int:
    if _is_unaccounted_for(est):
        assert hasattr(score_complexity, "__qualname__")
        raise TypeError(f"No {score_complexity.__qualname__!r} logic registered for "
            f"type '{type(est).__module__}.{type(est).__name__}'. "
            f"Type can be registered with\n'@{score_complexity.__qualname__}"
            f".register\ndef _(est: {type(est).__name__}) -> int: ...'")
    return int(complexity.calculate_model_complexity(est))


@score_complexity.register
def _(est: LinearEst) -> int:
    return int(complexity._count_nonzero_coefficients_and_intercept(est))


@score_complexity.register
def _(est: WrapperEst) -> int:
    return sum(score_complexity(estimator) for estimator in est.estimators_)


@score_complexity.register
def _(est: kernel_ridge.KernelRidge) -> int:
    return est.dual_coef_.size


@score_complexity.register
def _(est: pipeline.FeatureUnion) -> int:
    return sum(score_complexity(estimator) for _, estimator in est.transformer_list)


@score_complexity.register
def _(est: pipeline.Pipeline) -> int:
    return sum(score_complexity(estimator) for _, estimator in est.steps)


@score_complexity.register
def _(est: GraphPipeline) -> int:
    return sum(score_complexity(node["instance"]) for node in est.graph.nodes.values())
