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


import inspect

from cfgspec import CompiledSpec, Derived
from tpot.search_spaces import SearchSpace
from tpot.search_spaces.nodes import EstimatorNode
from tpot.search_spaces.pipelines import WrapperPipeline

from liger.transforms import class_counts


N_CLASSES = Derived(lambda y, **_: class_counts(y))
N_SAMPLES = Derived(lambda X, cv, **_: X.shape[0] * (cv - 1) // cv)
N_FEATURES = Derived(lambda X, **_: X.shape[1])
N_JOBS = Derived(lambda n_jobs, **_: n_jobs)
RANDOM_STATE = Derived(lambda random_state, **_: random_state)


def estimator(compiled: CompiledSpec) -> EstimatorNode:
    est_param = inspect.signature(compiled.target).parameters.get("estimator")
    if (
        est_param is not None
        and est_param.default is inspect.Parameter.empty
        and "estimator" not in compiled.space.keys()
    ):
        raise TypeError(f"{compiled.target!r} may only wrap an "
            f"estimator so cannot be {EstimatorNode.__name__!r}")
    return EstimatorNode(compiled.target, compiled.space, compiled.parser)


def wrapper(
    compiled: CompiledSpec,
    inner_space: SearchSpace,
) -> WrapperPipeline:
    if "estimator" not in inspect.signature(compiled.target).parameters:
        raise TypeError(f"{compiled.target!r} cannot wrap an estimator")
    if compiled.space.get("estimator") is not None:
        raise ValueError("An estimator was passed explicitly to "
            f"{compiled.target!r}, so it cannot wrap another")
    return WrapperPipeline(
        compiled.target, # type: ignore
        compiled.space,
        inner_space,
        compiled.parser,
    )
