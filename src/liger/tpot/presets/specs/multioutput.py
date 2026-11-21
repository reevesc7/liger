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


from dataclasses import dataclass
from sklearn.multioutput import (
    MultiOutputRegressor,
)
from liger.tpot.presets import N_JOBS
from ._spec import Spec
from .typing import IExtract


@dataclass(frozen=True, kw_only=True)
class MultiOutputRegressorSpec(Spec):
    estimator_cls = MultiOutputRegressor

    n_jobs: IExtract = N_JOBS
