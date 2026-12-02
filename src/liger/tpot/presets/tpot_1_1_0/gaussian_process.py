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
from sklearn.gaussian_process import kernels
from liger.tpot.spaces import (
    Composed,
    Derived,
    searched_f,
    N_FEATURES,
)
from liger.tpot.specs import gaussian_process as specs


@dataclass(frozen=True)
class GaussRBFKernel:
    n_features: Derived | int = N_FEATURES

    def __call__(self, length_scale_lo: float, length_scale_hi: float) -> kernels.RBF:
        if not isinstance(self.n_features, int):
            raise TypeError(f"'n_features' was not resolved: {self.n_features}")
        return kernels.RBF(
            length_scale = [1.0] * self.n_features, # type: ignore
            length_scale_bounds=[(length_scale_lo, length_scale_hi)] * self.n_features,
        )


GAUSSIAN_PROCESS_CLASSIFIER = specs.GaussianProcessClassifierSpec(
    kernel=Composed({
        "length_scale_lo": searched_f((1.0e-10, 1.0e-3), log=True),
        "length_scale_hi": searched_f((1.0, 1.0e5), log=True),
    }, GaussRBFKernel()),
    optimizer="fmin_l_bfgs_b",
    n_restarts_optimizer=10,
    copy_X_train=True,
)

GAUSSIAN_PROCESS_REGRESSOR = specs.GaussianProcessRegressorSpec(
    kernel=Composed({
        "length_scale_lo": searched_f((1.0e-10, 1.0e-3), log=True),
        "length_scale_hi": searched_f((1.0, 1.0e5), log=True),
    }, GaussRBFKernel()),
    alpha=searched_f((1.0e-10, 1.0), log=True),
    optimizer="fmin_l_bfgs_b",
    n_restarts_optimizer=10,
    normalize_y=True,
    copy_X_train=True,
)
