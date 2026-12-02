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
    searched_f,
    searched_i,
    N_FEATURES,
)
from liger.tpot.specs import decomposition as specs


FAST_ICA = specs.FastICASpec(
    n_components=searched_i((1, N_FEATURES)),
    algorithm=searched_c(("parallel", "deflation")),
)

PCA = specs.PCASpec(
    n_components=searched_f((0.5, 0.999)),
)

TRUNCATED_SVD = specs.TruncatedSVDSpec(
    n_components=searched_i((1, Derived(lambda c: min(200, c["n_features"])))),
    algorithm=searched_c(("arpack", "randomized")),
    n_iter=searched_i((2, 8)),
    n_oversamples=searched_i((1, 30)),
)
