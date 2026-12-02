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
from liger.tpot.specs import neighbors as specs


K_NEIGHBORS_CLASSIFIER = specs.KNeighborsClassifierSpec(
    n_neighbors=searched_i((1, Derived(lambda p: min(100, p["n_samples"]))), log=True),
    weights=searched_c(("uniform", "distance")),
    p=searched_i((1, 3)),
)

K_NEIGHBORS_REGRESSOR = specs.KNeighborsRegressorSpec(
    n_neighbors=searched_i((1, Derived(lambda p: min(100, p["n_samples"])))),
    weights=searched_c(("uniform", "distance")),
    p=searched_i((1, 3)),
)
