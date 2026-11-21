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


from liger.tpot.presets import Derived
from liger.tpot.presets._params import CParam, IParam
from liger.tpot.presets.specs import neighbors as specs


K_NEIGHBORS_REGRESSOR = specs.KNeighborsRegressorSpec(
    n_neighbors=IParam(bounds=(1, Derived(lambda p: min(100, p["n_samples"])))),
    weights=CParam(items=("uniform", "distance")),
    p=IParam(bounds=(1, 3)),
)
