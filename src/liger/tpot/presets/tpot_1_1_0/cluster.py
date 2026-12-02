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
from liger.tpot.specs import cluster as specs


FAST_ICA = specs.FeatureAgglomerationSpec(
    n_clusters=searched_i((2, Derived(lambda c: min(c["n_features"], 400)))),
    metric=searched_c(("euclidean", "l1", "l2", "manhattan", "cosine")),
    linkage=searched_c(("ward", "complete", "average")),
    pooling_func=searched_c(("mean", "median", "max"))
)
