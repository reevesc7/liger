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


from cfgspec import Derived, searched_c, searched_i
import numpy as np

from liger.tpot.specs import cluster as specs


FEATURE_AGGLOMERATION = specs.FeatureAgglomerationSpec(
    n_clusters=searched_i(2, Derived(lambda X, **_: max(3, X.shape[1] // 2))),
    metric=searched_c("l1", "l2", "cosine"),
    linkage=searched_c("ward", "complete", "average"),
    pooling_func=searched_c(np.mean, np.median),
)
