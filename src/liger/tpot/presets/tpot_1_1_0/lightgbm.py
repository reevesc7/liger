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
    searched_c,
    searched_i,
)
from liger.tpot.specs import lightgbm as specs


LGBM_CLASSIFIER = specs.LGBMClassifierSpec(
    boosting_type=searched_c(("gbdt", "dart", "goss")),
    num_leaves=searched_i((2, 256)),
    max_depth=searched_i((1, 10)),
    n_estimators=searched_i((10, 100)),
    class_weight=searched_c((None, "balanced")),
    verbosity=-1,
)

LGBM_REGRESSOR = specs.LGBMRegressorSpec(
    boosting_type=searched_c(("gbdt", "dart", "goss")),
    num_leaves=searched_i((2, 256)),
    max_depth=searched_i((1, 10)),
    n_estimators=searched_i((10, 100)),
    verbosity=-1,
)
