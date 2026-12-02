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
    searched_f,
    searched_i,
)
from liger.tpot.specs import xgboost as specs


XGB_CLASSIFIER = specs.XGBClassifierSpec(
    n_estimators=100,
    max_depth=searched_i((3, 18)),
    learning_rate=searched_f((1.0e-3, 1), log=True),
    verbosity=0,
    gamma=searched_f((1.0e-4, 20.0), log=True),
    min_child_weight=searched_i((1, 21)),
    subsample=searched_f((0.5, 1.0)),
    reg_alpha=searched_f((1.0e-4, 100.0), log=True),
    reg_lambda=searched_f((1.0e-4, 1.0), log=True),
    nthread=1,
)

XGB_REGRESSOR = specs.XGBRegressorSpec(
    n_estimators=100,
    max_depth=searched_i((3, 18)),
    learning_rate=searched_f((1.0e-3, 1.0), log=True),
    verbosity=0,
    objective="reg:squarederror",
    gamma=searched_f((1.0e-4, 20.0), log=True),
    min_child_weight=searched_i((1, 21)),
    subsample=searched_f((0.5, 1.0)),
    reg_alpha=searched_f((1.0e-4, 100), log=True),
    reg_lambda=searched_f((1.0e-4, 1), log=True),
    nthread=1,
)
