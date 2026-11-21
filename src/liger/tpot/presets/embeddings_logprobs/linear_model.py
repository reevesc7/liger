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


from liger.tpot.presets._params import FParam
from liger.tpot.presets.specs import linear_model as specs


LASSO = specs.LassoSpec(
    alpha=FParam(bounds=(1.0e-4, 1.0), log=True),
    fit_intercept=True,
    tol=0.0001,
)

LASSO_LARS = specs.LassoLarsSpec(
    alpha=FParam(bounds=(1.0e-4, 1.0), log=True),
    eps=FParam(bounds=(1.0e-5, 1.0e-1), log=True),
)
