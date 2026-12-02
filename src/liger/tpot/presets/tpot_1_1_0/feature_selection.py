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
)
from liger.tpot.specs import feature_selection as specs


RFE = specs.RFESpec(
    step=searched_f((1.0e-4, 1.0)),
)

SELECT_FROM_MODEL = specs.SelectFromModelSpec(
    threshold=searched_f((1.0e-4, 1.0), log=True),
)

SELECT_FWE = specs.SelectFweSpec(
    alpha=searched_f((1.0e-4, 0.05), log=True),
)

SELECT_PERCENTILE = specs.SelectPercentileSpec(
    percentile=searched_f((1.0, 100.0)),
)

VARIANCE_THRESHOLD = specs.VarianceThresholdSpec(
    threshold=searched_f((1.0e-4, 0.2), log=True),
)
