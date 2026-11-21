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


from liger.tpot.presets import CParam, FParam, IParam, Derived
from liger.tpot.presets.specs import preprocessing as specs


BINARIZER = specs.BinarizerSpec()

MAX_ABS_SCALER = specs.MaxAbsScalerSpec()

MIN_MAX_SCALER = specs.MinMaxScalerSpec()

NORMALIZER = specs.NormalizerSpec(
    norm=CParam(items=("l1", "l2", "max")),
)

POWER_TRANSFORMER = specs.PowerTransformerSpec()

QUANTILE_TRANSFORMER = specs.QuantileTransformerSpec(
    n_quantiles=IParam((10, Derived(lambda c: c["n_samples"]))),
    output_distribution=CParam(("uniform", "normal")),
)

ROBUST_SCALER = specs.RobustScalerSpec(
    q_min=FParam((0.001, 0.3)),
    q_max=FParam((0.7, 0.999)),
)

STANDARD_SCALER = specs.StandarScalerSpec()
