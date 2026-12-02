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
    searched_b,
    searched_c,
    searched_f,
    searched_i,
    N_SAMPLES,
)
from liger.tpot.specs import preprocessing as specs


BINARIZER = specs.BinarizerSpec(
    threshold=searched_f((0.0, 1.0)),
)

K_BINS_DISCRETIZER = specs.KBinsDiscretizerSpec(
    n_bins=searched_i((3, 100)),
    encode="onehot-dense",
    strategy=searched_c(("uniform", "quantile", "kmeans")),
)

MAX_ABS_SCALER = specs.MaxAbsScalerSpec()

MIN_MAX_SCALER = specs.MinMaxScalerSpec()

NORMALIZER = specs.NormalizerSpec(
    norm=searched_c(("l1", "l2", "max")),
)

POLYNOMIAL_FEATURES = specs.PolynomialFeaturesSpec(
    degree=searched_i((2, 3)),
    interaction_only=searched_b(),
)

POWER_TRANSFORMER = specs.PowerTransformerSpec()

QUANTILE_TRANSFORMER = specs.QuantileTransformerSpec(
    n_quantiles=searched_i((10, N_SAMPLES)),
    output_distribution=searched_c(("uniform", "normal")),
)

ROBUST_SCALER = specs.RobustScalerSpec(
    quantile_range=(searched_f((0.001, 0.3)), searched_f((0.7, 0.999))),
)

STANDARD_SCALER = specs.StandarScalerSpec()
