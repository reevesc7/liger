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
    searched_f,
    searched_i,
)
from liger.tpot.specs import tpot_builtin_modules as specs


ADD_TRANSFORMER = specs.AddTransformerSpec()

COLUMN_ONE_HOT_ENCODER = specs.ColumnOneHotEncoderSpec()

COLUMN_ORDINAL_ENCODER = specs.ColumnOrdinalEncoderSpec()

EQ_TRANSFORMER = specs.EQTransformerSpec()

GE_TRANSFORMER = specs.GETransformerSpec()

GT_TRANSFORMTR = specs.GTTransformerSpec()

LE_TRANSFORMER = specs.LETransformerSpec()

LT_TRANSFORMTR = specs.LTTransformerSpec()

MIN_TRANSFORMER = specs.MinTransformerSpec()

MAX_TRANSFORMTR = specs.MaxTransformerSpec()

MUL_NEG_1_TRANSFORMER = specs.mul_neg_1_TransformerSpec()

MUL_TRANSFORMER = specs.MulTransformerSpec()

NE_TRANSFORMER = specs.NETransformerSpec()

N_TRANSFORMER = specs.NTransformerSpec(
    n=searched_f((-1.0e2, 1.0e2)),
)

ONE_TRANSFORMER = specs.OneTransformerSpec()

PASSTHROUGH = specs.PassthroughSpec()

PASS_K_BINS_DISCRETIZER = specs.PassKBinsDiscretizerSpec(
    n_bins=searched_i((3, 100)),
    encode="onehot-dense",
    strategy=searched_c(("uniform", "quantile", "kmeans")),
)

SAFE_RECIPROCAL_TRANSFORMER = specs.SafeReciprocalTransformerSpec()

SKIP_TRANSFORMER = specs.SkipTransformerSpec()

ZERO_COUNT = specs.ZeroCountSpec()

ZERO_TRANSFORMER = specs.ZeroTransformerSpec()

DOMINANT_ENCODER = specs.DominantEncoderSpec()

HETEROSIS_ENCODER = specs.HeterosisEncoderSpec()

OVER_DOMINANCE_ENCODER = specs.OverDominanceEncoderSpec()

RECESSIVE_ENCODER = specs.RecessiveEncoderSpec()

UNDER_DOMINANCE_ENCODER = specs.UnderDominanceEncoderSpec()
