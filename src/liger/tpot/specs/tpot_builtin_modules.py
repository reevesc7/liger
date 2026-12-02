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


from dataclasses import dataclass
from numpy.typing import ArrayLike
from tpot.builtin_modules import (
    AddTransformer,
    ColumnOneHotEncoder,
    ColumnOrdinalEncoder,
    EQTransformer,
    GETransformer,
    GTTransformer,
    LETransformer,
    LTTransformer,
    MaxTransformer,
    MinTransformer,
    mul_neg_1_Transformer,
    MulTransformer,
    NETransformer,
    NTransformer,
    OneTransformer,
    PassKBinsDiscretizer,
    Passthrough,
    SafeReciprocalTransformer,
    SkipTransformer,
    ZeroCount,
    ZeroTransformer,
)
from tpot.builtin_modules.genetic_encoders import (
    DominantEncoder,
    HeterosisEncoder,
    OverDominanceEncoder,
    RecessiveEncoder,
    UnderDominanceEncoder,
)
from liger.tpot.spaces import (
    Derived,
    Field,
    Spec,
    DEFAULT,
    RANDOM_STATE,
)


@dataclass(frozen=True, kw_only=True)
class AddTransformerSpec(Spec):
    estimator_cls = AddTransformer


@dataclass(frozen=True, kw_only=True)
class ColumnOneHotEncoderSpec(Spec):
    estimator_cls = ColumnOneHotEncoder

    columns: Field | str | list = DEFAULT
    drop: Field | str | ArrayLike | None = DEFAULT
    handle_unknown: Field | str = DEFAULT
    sparse_output: Field | bool = DEFAULT
    min_frequency: Field | float | int | None = DEFAULT
    max_categories: Field | int | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class ColumnOrdinalEncoderSpec(Spec):
    estimator_cls = ColumnOrdinalEncoder

    columns: Field | str | list = DEFAULT
    handle_unknown: Field | str = DEFAULT
    unknown_value: Field | float | int | None = DEFAULT
    encoded_missing_value: Field | float | int | None = DEFAULT
    min_frequency: Field | float | int | None = DEFAULT
    max_categories: Field | int | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class EQTransformerSpec(Spec):
    estimator_cls = EQTransformer


@dataclass(frozen=True, kw_only=True)
class GETransformerSpec(Spec):
    estimator_cls = GETransformer


@dataclass(frozen=True, kw_only=True)
class GTTransformerSpec(Spec):
    estimator_cls = GTTransformer


@dataclass(frozen=True, kw_only=True)
class LETransformerSpec(Spec):
    estimator_cls = LETransformer


@dataclass(frozen=True, kw_only=True)
class LTTransformerSpec(Spec):
    estimator_cls = LTTransformer


@dataclass(frozen=True, kw_only=True)
class MaxTransformerSpec(Spec):
    estimator_cls = MaxTransformer


@dataclass(frozen=True, kw_only=True)
class MinTransformerSpec(Spec):
    estimator_cls = MinTransformer


@dataclass(frozen=True, kw_only=True)
class mul_neg_1_TransformerSpec(Spec):
    estimator_cls = mul_neg_1_Transformer


@dataclass(frozen=True, kw_only=True)
class MulTransformerSpec(Spec):
    estimator_cls = MulTransformer


@dataclass(frozen=True, kw_only=True)
class NETransformerSpec(Spec):
    estimator_cls = NETransformer


@dataclass(frozen=True, kw_only=True)
class NTransformerSpec(Spec):
    estimator_cls = NTransformer

    n: Field | int


@dataclass(frozen=True, kw_only=True)
class OneTransformerSpec(Spec):
    estimator_cls = OneTransformer


@dataclass(frozen=True, kw_only=True)
class PassthroughSpec(Spec):
    estimator_cls = Passthrough


@dataclass(frozen=True, kw_only=True)
class PassKBinsDiscretizerSpec(Spec):
    estimator_cls = PassKBinsDiscretizer

    n_bins: Field | int | ArrayLike = DEFAULT
    encode: Field | str = DEFAULT
    strategy: Field | str = DEFAULT
    subsample: Field | int | None = DEFAULT
    random_state: Derived | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class SafeReciprocalTransformerSpec(Spec):
    estimator_cls = SafeReciprocalTransformer


@dataclass(frozen=True, kw_only=True)
class SkipTransformerSpec(Spec):
    estimator_cls = SkipTransformer


@dataclass(frozen=True, kw_only=True)
class ZeroCountSpec(Spec):
    estimator_cls = ZeroCount


@dataclass(frozen=True, kw_only=True)
class ZeroTransformerSpec(Spec):
    estimator_cls = ZeroTransformer


@dataclass(frozen=True, kw_only=True)
class DominantEncoderSpec(Spec):
    estimator_cls = DominantEncoder


@dataclass(frozen=True, kw_only=True)
class HeterosisEncoderSpec(Spec):
    estimator_cls = HeterosisEncoder


@dataclass(frozen=True, kw_only=True)
class OverDominanceEncoderSpec(Spec):
    estimator_cls = OverDominanceEncoder


@dataclass(frozen=True, kw_only=True)
class RecessiveEncoderSpec(Spec):
    estimator_cls = RecessiveEncoder


@dataclass(frozen=True, kw_only=True)
class UnderDominanceEncoderSpec(Spec):
    estimator_cls = UnderDominanceEncoder
