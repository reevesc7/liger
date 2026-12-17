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


from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from cfgspec import DEFAULT, Field, Spec
from numpy.typing import ArrayLike

from ._vocab import RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class AddTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class ColumnOneHotEncoderSpec(Spec):
    columns: Field | str | list = DEFAULT
    drop: Field | str | Sequence[Field | Any] | ArrayLike | None = DEFAULT
    handle_unknown: Field | str = DEFAULT
    sparse_output: Field | bool = DEFAULT
    min_frequency: Field | float | int | None = DEFAULT
    max_categories: Field | int | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class ColumnOrdinalEncoderSpec(Spec):
    columns: Field | str | list = DEFAULT
    handle_unknown: Field | str = DEFAULT
    unknown_value: Field | float | int | None = DEFAULT
    encoded_missing_value: Field | float | int | None = DEFAULT
    min_frequency: Field | float | int | None = DEFAULT
    max_categories: Field | int | None = DEFAULT


@dataclass(frozen=True, kw_only=True)
class EQTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class GETransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class GTTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class LETransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class LTTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class MaxTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class MinTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class mul_neg_1_TransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class MulTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class NETransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class NTransformerSpec(Spec):
    n: Field | int


@dataclass(frozen=True, kw_only=True)
class OneTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class PassthroughSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class PassKBinsDiscretizerSpec(Spec):
    n_bins: Field | int | Sequence[Field | int] | ArrayLike = DEFAULT
    encode: Field | str = DEFAULT
    strategy: Field | str = DEFAULT
    subsample: Field | int | None = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class SafeReciprocalTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class SkipTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class ZeroCountSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class ZeroTransformerSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class DominantEncoderSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class HeterosisEncoderSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class OverDominanceEncoderSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class RecessiveEncoderSpec(Spec):
    pass


@dataclass(frozen=True, kw_only=True)
class UnderDominanceEncoderSpec(Spec):
    pass
