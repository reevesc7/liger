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
from types import MappingProxyType

from cfgspec import DEFAULT, Field, Gate, Spec
from cfgspec.rules import Is
from numpy.typing import ArrayLike

from ._vocab import RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class BinarizerSpec(Spec):
    threshold: Field | float = DEFAULT
    copy: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class KBinsDiscretizerSpec(Spec):
    gates = MappingProxyType({
        "quantile_method": Gate(Is("strategy", "quantile")),
    })

    n_bins: Field | int | Sequence[Field | int] | ArrayLike = DEFAULT
    encode: Field | str = DEFAULT
    strategy: Field | str = DEFAULT
    quantile_method: Field | str = DEFAULT
    dtype: Field | type | None = DEFAULT
    subsample: Field | int | None = DEFAULT
    random_state: Field | int | None = RANDOM_STATE


@dataclass(frozen=True, kw_only=True)
class MaxAbsScalerSpec(Spec):
    copy: Field | bool = DEFAULT
    clip: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class MinMaxScalerSpec(Spec):
    feature_range: Field | tuple[Field | float, Field | float] = DEFAULT
    copy: Field | bool = DEFAULT
    clip: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class NormalizerSpec(Spec):
    norm: Field | str = DEFAULT
    copy: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class PolynomialFeaturesSpec(Spec):
    degree: Field | int | tuple[Field | int, Field | int] = DEFAULT
    interaction_only: Field | bool = DEFAULT
    include_bias: Field | bool = DEFAULT
    order: Field | str = DEFAULT


@dataclass(frozen=True, kw_only=True)
class PowerTransformerSpec(Spec):
    method: Field | str = DEFAULT
    standardize: Field | bool = DEFAULT
    copy: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class QuantileTransformerSpec(Spec):
    n_quantiles: Field | int = DEFAULT
    output_distribution: Field | str = DEFAULT
    ignore_implicit_zeros: Field | bool = DEFAULT
    subsample: Field | int | None = DEFAULT
    random_state: Field | int | None = RANDOM_STATE
    copy: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class RobustScalerSpec(Spec):
    with_centering: Field | bool = DEFAULT
    with_scaling: Field | bool = DEFAULT
    quantile_range: Field | tuple[Field | float, Field | float] = DEFAULT
    copy: Field | bool = DEFAULT
    unit_variance: Field | bool = DEFAULT


@dataclass(frozen=True, kw_only=True)
class StandardScalerSpec(Spec):
    copy: Field | bool = DEFAULT
    with_mean: Field | bool = DEFAULT
    with_std: Field | bool = DEFAULT
