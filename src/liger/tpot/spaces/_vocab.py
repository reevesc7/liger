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


from typing import Any
from ConfigSpace import Categorical, Float, Integer
from .fields import Default, Derived, Searched


DEFAULT = Default()


N_CLASSES = Derived(lambda c: c["n_classes"])
N_SAMPLES = Derived(lambda c: c["n_samples"])
N_FEATURES = Derived(lambda c: c["n_features"])
N_JOBS = Derived(lambda c: c["n_jobs"])
RANDOM_STATE = Derived(lambda c: c["random_state"])


def searched_b(**kwargs: Any) -> Searched:
    return Searched(Categorical, items=(True, False), **kwargs)


def searched_c(items: tuple[Any | Derived, ...], **kwargs: Any) -> Searched:
    return Searched(Categorical, items=items, **kwargs)


def searched_f(
    bounds: tuple[float | Derived, float | Derived],
    **kwargs: Any,
) -> Searched:
    return Searched(Float, bounds=bounds, **kwargs)


def searched_i(bounds: tuple[int | Derived, int | Derived], **kwargs: Any) -> Searched:
    return Searched(Integer, bounds=bounds, **kwargs)
