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


from cfgspec import searched_c, searched_f, searched_i

from liger.tpot.specs import kernel_approximation as specs, N_FEATURES


NYSTROEM = specs.NystroemSpec(
    kernel=searched_c("linear", "poly", "rbf", "cosine", "laplacian"),
    gamma=searched_f(1e-5, 1e2, log=True),
    n_components=searched_i(1, N_FEATURES),
)

RBF_SAMPLER = specs.RBFSamplerSpec(
    gamma=searched_f(1e-4, 1e1),
    n_components=searched_i(32, 2048, log=True),
)
