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

from liger.tpot.specs import kernel_ridge as specs


# TODO: verify these search ranges don't need to be `Derived`
KERNEL_RIDGE = specs.KernelRidgeSpec(
    alpha=searched_f(1e-5, 1e2, log=True),
    kernel=searched_c("poly", "rbf", "laplacian", "cosine"),
    gamma=searched_f(1e-5, 1e2, log=True),
    degree=searched_i(1, 5),
    coef0=searched_f(-1.0, 1.0),
)
