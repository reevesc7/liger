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


from cfgspec import Derived, searched_b, searched_c, searched_f, searched_i

from liger.tpot.specs import svm as specs


LINEAR_SVR = specs.LinearSVRSpec(
    epsilon=searched_f(
        Derived(lambda y, **_: 1e-4 * y.std(axis=0).mean()),
        Derived(lambda y, **_: 0.5 * y.std(axis=0).mean()),
        log=True,
    ),
    C=searched_f(1e-1, 1e4, log=True),
    loss=searched_c("epsilon_insensitive", "squared_epsilon_insensitive"),
    intercept_scaling=searched_f(1.0, 1e2, log=True),
    dual="auto",
    max_iter=5000,
)

SVR = specs.SVRSpec(
    kernel=searched_c("linear", "poly", "rbf"),
    degree=searched_i(1, 5),
    gamma=searched_f(1e-5, 1e2, log=True),
    coef0=searched_f(-1.0, 1.0),
    tol=0.005,
    C=searched_f(1e-2, 1e5, log=True),
    epsilon=searched_f(1e-4, 1.0, log=True),
    shrinking=searched_b(),
    max_iter=3000,
)

SVR_NO_LINEAR = SVR.replace(
    kernel=searched_c("poly", "rbf"),
)
