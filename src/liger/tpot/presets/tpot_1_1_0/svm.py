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
)
from liger.tpot.specs import svm as specs


LINEAR_SVC = specs.LinearSVCSpec(
    penalty=searched_c(("l1", "l2")),
    loss=searched_c(("hinge", "squared_hinge")),
    dual="auto",
    C=searched_f((0.01, 1.0e5), log=True),
)

LINEAR_SVR = specs.LinearSVRSpec(
    epsilon=searched_f((1e-4, 1.0), log=True),
    C=searched_f((0.01, 1.0e5), log=True),
    loss=searched_c(("epsilon_insensitive", "squared_epsilon_insensitive")),
    dual="auto",
)

# NOTE: TPOT sets 'probability' to True. The default value is False.
#       Because 'probability' is deprecated, it's not included in the spec.
#       sklearn says to use 'CalibratedClassifierCV(SVC(), ensemble=False)' instead.
SVC = specs.SVCSpec(
    C=searched_f((0.01, 1.0e5), log=True),
    kernel=searched_c(("poly", "rbf", "linear", "sigmoid")),
    degree=searched_i((1, 5)),
    gamma=searched_f((1.0e-5, 8.0), log=True),
    coef0=searched_f((-1.0, 1.0)),
    shrinking=searched_b(),
    class_weight=searched_c((None, "balanced")),
    max_iter=3000,
)

SVR = specs.SVRSpec(
    kernel=searched_c(("poly", "rbf", "linear", "sigmoid")),
    degree=searched_i((1, 5)),
    gamma=searched_f((1e-5, 10.0), log=True),
    coef0=searched_f((-1.0, 1.0)),
    tol=0.005,
    C=searched_f((0.01, 1.0e5), log=True),
    epsilon=searched_f((1.0e-4, 1.0), log=True),
    shrinking=searched_b(),
    max_iter=3000,
)
