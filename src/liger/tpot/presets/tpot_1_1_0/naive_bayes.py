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
    searched_f,
)
from liger.tpot.specs import naive_bayes as specs


BERNOULLI_NB = specs.BernoulliNBSpec(
    alpha=searched_f((1.0e-2, 100.0), log=True),
    fit_prior=searched_b(),
)

GAUSSIAN_NB = specs.GaussianNBSpec()

MULTINOMIAL_ND = specs.MultinomialNBSpec(
    alpha=searched_f((1.0e-3, 100.0), log=True),
    fit_prior=searched_b(),
)
