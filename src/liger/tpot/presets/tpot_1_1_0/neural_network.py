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
    Composed,
    searched_b,
    searched_c,
    searched_f,
    searched_i,
)
from liger.tpot.specs import neural_network as specs


def block(n_layers: int, layers_size: int) -> list[int]:
    return [layers_size] * n_layers


MLP_CLASSIFIER = specs.MLPClassifierSpec(
    hidden_layer_sizes=Composed({
        "n_layers": searched_i((1, 3)),
        "layers_size": searched_i((16, 512)),
    }, block),
    activation=searched_c(("identity", "logistic", "tanh", "relu")),
    alpha=searched_f((1.0e-4, 1.0e-1), log=True),
    learning_rate=searched_c(("constant", "invscaling", "adaptive")),
    learning_rate_init=searched_f((1.0e-4, 1.0e-1), log=True),
    early_stopping=searched_b(),
    n_iter_no_change=32,
)

MLP_REGRESSOR = specs.MLPRegressorSpec(
    hidden_layer_sizes=Composed({
        "n_layers": searched_i((1, 3)),
        "layers_size": searched_i((16, 512)),
    }, block),
    activation=searched_c(("tanh", "relu")),
    alpha=searched_f((1.0e-7, 1.0e-1), log=True),
    learning_rate=searched_c(("constant", "invscaling", "adaptive")),
    learning_rate_init=searched_f((1.0e-4, 1.0e-1), log=True),
    early_stopping=searched_b(),
    n_iter_no_change=32,
)
