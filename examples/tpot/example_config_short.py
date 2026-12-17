import hashlib
from pathlib import Path
from typing import Any

from liger import loaders, pathers, tpot as lgtpot
from liger.context import Context
from liger.sklearn import LgPassthrough
from liger.tpot.presets.embeddings_logprobs.cluster import (
    FEATURE_AGGLOMERATION,
)
from liger.tpot.presets.embeddings_logprobs.decomposition import (
    FAST_ICA,
    PCA as PCA_PRESET,
    TRUNCATED_SVD,
)
from liger.tpot.presets.embeddings_logprobs.ensemble import (
    BAGGING_REGRESSOR as BAG,
)
from liger.tpot.presets.embeddings_logprobs.kernel_approximation import (
    NYSTROEM,
    RBF_SAMPLER,
)
from liger.tpot.presets.embeddings_logprobs.linear_model import (
    BAYESIAN_RIDGE,
    ELASTIC_NET,
    LASSO,
    LASSO_LARS,
    RIDGE_CV,
)
from liger.tpot.presets.embeddings_logprobs.neighbors import (
    K_NEIGHBORS_REGRESSOR as KNN,
)
from liger.tpot.presets.embeddings_logprobs.passthrough import (
    PASSTHROUGH,
)
from liger.tpot.presets.embeddings_logprobs.preprocessing import (
    BINARIZER,
    MAX_ABS_SCALER,
    MIN_MAX_SCALER,
    NORMALIZER,
    POWER_TRANSFORMER,
    QUANTILE_TRANSFORMER,
    ROBUST_SCALER,
    STANDARD_SCALER,
)
from liger.tpot.specs import (
    estimator as est,
    wrapper as wrp,
)
from sklearn import metrics
from sklearn.cluster import (
    FeatureAgglomeration,
)
from sklearn.decomposition import (
    FastICA,
    PCA,
    TruncatedSVD,
)
from sklearn.ensemble import (
    BaggingRegressor,
)
from sklearn.kernel_approximation import (
    Nystroem,
    RBFSampler,
)
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    Lasso,
    LassoLars,
    RidgeCV,
)
from sklearn.neighbors import (
    KNeighborsRegressor,
)
from sklearn.preprocessing import (
    Binarizer,
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)
from tpot.search_spaces import pipelines as pl


OUTPUT_DIR = "example_outputs"
DATA_PATH = "../example_data.csv"
X_COLS = "^all-mpnet-base-v2"
Y_COLS = "^mean$"

POP_SIZE = 4
RANDOM_STATE = 1

CV = 4
EVAL_TIME = 1.0

SEGMENT_GENS = 1
TOTAL_GENS = 4
TOTAL_TIME = 1.2
EARLY_STOP = 1


def _root_space(**ctx: Any) -> pl.ChoicePipeline:
    bag = BAG.compile(BaggingRegressor, **ctx)
    knn = est(KNN.compile(KNeighborsRegressor, **ctx))
    return pl.ChoicePipeline([
        wrp(bag, knn),
        est(RIDGE_CV.compile(RidgeCV, **ctx)),
        est(BAYESIAN_RIDGE.compile(BayesianRidge, **ctx)),
        est(ELASTIC_NET.compile(ElasticNet, **ctx)),
        est(LASSO.compile(Lasso, **ctx)),
        est(LASSO_LARS.compile(LassoLars, **ctx)),
        est(KNN.compile(KNeighborsRegressor, **ctx)),
    ])


def _inner_space(**ctx: Any) -> pl.ChoicePipeline:
    return pl.ChoicePipeline([
        est(FEATURE_AGGLOMERATION.compile(FeatureAgglomeration, **ctx)),
        est(FAST_ICA.compile(FastICA, **ctx)),
        est(PCA_PRESET.compile(PCA, **ctx)),
        est(TRUNCATED_SVD.compile(TruncatedSVD, **ctx)),
        est(NYSTROEM.compile(Nystroem, **ctx)),
        est(RBF_SAMPLER.compile(RBFSampler, **ctx)),
        est(BINARIZER.compile(Binarizer, **ctx)),
        est(MAX_ABS_SCALER.compile(MaxAbsScaler, **ctx)),
        est(MIN_MAX_SCALER.compile(MinMaxScaler, **ctx)),
        est(NORMALIZER.compile(Normalizer, **ctx)),
        est(POWER_TRANSFORMER.compile(PowerTransformer, **ctx)),
        est(QUANTILE_TRANSFORMER.compile(QuantileTransformer, **ctx)),
        est(ROBUST_SCALER.compile(RobustScaler, **ctx)),
        est(STANDARD_SCALER.compile(StandardScaler, **ctx)),
        est(PASSTHROUGH.compile(LgPassthrough)),
    ])


def _search_space(**ctx: Any) -> pl.GraphSearchPipeline:
    return pl.GraphSearchPipeline(
        _root_space(**ctx),
        inner_search_space=_inner_space(**ctx),
    )


def _init_objectives() -> list[lgtpot.Objective]:
    obj: list[lgtpot.Objective] = []
    obj.append(lgtpot.Objective(
        metrics.get_scorer("neg_mean_squared_error"),
        weight=1.0,
        early_stop_tol=0.001,
    ))
    obj.append(lgtpot.Objective(
        lgtpot.objectives.score_complexity,
        weight=-1.0,
        early_stop_tol=0.001,
    ))
    return obj


def build(context: Context) -> lgtpot.TPOTManager:
    output_dir = context.once("output_dir", lambda: str(pathers.datetime_subpath(
        OUTPUT_DIR,
        "liger_tpot_{}",
        absolute=True,
    )))
    data_path = context.once("data_path", lambda: str(Path(DATA_PATH).resolve()))
    context.pin("data_hash", str(hashlib.md5(Path(data_path).read_bytes()).hexdigest()))
    return lgtpot.TPOTManager(
        output_dir,
        x=lambda: loaders.data_from_csv(data_path, columns=X_COLS),
        y=lambda: loaders.data_from_csv(data_path, columns=X_COLS),
        search_space=_search_space,
        classification=False,
        objectives=_init_objectives(),
        evolution_params=lgtpot.EvolutionParams(
            population_size=POP_SIZE,
        ),
        eval_params=lgtpot.EvalParams(
            cv=CV,
            eval_time=EVAL_TIME,
        ),
        end_params=lgtpot.EndParams(
            segment_gens=SEGMENT_GENS,
            total_gens=TOTAL_GENS,
            total_time=TOTAL_TIME,
            early_stop=EARLY_STOP,
        ),
        random_state=RANDOM_STATE,
        verbose=4,
    )
