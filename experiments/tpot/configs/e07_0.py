from collections.abc import Mapping
import hashlib
from pathlib import Path
import random
from typing import Any

from liger import loaders, pathers, tpot as lgtpot
from liger.context import Context
from liger.sklearn import LgPassthrough
from liger.tpot.presets.embeddings_logprobs.cross_decomposition import (
    PLS_REGRESSION as PLS,
)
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
    BAGGING_REGRESSOR_MORE_SAMPLES as BAG_G_SAMPLES,
    BAGGING_REGRESSOR_LESS_ESTIMATORS as BAG_L_EST,
)
from liger.tpot.presets.embeddings_logprobs.kernel_approximation import (
    NYSTROEM,
    RBF_SAMPLER,
)
from liger.tpot.presets.embeddings_logprobs.kernel_ridge import (
    KERNEL_RIDGE,
)
from liger.tpot.presets.embeddings_logprobs.linear_model import (
    BAYESIAN_RIDGE,
    ELASTIC_NET,
    LASSO,
    LASSO_LARS,
    RIDGE_CV_MULTI_OUTPUT,
)
from liger.tpot.presets.embeddings_logprobs.multioutput import (
    MULTI_OUTPUT_REGRESSOR as MULTI_OUTPUT,
)
from liger.tpot.presets.embeddings_logprobs.neighbors import (
    K_NEIGHBORS_REGRESSOR as KNN,
    K_NEIGHBORS_REGRESSOR_LESS_NEIGHBORS as KNN_L_NEI,
)
from liger.tpot.presets.embeddings_logprobs.neural_network import (
    MLP_REGRESSOR as MLP,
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
from liger.tpot.presets.embeddings_logprobs.svm import (
    LINEAR_SVR,
    SVR as SVR_PRESET,
)
from liger.tpot.specs import (
    estimator as est,
    wrapper as wrp,
)
from sklearn import metrics
from sklearn.cluster import (
    FeatureAgglomeration,
)
from sklearn.cross_decomposition import (
    PLSRegression,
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
from sklearn.kernel_ridge import (
    KernelRidge,
)
from sklearn.linear_model import (
    BayesianRidge,
    ElasticNet,
    Lasso,
    LassoLars,
    RidgeCV,
)
from sklearn.multioutput import (
    MultiOutputRegressor,
)
from sklearn.neighbors import (
    KNeighborsRegressor,
)
from sklearn.neural_network import (
    MLPRegressor,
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
from sklearn.svm import (
    LinearSVR,
    SVR,
)
from tpot.search_spaces import pipelines as pl


OUTPUT_DIR = "outputs/e07_0"
DATA_PATH = "data/sv_417_event_maria_1.csv"
X_COLS = r"^all-mpnet-base-v2"
Y_COLS = r"^response_lp_7_1_logprob_\d$"

POP_SIZE = 100

CV = 3
EVAL_TIME = 10.0

TOTAL_GENS = 100
SEGMENT_TIME = 120.0
EARLY_STOP = 6

N_JOBS = 4


def _root_space(**ctx: Any) -> pl.ChoicePipeline:
    bag = BAG.compile(BaggingRegressor, **ctx)
    kernel_ridge = est(KERNEL_RIDGE.compile(KernelRidge, **ctx))
    mlp = est(MLP.compile(MLPRegressor, **ctx))
    return pl.ChoicePipeline([
        est(PLS.compile(PLSRegression, **ctx)),
        wrp(bag, kernel_ridge),
        wrp(
            BAG_G_SAMPLES.compile(BaggingRegressor, **ctx),
            est(KNN_L_NEI.compile(KNeighborsRegressor, **ctx)),
        ),
        wrp(BAG_L_EST.compile(BaggingRegressor, **ctx), mlp),
        kernel_ridge,
        est(RIDGE_CV_MULTI_OUTPUT.compile(RidgeCV, **ctx)),
        est(ELASTIC_NET.compile(ElasticNet, **ctx)),
        est(LASSO.compile(Lasso, **ctx)),
        est(LASSO_LARS.compile(LassoLars, **ctx)),
        est(KNN.compile(KNeighborsRegressor, **ctx)),
        wrp(
            MULTI_OUTPUT.compile(MultiOutputRegressor, **ctx),
            est(BAYESIAN_RIDGE.compile(BayesianRidge, **ctx)),
        ),
        wrp(
            MULTI_OUTPUT.compile(MultiOutputRegressor, **ctx),
            est(LINEAR_SVR.compile(LinearSVR, **ctx)),
        ),
        wrp(
            MULTI_OUTPUT.compile(MultiOutputRegressor, **ctx),
            est(SVR_PRESET.compile(SVR, **ctx)),
        ),
        mlp,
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


def _search_space(**ctx: Mapping[str, Any]) -> pl.GraphSearchPipeline:
    return pl.GraphSearchPipeline(
        _root_space(**ctx),
        inner_search_space=_inner_space(**ctx),
    )


def _init_objectives() -> list[lgtpot.Objective]:
    obj: list[lgtpot.Objective] = []
    obj.append(lgtpot.Objective(
        metrics.get_scorer("neg_mean_squared_error"),
        weight=1.0,
    ))
    obj.append(lgtpot.Objective(
        lgtpot.objectives.score_complexity,
        weight=-1.0,
    ))
    return obj


def build(context: Context) -> lgtpot.TPOTManager:
    output_dir = Path(context.once("output_dir", lambda: str(pathers.datetime_subpath(
        OUTPUT_DIR,
        "liger_tpot_{}",
        absolute=True,
    ))))
    data_path = Path(context.once("data_path", lambda: str(Path(DATA_PATH).resolve())))
    context.pin("data_hash", str(hashlib.md5(data_path.read_bytes()).hexdigest()))
    random_state = context.once("random_state", lambda: random.randint(0, 2 ** 32 - 1))
    return lgtpot.TPOTManager(
        output_dir,
        x=lambda: loaders.data_from_csv(data_path, columns=X_COLS),
        y=lambda: loaders.data_from_csv(data_path, columns=Y_COLS),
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
            total_gens=TOTAL_GENS,
            segment_time=SEGMENT_TIME,
            early_stop=EARLY_STOP,
        ),
        runtime_params=lgtpot.RuntimeParams(
            n_jobs=N_JOBS,
        ),
        random_state=random_state,
        verbose=4,
    )
