"""Command-line entry used by the scripts in cases/."""
import argparse

from .case import load_case, load_inputs

STAGES = ("active", "fit", "predict", "evaluate")


def run_surrogate(key, method, argv=None):
    """AK or MFMC: active learning -> final fit -> prediction of all samples -> comparison with FMC."""
    import config
    case = load_case(key)
    p = argparse.ArgumentParser(description=f"{case.label} {method.upper()}")
    p.add_argument("--stage", choices=STAGES + ("all",), default="all")
    p.add_argument("--n-pred", type=int, default=None, help="predict only the first n samples")
    a = p.parse_args(argv)
    stages = STAGES if a.stage == "all" else (a.stage,)
    al_dir = case.out(method, "active_learning")
    fit_dir = case.out(method)
    X = load_inputs(case)

    if "active" in stages:
        if method == "ak":
            from . import ak
            ak.run(case, X, config.AL_MAX_HF_AK, al_dir)
        else:
            from . import mfmc
            mfmc.run(case, X, config.AL_MAX_LF_MFMC, config.AL_MAX_HF_MFMC, al_dir)
    if "fit" in stages:
        from . import predict
        (predict.fit_ak if method == "ak" else predict.fit_mfmc)(case, X, al_dir, fit_dir)
    if "predict" in stages:
        from . import predict
        predict.predict(method, fit_dir, a.n_pred)
    if "evaluate" in stages:
        from .evaluate import evaluate
        evaluate(case, method, fit_dir / "predictions", case.out(method, "evaluation"),
                 limit=a.n_pred or 10000)


def run_mlmc(key, argv=None):
    import config
    from . import mlmc
    mlmc.main(load_case(key), config.MLMC_EPSILON, config.MLMC_WARMUP, argv)
