import argparse

import tqdm
from hydra.utils import instantiate

from config_utils import load_config
from datamodule import GNNDataModule
from module import GraphPredictor


def main(
    experiment_name: str,
    overrides: list[str] | None = None,
    predict: bool = True,
    holdout: bool = False,
    run_name: str | None = None,
    ckpt_path: str | None = None,
) -> tuple[GraphPredictor, GNNDataModule]:
    print("Running main")
    print("Loading config")
    config = load_config(experiment_name=experiment_name, overrides=overrides)
    print("Loading data")
    dataset = instantiate(config.data.dataset)
    datamodule = instantiate(config.data.datamodule, dataset=dataset)
    if holdout:
        datamodule.setup_holdout(config.data.holdout, run_name=run_name or config.run_name)
    else:
        datamodule.setup()
    print("Creating model")
    module = GraphPredictor(config)
    callbacks = list(instantiate(config.callbacks).values())
    print("Preparing trainer")
    trainer = instantiate(config.trainer.trainer, callbacks=callbacks)
    if ckpt_path is None:
        print("Training model")
        trainer.fit(module, datamodule.train_dataloader(), datamodule.val_dataloader())
    if predict or ckpt_path is not None:
        print("Making predictions")
        trainer.predict(module, datamodule.predict_dataloader(), ckpt_path=ckpt_path, weights_only=False)
    return module, datamodule


def main_nfolds(experiment_name: str, n_folds: int, overrides: list[str] | None = None, run_name: str | None = None):
    for fold in tqdm.tqdm(range(n_folds), desc="Running k-fold"):
        fold_overrides = [f"run_name={experiment_name}_{run_name}_fold"]
        if overrides:
            fold_overrides.extend(overrides)
        config = load_config(experiment_name=experiment_name, overrides=fold_overrides)
        dataset = instantiate(config.data.dataset)
        datamodule = instantiate(config.data.datamodule, dataset=dataset)
        datamodule.setup_n_folds(n_folds=n_folds, fold=fold)
        module = GraphPredictor(config)
        callbacks = list(instantiate(config.callbacks).values())
        trainer = instantiate(config.trainer.trainer, callbacks=callbacks)
        trainer.fit(module, datamodule.train_dataloader(), datamodule.val_dataloader())


def parse_args():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument(
        "--run_name",
        "--run_id",
        type=str,
        default="default_run",
        help="Name of the run",
    )
    parser.add_argument(
        "--experiment",
        type=str,
        help="Experiment main config name",
    )
    parser.add_argument(
        "--run_nfolds",
        type=int,
        default=0,
        help="Number of folds for cross-validation. 0 means no cross-validation",
    )
    parser.add_argument(
        "--predict",
        type=bool,
        default=False,
        help="Whether to run predictions",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Use the holdout-group train/val split instead of a random split",
    )
    parser.add_argument(
        "--ckpt_path",
        type=str,
        default=None,
        help="Checkpoint to load; skips training and runs predict_dataloader",
    )
    args, unknown = parser.parse_known_args()
    return args, unknown


if __name__ == "__main__":
    args, unknown = parse_args()
    if args.run_nfolds > 0:
        main_nfolds(
            experiment_name=args.experiment,
            n_folds=args.run_nfolds,
            run_name=args.run_name,
            overrides=unknown,
        )
    else:
        overrides = [f"run_name={args.run_name}"] + unknown
        main(
            experiment_name=args.experiment,
            overrides=overrides,
            predict=args.predict,
            holdout=args.holdout,
            run_name=args.run_name,
            ckpt_path=args.ckpt_path,
        )
