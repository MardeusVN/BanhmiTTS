#!/usr/bin/env python3
"""Trains a single-speaker VITS voice from a banhmi_train.preprocess output
directory (dataset.jsonl + config.json).

Usage:
    python -m banhmi_train.train \
        --dataset-dir training_output/ljspeech/medium \
        --quality medium \
        --batch-size 16 --accelerator gpu --devices 1

    # Or edit one file instead of typing every flag (see configs/*.yaml for
    # examples). Anything in the YAML overrides --quality and any other
    # flag above it -- including VitsModel parameters that have no --flag
    # at all (e.g. resblock_kernel_sizes), since VitsModel's **kwargs
    # catch-all accepts them by name.
    python -m banhmi_train.train \
        --dataset-dir training_output/ljspeech/medium \
        --config configs/banhmi.yaml \
        --batch-size 16 --accelerator gpu --devices 1
"""
import argparse
import json
import logging
from pathlib import Path

import torch
import yaml
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint

from .vits.training import VitsModel

_LOGGER = logging.getLogger("banhmi_train.train")


def main() -> None:
    logging.basicConfig(level=logging.DEBUG)

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-dir", required=True, help="Path to preprocessed dataset directory"
    )
    parser.add_argument(
        "--checkpoint-epochs", type=int, help="Save checkpoint every N epochs (default: 1)"
    )
    parser.add_argument(
        "--quality", default="medium", choices=("x-low", "medium", "high"),
        help="Quality/size of model (default: medium)",
    )
    parser.add_argument(
        "--config", type=Path,
        help="YAML file of parameter overrides, applied on top of --quality and every other flag",
    )
    parser.add_argument(
        "--use-bigvgan", action=argparse.BooleanOptionalAction, default=None,
        help=(
            "Bundle the BigVGAN paper's own recipe (SnakeBeta activation + MPD + MRD) as one "
            "switch -- equivalent to --use-snake --use-mrd together (matches EdgeTTS's own "
            "--use-bigvgan). --no-use-bigvgan gives the vanilla-Piper baseline: plain LeakyReLU "
            "(no Snake) + MPD only, no MRD. Leave unset to control them individually. CLI-only: "
            "this bundling logic lives in this file's main(), not in VitsModel, so "
            "`use_bigvgan: true` inside a --config YAML has no effect -- set use_snake/use_mrd "
            "there instead."
        ),
    )
    Trainer.add_argparse_args(parser)
    VitsModel.add_model_specific_args(parser)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    _LOGGER.debug(args)

    args.dataset_dir = Path(args.dataset_dir)
    if not args.default_root_dir:
        args.default_root_dir = args.dataset_dir

    # cudnn.benchmark only pays off when the *same* shape recurs often enough
    # to amortize its search cost. Measured on real DDP+bf16 runs (all 4
    # combinations, same data/model/step count):
    #   no bucketing, benchmark=True:  14.2 samples/s
    #   no bucketing, benchmark=False: 37.8 samples/s
    #   bucketed,     benchmark=True:  12.7 samples/s  <- bucketing did NOT fix it
    #   bucketed,     benchmark=False: 39.3 samples/s  <- best
    # Bucketing by phoneme count (LengthBucketBatchSampler) stabilizes the
    # phoneme-length-dependent shapes (TextEncoder, StochasticDurationPredictor)
    # but NOT the shapes that dominate compute: the Generator and both
    # discriminators always run on a fixed-size random segment_size crop
    # regardless of utterance length, and the PosteriorEncoder/flow still see
    # per-batch spectrogram-length variation that phoneme-count bucketing
    # doesn't control for. Net effect: enough shape churn remains that
    # benchmark's cache rarely hits, so its search overhead is pure loss.
    # benchmark=False's fixed heuristic algorithm choice wins regardless of
    # bucketing -- don't flip this back to True without re-measuring.
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(args.seed)

    # LengthBucketBatchSampler shards across DDP ranks itself (num_replicas/
    # rank, set from torch.distributed inside train_dataloader()) -- with
    # PL's default replace_sampler_ddp=True, the Trainer would additionally
    # wrap it in a DistributedSampler, double-sharding the data.
    #
    # NOTE on --strategy: use plain "ddp" (PL 1.7's registry only has an
    # explicit "..._find_unused_parameters_false" alias -- plain "ddp"
    # already defaults find_unused_parameters=True). Don't pass any
    # "_find_unused_parameters_false" variant: this model genuinely needs
    # unused-parameter tolerance. PL wraps model_g/model_d/model_d_mrd/
    # model_d_dur as one DDP unit, but training_step_g's backward only
    # touches model_g's parameters and training_step_d's backward only
    # touches the discriminators' -- every step, DDP sees a backward pass
    # that skips half the wrapped parameters. Confirmed by trying _false:
    # "Expected to have finished reduction in the prior iteration... Parameter
    # indices which did not receive grad". _true costs one extra autograd-
    # graph traversal per step to tolerate that; there's no way to avoid it
    # without splitting model_g/model_d into separate DDP-wrapped modules.
    args.replace_sampler_ddp = False

    config_path = args.dataset_dir / "config.json"
    dataset_path = args.dataset_dir / "dataset.jsonl"

    with open(config_path, "r", encoding="utf-8") as config_file:
        # See banhmi_train.preprocess.config for the schema
        config = json.load(config_file)
        num_symbols = int(config["num_symbols"])
        sample_rate = int(config["audio"]["sample_rate"])

    trainer = Trainer.from_argparse_args(args)
    if args.checkpoint_epochs is not None:
        trainer.callbacks = [ModelCheckpoint(every_n_epochs=args.checkpoint_epochs)]
        _LOGGER.debug("Checkpoints will be saved every %s epoch(s)", args.checkpoint_epochs)

    dict_args = vars(args)
    if args.quality == "x-low":
        dict_args["hidden_channels"] = 96
        dict_args["inter_channels"] = 96
        dict_args["filter_channels"] = 384
    elif args.quality == "high":
        dict_args["resblock"] = "1"
        dict_args["resblock_kernel_sizes"] = (3, 7, 11)
        dict_args["resblock_dilation_sizes"] = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
        dict_args["upsample_rates"] = (8, 8, 2, 2)
        dict_args["upsample_initial_channel"] = 512
        dict_args["upsample_kernel_sizes"] = (16, 16, 4, 4)

    if args.use_bigvgan is not None:
        dict_args["use_snake"] = args.use_bigvgan
        dict_args["use_mrd"] = args.use_bigvgan

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as config_yaml_file:
            overrides = yaml.safe_load(config_yaml_file) or {}
        _LOGGER.info("Applying overrides from %s: %s", args.config, overrides)
        dict_args.update(overrides)

    model = VitsModel(
        num_symbols=num_symbols,
        sample_rate=sample_rate,
        dataset=[dataset_path],
        **dict_args,
    )

    trainer.fit(model)

    # test_split is held out entirely until now -- a final, unbiased check
    # on data the training process never touched for monitoring/tuning.
    if model._test_dataset is not None and len(model._test_dataset) > 0:
        trainer.test(model)
    else:
        _LOGGER.warning("No test set to evaluate (test_split too small for this dataset size)")


if __name__ == "__main__":
    main()
