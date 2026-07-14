# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.

"""Wrapper to train/test models."""

import argparse
import sys
import os
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"


import torch
from engine_test import test
from open_clip.utils.misc import launch_job
import open_clip.utils.checkpoint as cu
from open_clip.config.defaults import assert_and_infer_cfg, get_cfg


def expand_json_path(json_path):
    if os.path.isdir(json_path):
        json_paths = [
            os.path.join(json_path, file_name)
            for file_name in sorted(os.listdir(json_path))
            if file_name.lower().endswith(".json")
        ]
        if not json_paths:
            raise FileNotFoundError("No json files found in directory: {}".format(json_path))
        return json_paths

    if not os.path.isfile(json_path):
        raise FileNotFoundError("Json path does not exist: {}".format(json_path))
    return [json_path]


def normal_json_final_dir(normal_json_path):
    if isinstance(normal_json_path, (list, tuple)):
        if not normal_json_path:
            raise ValueError("normal_json_path is empty")
        normal_json_path = normal_json_path[0]

    normalized_path = os.path.normpath(str(normal_json_path))
    if os.path.isdir(normalized_path):
        final_dir = os.path.basename(normalized_path)
    else:
        parent_dir = os.path.dirname(normalized_path)
        if parent_dir and parent_dir != os.curdir:
            final_dir = os.path.basename(parent_dir)
        else:
            final_dir = os.path.splitext(os.path.basename(normalized_path))[0]

    if not final_dir:
        raise ValueError("Cannot infer final directory from normal_json_path: {}".format(normal_json_path))
    return final_dir


def append_dataset_shot_to_output_dir(output_dir, normal_json_path, shot):
    return os.path.join(output_dir, normal_json_final_dir(normal_json_path), "shot_{}".format(shot))



def parse_args():
    """
    Parse the following arguments for a default parser.
    Args:
        shard_id (int): shard id for the current machine. Starts from 0 to
            num_shards - 1. If single machine is used, then set shard id to 0.
        num_shards (int): number of shards using by the job.
        init_method (str): initialization method to launch the job with multiple
            devices. Options includes TCP or shared file-system for
            initialization. details can be find in
            https://pytorch.org/docs/stable/distributed.html#tcp-initialization
        cfg (str): path to the config file.
        opts (argument): provide addtional options from the command line, it
            overwrites the config loaded from file.
    """
    parser = argparse.ArgumentParser(
        description="Provide training and testing pipeline."
    )
    parser.add_argument(
        "--shard_id",
        help="The shard id of current node, Starts from 0 to num_shards - 1",
        default=0,
        type=int,
    )
    parser.add_argument(
        "--num_shards",
        help="Number of shards using by the job",
        default=1,
        type=int,
    )
    parser.add_argument(
        "--init_method",
        help="Initialization method, includes TCP or shared file-system",
        default="tcp://localhost:8888",
        type=str,
    )
    parser.add_argument(
        "opts",
        help="See mvit/config/defaults.py for all options",
        default=None,
        nargs=argparse.REMAINDER,
    )
    parser.add_argument(
        "--model",
        help="model_name",
        default="ViT-B-16-plus-240",
        type=str,
    )
    parser.add_argument(
        "--pretrained",
        help="whether use pretarined model",
        default=None,
        type=str
    )
    parser.add_argument('--normal_json_path', default='./datasets/AD_json/hyperkvasir_normal.json', type=str,
                        help='json file path or directory containing json files')
    parser.add_argument('--outlier_json_path', default='./datasets/AD_json/hyperkvasir_outlier.json', type=str,
                        help='json file path or directory containing json files')
    parser.add_argument('--val_normal_json_path', default='./datasets/AD_json/elpv_normal.json', type=str,
                        help='json file path or directory containing json files')
    parser.add_argument('--val_outlier_json_path', default='./datasets/AD_json/elpv_outlier.json', type=str,
                        help='json file path or directory containing json files')
    parser.add_argument("--steps_per_epoch", type=int, default=100, help="the number of batches per epoch")
    parser.add_argument("--dataset_dir", type=str, default="./", help="the number of batches per epoch")
    parser.add_argument(
        "--shot", type=int, default=2, help="size for visual prompts"
    )
    parser.add_argument("--image_size", type=int, default=240, help="image size")
    parser.add_argument(
        "--few_shot_dir",
        type=str,
        default=None,
        help="path to few shot sample prompts; use dataloader references when omitted",
    )

    if len(sys.argv) == 1:
        parser.print_help()
    return parser.parse_args()


def load_config(args):
    """
    Given the arguemnts, load and initialize the configs.
    Args:
        args (argument): arguments includes `shard_id`, `num_shards`,
            `init_method`, `cfg_file`, and `opts`.
    """
    # Setup cfg.
    cfg = get_cfg()

    if args.opts is not None:
        cfg.merge_from_list(args.opts)

    # Inherit parameters from args.
    if hasattr(args, "num_shards") and hasattr(args, "shard_id"):
        cfg.NUM_SHARDS = args.num_shards
        cfg.SHARD_ID = args.shard_id
    if hasattr(args, "rng_seed"):
        cfg.RNG_SEED = args.rng_seed
    if hasattr(args, "output_dir"):
        cfg.OUTPUT_DIR = args.output_dir
    if hasattr(args, "normal_json_path"):
        cfg.normal_json_path = expand_json_path(args.normal_json_path)
    if hasattr(args, "outlier_json_path"):
        cfg.outlier_json_path = expand_json_path(args.outlier_json_path)
    if hasattr(args, "val_normal_json_path"):
        cfg.val_normal_json_path = expand_json_path(args.val_normal_json_path)
    if hasattr(args, "val_outlier_json_path"):
        cfg.val_outlier_json_path = expand_json_path(args.val_outlier_json_path)
    if hasattr(args, "steps_per_epoch"):
        cfg.steps_per_epoch = args.steps_per_epoch
    if hasattr(args, "dataset_dir"):
        cfg.dataset_dir = args.dataset_dir
    if hasattr(args, "local_rank"):
        cfg.local_rank = args.local_rank

    if hasattr(args, "model"):
        cfg.model = args.model

    if hasattr(args, "pretrained"):
        cfg.pretrained = args.pretrained

    if hasattr(args, "shot"):
        cfg.shot = args.shot

    if hasattr(args, "image_size"):
        cfg.image_size = args.image_size

    if hasattr(args, "few_shot_dir"):
        cfg.few_shot_dir = args.few_shot_dir if args.few_shot_dir is not None else ""

    cfg.OUTPUT_DIR = append_dataset_shot_to_output_dir(cfg.OUTPUT_DIR, cfg.normal_json_path, cfg.shot)

    # Create the checkpoint dir.
    cu.make_checkpoint_dir(cfg.OUTPUT_DIR)
    return cfg


def main():
    """
    Main function to spawn the train and test process.
    """
    args = parse_args()
    cfg = load_config(args)
    cfg = assert_and_infer_cfg(cfg)

    # Perform testing.
    if cfg.TEST.ENABLE:
        launch_job(cfg=cfg, init_method=args.init_method, func=test)


if __name__ == "__main__":
    main()
