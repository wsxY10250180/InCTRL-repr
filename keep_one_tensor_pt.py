import argparse
import os
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser(
        description="Keep one tensor from each tensor-list pt file in leaf directories."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        type=str,
        help="Root directory containing leaf directories with pt files.",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        type=str,
        help="New root directory to save converted pt files.",
    )
    parser.add_argument(
        "--index",
        default=0,
        type=int,
        help="Tensor index to keep from each list. Default: 0.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing files under output_dir.",
    )
    return parser.parse_args()


def iter_leaf_pt_files(input_dir):
    for dirpath, dirnames, filenames in os.walk(input_dir):
        dirnames.sort()
        filenames = sorted(filenames)
        if dirnames:
            continue
        for filename in filenames:
            if filename.lower().endswith(".pt"):
                yield Path(dirpath) / filename


def load_one_tensor(pt_path, index):
    data = torch.load(pt_path, map_location="cpu")
    if not isinstance(data, list):
        raise TypeError("{} does not contain a list.".format(pt_path))
    if not data:
        raise ValueError("{} contains an empty list.".format(pt_path))
    if index < 0 or index >= len(data):
        raise IndexError("{} has {} tensors, cannot keep index {}.".format(pt_path, len(data), index))

    tensor = data[index]
    if not torch.is_tensor(tensor):
        raise TypeError("{}[{}] is not a tensor.".format(pt_path, index))
    return [tensor]


def convert_files(input_dir, output_dir, index, overwrite):
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if input_dir == output_dir:
        raise ValueError("output_dir must be different from input_dir.")

    pt_files = list(iter_leaf_pt_files(input_dir))
    if not pt_files:
        raise FileNotFoundError("No pt files found in leaf directories under {}.".format(input_dir))

    for pt_path in pt_files:
        relative_path = pt_path.relative_to(input_dir)
        output_path = output_dir / relative_path
        if output_path.exists() and not overwrite:
            raise FileExistsError(
                "{} already exists. Use --overwrite to replace existing output files.".format(output_path)
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        one_tensor_list = load_one_tensor(pt_path, index)
        torch.save(one_tensor_list, output_path)

    return len(pt_files)


def main():
    args = parse_args()
    num_files = convert_files(args.input_dir, args.output_dir, args.index, args.overwrite)
    print("Converted {} pt file(s).".format(num_files))
    print("Input root: {}".format(Path(args.input_dir).resolve()))
    print("Output root: {}".format(Path(args.output_dir).resolve()))


if __name__ == "__main__":
    main()
