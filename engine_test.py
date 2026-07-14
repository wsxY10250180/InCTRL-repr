# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved.

"""Train/Evaluation workflow."""
import os
import random
import json
import csv
import time
import open_clip
from open_clip import create_model_and_transforms, trace_model, get_tokenizer, create_loss
import open_clip.utils.checkpoint as cu
import open_clip.utils.distributed as du
import open_clip.utils.logging as logging
import open_clip.utils.misc as misc
import numpy as np
import torch
from datasets import loader
from torchvision import transforms
from open_clip.utils.meters import EpochTimer, TrainMeter, ValMeter
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from binary_focal_loss import BinaryFocalLoss
import torch.distributed as dist
import matplotlib.pyplot as plt
from open_clip.model import get_cast_dtype
from open_clip.utils.env import checkpoint_pathmgr as pathmgr
from PIL import Image
import cv2

logger = logging.get_logger(__name__)

def _convert_to_rgb(image):
    return image.convert('RGB')


def _sync_cuda_if_available():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def _safe_metric(metric_fn, labels, scores):
    labels = np.asarray(labels).astype(np.uint8)
    scores = np.asarray(scores).astype(np.float64)
    if labels.size == 0 or scores.size == 0 or np.unique(labels).size < 2:
        return float("nan")
    return _safe_float(metric_fn(labels, scores))


def f1_score_max(y_true, y_score):
    y_true = np.asarray(y_true).astype(np.uint8)
    y_score = np.asarray(y_score).astype(np.float64)
    if y_true.size == 0 or y_score.size == 0 or np.unique(y_true).size < 2:
        return float("nan")
    precs, recs, _ = precision_recall_curve(y_true, y_score)
    f1s = 2 * precs * recs / (precs + recs + 1e-7)
    f1s = f1s[:-1]
    if f1s.size == 0:
        return float("nan")
    return _safe_float(f1s.max())


def _format_metric(value):
    value = _safe_float(value)
    if np.isnan(value):
        return "nan"
    return "{:.4f}".format(value)


def _prepare_patch_map(score_map):
    score_map = np.asarray(score_map, dtype=np.float32).squeeze()
    if score_map.ndim == 1:
        side = int(np.sqrt(score_map.size))
        if side * side == score_map.size:
            return score_map.reshape(side, side)
        return score_map.reshape(1, -1)
    if score_map.ndim == 3:
        return score_map[0]
    return score_map


def _read_image_shape(image_path):
    if image_path.lower().endswith(".npy"):
        image = np.load(image_path)
        return image.shape[:2]
    with Image.open(image_path) as image:
        width, height = image.size
    return height, width


def _resize_anomaly_map(score_map, image_shape):
    score_map = _prepare_patch_map(score_map)
    height, width = image_shape[:2]
    return cv2.resize(score_map, (width, height), interpolation=cv2.INTER_LINEAR).astype(np.float32)


def _json_parent_dir_name(json_path):
    if isinstance(json_path, (list, tuple)):
        if not json_path:
            raise ValueError("val_normal_json_path is empty")
        json_path = json_path[0]

    normalized_path = os.path.normpath(str(json_path))
    if os.path.isdir(normalized_path):
        result = os.path.basename(normalized_path)
    else:
        parent_dir = os.path.dirname(normalized_path)
        result = (
            os.path.basename(parent_dir)
            if parent_dir and parent_dir != os.curdir
            else os.path.splitext(os.path.basename(normalized_path))[0]
        )

    if not result:
        raise ValueError("Cannot infer directory from val_normal_json_path: {}".format(json_path))
    return result


def _get_result_dir(cfg):
    return os.path.join(
        cfg.OUTPUT_DIR,
        "test_results",
        _json_parent_dir_name(cfg.val_normal_json_path),
    )


def _infer_anomaly_type(image_path, label_value):
    parts = image_path.replace("\\", "/").split("/")
    if "test" in parts:
        idx = parts.index("test")
        if idx + 1 < len(parts):
            return parts[idx + 1]
    return "defect" if int(label_value) else "good"


def _safe_file_stem(image_path):
    stem = os.path.splitext(os.path.basename(image_path))[0]
    safe_chars = [ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem]
    return "".join(safe_chars).strip("_") or "sample"


def _save_tiff(path, anomaly_map):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    try:
        import tifffile as tiff
        tiff.imwrite(path, anomaly_map.astype(np.float32))
    except ImportError:
        Image.fromarray(anomaly_map.astype(np.float32)).save(path)


def _write_inference_time_csv(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    columns = ["ImagePath", "Class", "AnomalyType", "Label", "Time_s"]
    with open(path, "w", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _normalize_sample_type(sample_type):
    if isinstance(sample_type, bytes):
        return sample_type.decode("utf-8")
    return str(sample_type)


def _load_few_shot_bank(cfg):
    few_shot_dir = getattr(cfg, "few_shot_dir", "")
    if not few_shot_dir:
        return None
    if not os.path.isdir(few_shot_dir):
        raise FileNotFoundError("few_shot_dir does not exist or is not a directory: {}".format(few_shot_dir))

    few_shot_bank = {}
    for file_name in sorted(os.listdir(few_shot_dir)):
        if not file_name.lower().endswith(".pt"):
            continue
        class_name = os.path.splitext(file_name)[0]
        few_shot_path = os.path.join(few_shot_dir, file_name)
        few_shot_bank[class_name] = torch.load(few_shot_path, map_location="cpu")

    if not few_shot_bank:
        raise FileNotFoundError("No .pt files found in few_shot_dir: {}".format(few_shot_dir))
    return few_shot_bank


def _find_mask_path(image_path):
    normalized = image_path.replace("\\", "/")
    if "/test/" not in normalized:
        return None
    mask_path = normalized.replace("/test/", "/ground_truth/", 1)
    mask_dir = os.path.dirname(mask_path)
    if not os.path.isdir(mask_dir):
        return None
    stem = os.path.splitext(os.path.basename(mask_path))[0]
    for file_name in sorted(os.listdir(mask_dir)):
        file_stem, _ = os.path.splitext(file_name)
        if stem == file_stem or stem in file_stem:
            return os.path.join(mask_dir, file_name)
    return None


def _read_gt_mask(image_path, label_value, image_shape):
    if int(label_value) == 0:
        return np.zeros(image_shape[:2], dtype=np.uint8)

    mask_path = _find_mask_path(image_path)
    if mask_path is None:
        return None

    mask = np.asarray(Image.open(mask_path).convert("L"))
    mask = (mask > 0).astype(np.uint8)
    height, width = image_shape[:2]
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
        mask = (mask > 0).astype(np.uint8)
    return mask


def _trapz_with_limit(x, y, x_max):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    keep = x <= x_max
    if not np.any(keep):
        return 0.0
    x = x[keep]
    y = y[keep]
    if x[-1] < x_max:
        x = np.append(x, x_max)
        y = np.append(y, y[-1])
    if x.size < 2:
        return 0.0
    return _safe_float(np.trapz(y, x))


def compute_aupro(anomaly_maps, gt_maps, integration_limit=0.3):
    fp_changes = []
    pro_changes = []
    anomaly_scores = []
    num_ok_pixels = 0
    num_gt_regions = 0

    for anomaly_map, gt_map in zip(anomaly_maps, gt_maps):
        anomaly_map = np.asarray(anomaly_map, dtype=np.float32)
        gt_map = (np.asarray(gt_map) > 0).astype(np.uint8)
        num_labels, labels = cv2.connectedComponents(gt_map)

        ok_mask = labels == 0
        num_ok_pixels += int(np.sum(ok_mask))
        fp_change = np.zeros_like(gt_map, dtype=np.uint8)
        fp_change[ok_mask] = 1

        pro_change = np.zeros_like(gt_map, dtype=np.float64)
        for label_idx in range(1, num_labels):
            region_mask = labels == label_idx
            region_size = np.sum(region_mask)
            if region_size > 0:
                pro_change[region_mask] = 1.0 / region_size
                num_gt_regions += 1

        fp_changes.append(fp_change.ravel())
        pro_changes.append(pro_change.ravel())
        anomaly_scores.append(anomaly_map.ravel())

    if num_ok_pixels == 0 or num_gt_regions == 0:
        return float("nan")

    fp_changes = np.concatenate(fp_changes)
    pro_changes = np.concatenate(pro_changes)
    anomaly_scores = np.concatenate(anomaly_scores)
    sort_idxs = np.argsort(anomaly_scores)[::-1]
    anomaly_scores = anomaly_scores[sort_idxs]
    fp_changes = fp_changes[sort_idxs]
    pro_changes = pro_changes[sort_idxs]

    fprs = np.cumsum(fp_changes).astype(np.float64) / num_ok_pixels
    pros = np.cumsum(pro_changes) / num_gt_regions
    keep_mask = np.append(np.diff(anomaly_scores) != 0, True)
    fprs = np.concatenate(([0.0], np.clip(fprs[keep_mask], None, 1.0)))
    pros = np.concatenate(([0.0], np.clip(pros[keep_mask], None, 1.0)))
    return _trapz_with_limit(fprs, pros, integration_limit) / integration_limit


def evaluate_metrics(pr_sp, gt_sp, pr_px_maps=None, gt_px_maps=None):
    results = {
        "I-AUROC": _safe_metric(roc_auc_score, gt_sp, pr_sp),
        "I-AP": _safe_metric(average_precision_score, gt_sp, pr_sp),
        "I-F1_max": f1_score_max(gt_sp, pr_sp),
        "P-AUROC": float("nan"),
        "P-AP": float("nan"),
        "P-F1_max": float("nan"),
        "AUPRO": float("nan"),
    }

    if pr_px_maps and gt_px_maps:
        gt_px = np.concatenate([gt_map.ravel() for gt_map in gt_px_maps]).astype(np.uint8)
        pr_px = np.concatenate([pr_map.ravel() for pr_map in pr_px_maps]).astype(np.float64)
        results["P-AUROC"] = _safe_metric(roc_auc_score, gt_px, pr_px)
        results["P-AP"] = _safe_metric(average_precision_score, gt_px, pr_px)
        results["P-F1_max"] = f1_score_max(gt_px, pr_px)
        results["AUPRO"] = compute_aupro(pr_px_maps, gt_px_maps)

    return results


def print_metric_results(metric_results):
    print(
        "I-AUROC: {I-AUROC}, I-AP: {I-AP}, I-F1_max: {I-F1_max}, "
        "P-AUROC: {P-AUROC}, P-AP: {P-AP}, P-F1_max: {P-F1_max}, AUPRO: {AUPRO}".format(
            **{key: _format_metric(value) for key, value in metric_results.items()}
        )
    )


@torch.no_grad()
def eval_epoch(val_loader, model, cfg, tokenizer, normal_list, mode=None):
    """
    Evaluate the model on the val set.
    Args:
        val_loader (loader): data loader to provide validation data.
        model (model): model to evaluate the performance.
        val_meter (ValMeter): meter instance to record and calculate the metrics.
        cur_epoch (int): number of the current epoch of training.
        cfg (CfgNode): configs. Details can be found in
            open_clip/config/defaults.py
    """

    # Evaluation mode enabled. The running stats would not be updated.
    model.eval()

    total_label = []
    total_pred = []
    # Pixel-level metric accumulation is disabled to avoid retaining every
    # full-resolution anomaly map and ground-truth mask in memory.
    # gt_px_maps = []
    # pr_px_maps = []
    inference_time_rows = []
    sample_offset = 0
    result_dir = _get_result_dir(cfg)
    anomaly_map_root = os.path.join(result_dir, "anomaly_maps", "seed={}".format(cfg.RNG_SEED))

    for cur_iter, (inputs, types, labels) in enumerate(val_loader):
        if cfg.NUM_GPUS:
            labels = labels.cuda()

        _sync_cuda_if_available()
        start_time = time.time()
        preds, _, patch_maps = model(tokenizer, inputs, types, normal_list, return_map=True)
        _sync_cuda_if_available()
        batch_inference_time = time.time() - start_time

        preds_np = preds.detach().cpu().numpy().reshape(-1)
        labels_np = labels.detach().cpu().numpy().reshape(-1)
        total_pred.append(preds_np)
        total_label.append(labels_np)

        patch_maps_np = patch_maps.detach().cpu().numpy()
        batch_size = len(labels_np)
        batch_samples = val_loader.dataset.image[sample_offset: sample_offset + batch_size]
        sample_offset += batch_size
        per_sample_time = batch_inference_time / max(1, batch_size)

        for sample_idx, sample in enumerate(batch_samples):
            image_path = sample["image_path"]
            class_name = _normalize_sample_type(
                sample.get("type", types[sample_idx] if isinstance(types, (list, tuple)) else "unknown")
            )
            label_value = int(labels_np[sample_idx])
            score_map = patch_maps_np[sample_idx] if patch_maps_np.ndim > 1 else patch_maps_np
            image_shape = _read_image_shape(image_path)
            resized_map = _resize_anomaly_map(score_map, image_shape)
            anomaly_type = _infer_anomaly_type(image_path, label_value)
            tiff_path = os.path.join(
                anomaly_map_root,
                class_name,
                "test",
                anomaly_type,
                _safe_file_stem(image_path) + ".tiff",
            )
            _save_tiff(tiff_path, resized_map)

            inference_time_rows.append({
                "ImagePath": image_path,
                "Class": class_name,
                "AnomalyType": anomaly_type,
                "Label": label_value,
                "Time_s": "{:.5f}".format(per_sample_time),
            })

            # Pixel-level metrics are disabled. The anomaly map is still saved
            # above, but it is not retained in memory after this iteration.
            # gt_mask = _read_gt_mask(image_path, label_value, resized_map.shape)
            # if gt_mask is not None:
            #     pr_px_maps.append(resized_map)
            #     gt_px_maps.append(gt_mask)

    total_pred = np.concatenate(total_pred)
    total_label = np.concatenate(total_label)
    _write_inference_time_csv(os.path.join(result_dir, "inference_time.csv"), inference_time_rows)

    print("Predict " + mode + " set: ")
    # Do not pass pixel maps, so only image-level metrics are calculated.
    metric_results = evaluate_metrics(total_pred, total_label)
    print_metric_results(metric_results)

    return metric_results["I-AUROC"]

def aucPerformance(mse, labels, prt=True):
    roc_auc = _safe_metric(roc_auc_score, labels, mse)
    ap = _safe_metric(average_precision_score, labels, mse)
    if prt:
        print("AUC-ROC: {}, AUC-PR: {}".format(_format_metric(roc_auc), _format_metric(ap)))
    return roc_auc, ap;


def drawing(cfg, data, xlabel, ylabel, dir):
    plt.switch_backend('Agg')
    plt.figure()
    plt.plot(data, 'b', label='loss')
    plt.ylabel(ylabel)
    plt.xlabel(xlabel)
    plt.legend()
    plt.savefig(os.path.join(cfg.OUTPUT_DIR, dir))


def test(cfg, load=None, mode = None):
    """
    Perform testing on the pretrained model.
    Args:
        cfg (CfgNode): configs. Details can be found in open_clip/config/defaults.py
    """
    # Set up environment.
    du.init_distributed_training(cfg)
    # Set random seed from configs.
    np.random.seed(cfg.RNG_SEED)
    torch.manual_seed(cfg.RNG_SEED)

    # Setup logging format.
    logging.setup_logging(cfg.OUTPUT_DIR)
    device = torch.cuda.current_device()

    transform = transforms.Compose([
        transforms.Resize(size=240, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size=(240, 240)),
        _convert_to_rgb,
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.48145466, 0.4578275, 0.40821073), std=(0.26862954, 0.26130258, 0.27577711))
    ])

    cf = './open_clip/model_configs/ViT-B-16-plus-240.json'
    with open(cf, 'r') as f:
        model_cfg = json.load(f)
    embed_dim = model_cfg["embed_dim"]
    vision_cfg = model_cfg["vision_cfg"]
    text_cfg = model_cfg["text_cfg"]
    cast_dtype = get_cast_dtype('fp32')
    quick_gelu = False

    model = open_clip.model.InCTRL(cfg, embed_dim, vision_cfg, text_cfg, quick_gelu, cast_dtype=cast_dtype)
    model = model.cuda(device=device)

    cu.load_test_checkpoint(cfg, model)

    tokenizer = open_clip.get_tokenizer('ViT-B-16-plus-240')

    if load == None:
        load = loader.construct_loader(cfg, "test", transform)
        mode = "test"

    normal_list = _load_few_shot_bank(cfg)

    # Create meters.
    total_roc = eval_epoch(load, model, cfg, tokenizer, normal_list, mode)

    return total_roc
