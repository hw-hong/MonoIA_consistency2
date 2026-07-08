"""
"Collusion" check for the cross-focal consistency loss.

Question this answers: when consistency_loss_coef is increased, does the model's
pred_3d_dim / pred_angle actually get closer to GT, or do the two focal views (A, B)
just converge toward each other while drifting away from GT ("colluding")?

For each matched object pair (same physical object, visible in both focal renders A/B):
  - dim_diff_AB   / angle_diff_AB   : how close A and B are to each other (what the
                                       training loss itself optimizes)
  - dim_err_A/B   / angle_err_A/B   : how close A and B each are to the real GT
                                       (what we actually care about)

If dim_diff_AB / angle_diff_AB improves across checkpoints while dim_err / angle_err
does not, that is the collusion signature.

Usage:
    python debug/check_collusion.py --config config/monoia_10.yaml \
        --ckpt coef0.5=/path/to/checkpoint_best.pth \
        --ckpt coef1.0=/path/to/checkpoint_best.pth \
        --ckpt coef3.0=/path/to/checkpoint_best.pth \
        --max_batches 200

Notes:
  - Reuses the exact matching / decoding logic from lib.helpers.trainer_helper
    (decode_angle_soft, angle_l1_wrap) so results are directly comparable to the
    consistency_log.csv numbers already collected during training.
  - Only the KITTI *train* split supports paired (A, B) focal sampling in this
    codebase (lib/datasets/kitti/kitti_dataset.py), so this script evaluates on
    train (data_augmentation=False, shuffle=False) rather than val. This still
    directly answers the collusion question (is the loss doing what it claims to
    do on the data it is computed on) even though it is not a held-out set.
  - No existing source files are modified; this script only imports from them.
"""

import os
import sys
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)

import yaml

from lib.helpers.model_helper import build_model
from lib.helpers.save_helper import load_checkpoint
from lib.helpers.utils_helper import create_logger
from lib.datasets.kitti.kitti_dataset import KITTI_Dataset
from lib.helpers.dataloader_helper import paired_collate_fn
from lib.datasets.utils import class2angle
from lib.helpers.trainer_helper import decode_angle_soft, angle_l1_wrap

SEED = 1234


def prepare_targets(targets, batch_size):
    """Copied verbatim from Trainer.prepare_targets (lib/helpers/trainer_helper.py)
    so this script does not need to instantiate a full Trainer."""
    targets_list = []
    mask = targets['mask_2d']
    key_list = ['labels', 'boxes', 'calibs', 'depth', 'size_3d', 'heading_bin', 'heading_res', 'boxes_3d']
    for bz in range(batch_size):
        target_dict = {}
        for key, val in targets.items():
            if key in key_list:
                target_dict[key] = val[bz][mask[bz]]
            if key in ("depth_map", "target_focals", "obj_region"):
                target_dict[key] = val[bz]
        targets_list.append(target_dict)
    return targets_list


def build_paired_train_loader(dataset_cfg, batch_size, num_workers):
    cfg = dict(dataset_cfg)
    cfg["use_consistency_loss"] = True
    dataset = KITTI_Dataset(split=cfg["train_split"], cfg=cfg, data_augmentation=False)
    loader = DataLoader(dataset=dataset,
                         batch_size=batch_size,
                         num_workers=num_workers,
                         shuffle=False,
                         pin_memory=False,
                         drop_last=False,
                         collate_fn=paired_collate_fn)
    return loader


@torch.no_grad()
def evaluate_checkpoint(model, loss, loader, device, max_batches, label):
    model.eval()

    dim_diff_ab, angle_diff_ab, depth_diff_ab = [], [], []
    dim_err, angle_err, depth_err = [], [], []
    num_pairs_total = 0

    for batch_idx, ((inputs_A, calibs_A, targets_A_raw, info_A),
                     (inputs_B, calibs_B, targets_B_raw, info_B)) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        inputs_A, calibs_A = inputs_A.to(device), calibs_A.to(device)
        inputs_B, calibs_B = inputs_B.to(device), calibs_B.to(device)
        for k in targets_A_raw:
            targets_A_raw[k] = targets_A_raw[k].to(device)
        for k in targets_B_raw:
            targets_B_raw[k] = targets_B_raw[k].to(device)

        img_sizes_A = targets_A_raw['img_size']
        img_sizes_B = targets_B_raw['img_size']
        mask_2d_A = targets_A_raw['mask_2d']
        mask_2d_B = targets_B_raw['mask_2d']

        batch_size = mask_2d_A.shape[0]
        targets_A_list = prepare_targets(targets_A_raw, batch_size)
        targets_B_list = prepare_targets(targets_B_raw, batch_size)

        outputs_A = model(inputs_A, calibs_A, targets_A_raw, img_sizes_A, dn_args=None)
        outputs_B = model(inputs_B, calibs_B, targets_B_raw, img_sizes_B, dn_args=None)

        indices_A = loss.matcher(outputs_A, targets_A_list, group_num=1)
        indices_B = loss.matcher(outputs_B, targets_B_list, group_num=1)

        for b in range(batch_size):
            raw_A = mask_2d_A[b].nonzero(as_tuple=False).view(-1).cpu().numpy()
            raw_B = mask_2d_B[b].nonzero(as_tuple=False).view(-1).cpu().numpy()
            if len(raw_A) == 0 or len(raw_B) == 0:
                continue
            common_raw = np.intersect1d(raw_A, raw_B)
            if len(common_raw) == 0:
                continue

            src_A, tgt_A = indices_A[b]
            src_B, tgt_B = indices_B[b]
            tgt_A_np = tgt_A.cpu().numpy()
            tgt_B_np = tgt_B.cpu().numpy()

            for raw_idx in common_raw:
                pos_in_A = int((raw_A == raw_idx).nonzero()[0][0])
                pos_in_B = int((raw_B == raw_idx).nonzero()[0][0])

                match_A = (tgt_A_np == pos_in_A).nonzero()[0]
                match_B = (tgt_B_np == pos_in_B).nonzero()[0]
                if len(match_A) == 0 or len(match_B) == 0:
                    continue

                query_A = src_A[match_A[0]].item()
                query_B = src_B[match_B[0]].item()

                # --- dimension: A-B agreement vs GT error ---
                dim_A = outputs_A['pred_3d_dim'][b, query_A]
                dim_B = outputs_B['pred_3d_dim'][b, query_B]
                gt_dim_A = targets_A_list[b]['size_3d'][pos_in_A]
                gt_dim_B = targets_B_list[b]['size_3d'][pos_in_B]

                dim_diff_ab.append((dim_A - dim_B).abs().mean().item())
                dim_err.append((dim_A - gt_dim_A).abs().mean().item())
                dim_err.append((dim_B - gt_dim_B).abs().mean().item())

                # --- angle: A-B agreement vs GT error ---
                angle_A = decode_angle_soft(outputs_A['pred_angle'][b, query_A])
                angle_B = decode_angle_soft(outputs_B['pred_angle'][b, query_B])

                gt_cls_A = int(targets_A_list[b]['heading_bin'][pos_in_A].item())
                gt_res_A = float(targets_A_list[b]['heading_res'][pos_in_A].item())
                gt_angle_A = class2angle(gt_cls_A, gt_res_A, to_label_format=True)

                gt_cls_B = int(targets_B_list[b]['heading_bin'][pos_in_B].item())
                gt_res_B = float(targets_B_list[b]['heading_res'][pos_in_B].item())
                gt_angle_B = class2angle(gt_cls_B, gt_res_B, to_label_format=True)

                gt_angle_A_t = torch.tensor(gt_angle_A, device=angle_A.device, dtype=angle_A.dtype)
                gt_angle_B_t = torch.tensor(gt_angle_B, device=angle_B.device, dtype=angle_B.dtype)

                angle_diff_ab.append(angle_l1_wrap(angle_A, angle_B).item())
                angle_err.append(angle_l1_wrap(angle_A, gt_angle_A_t).item())
                angle_err.append(angle_l1_wrap(angle_B, gt_angle_B_t).item())

                # --- depth (location): A-B agreement vs GT error ---
                # pred_depth is [..., 2] = (depth_mean, log_variance); GT depth is [1]
                depth_A = outputs_A['pred_depth'][b, query_A][0]
                depth_B = outputs_B['pred_depth'][b, query_B][0]
                gt_depth_A = targets_A_list[b]['depth'][pos_in_A].squeeze()
                gt_depth_B = targets_B_list[b]['depth'][pos_in_B].squeeze()

                depth_diff_ab.append((depth_A - depth_B).abs().item())
                depth_err.append((depth_A - gt_depth_A).abs().item())
                depth_err.append((depth_B - gt_depth_B).abs().item())

                num_pairs_total += 1

    result = {
        'label': label,
        'num_pairs': num_pairs_total,
        'dim_diff_AB': float(np.mean(dim_diff_ab)) if dim_diff_ab else float('nan'),
        'angle_diff_AB': float(np.mean(angle_diff_ab)) if angle_diff_ab else float('nan'),
        'dim_err_vs_GT': float(np.mean(dim_err)) if dim_err else float('nan'),
        'angle_err_vs_GT': float(np.mean(angle_err)) if angle_err else float('nan'),
        'depth_diff_AB': float(np.mean(depth_diff_ab)) if depth_diff_ab else float('nan'),
        'depth_err_vs_GT': float(np.mean(depth_err)) if depth_err else float('nan'),
    }
    return result


# ================= edit these directly, no CLI =================
CONFIG_PATH = os.path.join(ROOT_DIR, "config", "monoia_10.yaml")

CKPTS = {
    "coef0.0": "/nas2/data/heewon.hong/MonoIA_consistency/outputs/monoia_car/monoia_car444_2026-07-07_13-23-56_535_pid659425/checkpoint_best.pth",
    "coef0.5": "/nas2/data/heewon.hong/MonoIA_consistency/outputs/monoia_car/monoia_car444_2026-07-05_17-39-49_488_pid33003/checkpoint_best.pth",
    "coef1.0": "/nas2/data/heewon.hong/MonoIA_consistency/outputs/monoia_car/monoia_car444_2026-07-05_17-41-43_493_pid33542/checkpoint_best.pth",
    "coef3.0": "/nas2/data/heewon.hong/MonoIA_consistency/outputs/monoia_car/monoia_car444_2026-07-07_15-38-49_308_pid694318/checkpoint_best.pth",
}

MAX_BATCHES = 200   # limit number of batches per checkpoint (speed); set to None for full pass
BATCH_SIZE = 8
NUM_WORKERS = 4
# ==================================================================

cfg = yaml.load(open(CONFIG_PATH, "r"), Loader=yaml.Loader)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

logger = create_logger(os.path.join(BASE_DIR, "check_collusion.log"))

for label, path in CKPTS.items():
    assert os.path.exists(path), f"checkpoint not found: {path}"

model, loss = build_model(cfg["model"])
model = model.to(device)

results = []
for label, ckpt_path in CKPTS.items():
    # reset seed so every checkpoint sees the exact same sequence of
    # (image, focal_A, focal_B) samples -> fair matched comparison
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    loader = build_paired_train_loader(cfg["dataset"], BATCH_SIZE, NUM_WORKERS)

    load_checkpoint(model=model, optimizer=None, filename=ckpt_path, map_location=device, logger=logger)

    res = evaluate_checkpoint(model, loss, loader, device, MAX_BATCHES, label)
    results.append(res)
    logger.info(f"[{label}] {res}")

print("\n=== Collusion check summary ===")
header = (f"{'label':<12} {'num_pairs':>10} {'dim_diff_AB':>12} {'dim_err_vs_GT':>14} "
          f"{'angle_diff_AB':>14} {'angle_err_vs_GT':>16} {'depth_diff_AB':>14} {'depth_err_vs_GT':>16}")
print(header)
for r in results:
    print(f"{r['label']:<12} {r['num_pairs']:>10} {r['dim_diff_AB']:>12.4f} {r['dim_err_vs_GT']:>14.4f} "
          f"{r['angle_diff_AB']:>14.4f} {r['angle_err_vs_GT']:>16.4f} "
          f"{r['depth_diff_AB']:>14.4f} {r['depth_err_vs_GT']:>16.4f}")
