"""
Unified training script for L²UWE and CTM on UFO-120 dataset.

Usage:
    python train_ufo120.py --config training_l2uwe.yml
    python train_ufo120.py --config training_ctm.yml
    python train_ufo120.py --config training_ctm.yml --epochs 5  (override)
"""

import os
import sys
import csv
import time
import random
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import torch.nn.functional as F
from tqdm import tqdm

import yaml
from dataset_ufo120 import UFO120Train, UFO120Val
from Networks.model import Net as CTMNet
from Networks.l2uwe_net import L2UWENet
import losses
import utils


def load_config(config_path):
    """Load YAML config as a dict with defaults."""
    defaults = {
        'GPU': [0],
        'VERBOSE': True,
        'MODEL': {'SESSION': 'model', 'TYPE': 'ctm'},
        'OPTIM': {
            'BATCH_SIZE': 1,
            'NUM_EPOCHS': 100,
            'LR_INITIAL': 1e-4,
            'LR_MIN': 1e-6,
        },
        'TRAINING': {
            'VAL_AFTER_EVERY': 1,
            'RESUME': False,
            'TRAIN_PS': 128,
            'VAL_PS': 128,
            'TRAIN_DIR': './datasets/UFO-120/train_val',
            'VAL_DIR': './datasets/UFO-120/train_val',
            'SAVE_DIR': './checkpoints',
            'GRAD_ACCUM': 4,
            'EARLY_STOP_PATIENCE': 10,
        },
    }

    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f)

    # Merge with defaults
    for key in defaults:
        if key not in cfg:
            cfg[key] = defaults[key]
        elif isinstance(defaults[key], dict):
            for subkey in defaults[key]:
                if subkey not in cfg[key]:
                    cfg[key][subkey] = defaults[key][subkey]

    return cfg


def torchPSNR(tar_img, prd_img):
    """Compute PSNR between two tensors (0-1 range)."""
    imdff = torch.clamp(prd_img, 0, 1) - torch.clamp(tar_img, 0, 1)
    rmse = (imdff ** 2).mean().sqrt()
    if rmse == 0:
        return torch.tensor(100.0)
    ps = 20 * torch.log10(torch.tensor(1.0) / rmse)
    return ps


def train_one_model(cfg, epoch_override=None):
    """Train a single model based on configuration."""

    # ---------- Setup ----------
    model_type = cfg['MODEL']['TYPE'].lower()
    session = cfg['MODEL']['SESSION']
    num_epochs = epoch_override if epoch_override else cfg['OPTIM']['NUM_EPOCHS']
    batch_size = cfg['OPTIM']['BATCH_SIZE']
    lr_initial = float(cfg['OPTIM']['LR_INITIAL'])
    lr_min = float(cfg['OPTIM']['LR_MIN'])
    train_ps = cfg['TRAINING']['TRAIN_PS']
    val_ps = cfg['TRAINING']['VAL_PS']
    val_every = cfg['TRAINING']['VAL_AFTER_EVERY']
    grad_accum = cfg['TRAINING'].get('GRAD_ACCUM', 4)
    patience = cfg['TRAINING'].get('EARLY_STOP_PATIENCE', 10)

    model_dir = os.path.join(cfg['TRAINING']['SAVE_DIR'], session)
    os.makedirs(model_dir, exist_ok=True)

    # GPU
    gpus = ','.join([str(i) for i in cfg['GPU']])
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n{'='*60}")
    print(f"  Training {session} ({model_type.upper()}) on {device}")
    print(f"  Epochs: {num_epochs} | BS: {batch_size} x {grad_accum} accum")
    print(f"  Patch: {train_ps} | LR: {lr_initial}")
    print(f"{'='*60}\n")

    # ---------- Seeds ----------
    random.seed(1234)
    np.random.seed(1234)
    torch.manual_seed(1234)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(1234)
        torch.backends.cudnn.benchmark = True

    # ---------- Model ----------
    if model_type == 'ctm':
        model = CTMNet()
    elif model_type == 'l2uwe':
        model = L2UWENet()
    else:
        raise ValueError(f"Unknown model type: {model_type}")

    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {total_params:,}")

    # ---------- Optimizer & Scheduler ----------
    optimizer = optim.Adam(model.parameters(), lr=lr_initial, betas=(0.9, 0.999), eps=1e-8)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=lr_min)

    # ---------- Loss ----------
    criterion_char = losses.CharbonnierLoss().to(device)
    criterion_edge = losses.EdgeLoss().to(device)

    # VGG loss — skip if CUDA not available (CPU fallback)
    use_vgg = torch.cuda.is_available()
    if use_vgg:
        try:
            criterion_vgg = losses.VggLoss().to(device)
        except Exception as e:
            print(f"Warning: VGG loss unavailable ({e}), using Charbonnier only")
            use_vgg = False

    # ---------- AMP Scaler ----------
    scaler = GradScaler()

    # ---------- Data ----------
    train_dir = cfg['TRAINING']['TRAIN_DIR']
    val_dir = cfg['TRAINING']['VAL_DIR']

    train_dataset = UFO120Train(train_dir, patch_size=train_ps)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=2, drop_last=False, pin_memory=True)

    val_dataset = UFO120Val(val_dir, patch_size=val_ps)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False,
                            num_workers=2, drop_last=False, pin_memory=True)

    # ---------- Resume ----------
    start_epoch = 1
    best_psnr = 0.0
    best_epoch = 0

    if cfg['TRAINING']['RESUME']:
        ckpt_path = os.path.join(model_dir, 'model_latest.pth')
        if os.path.exists(ckpt_path):
            checkpoint = torch.load(ckpt_path, map_location=device)
            model.load_state_dict(checkpoint['state_dict'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            start_epoch = checkpoint['epoch'] + 1
            best_psnr = checkpoint.get('best_psnr', 0.0)
            best_epoch = checkpoint.get('best_epoch', 0)
            for _ in range(1, start_epoch):
                scheduler.step()
            print(f"Resumed from epoch {start_epoch - 1}, best PSNR: {best_psnr:.4f}")

    # ---------- CSV Log ----------
    csv_path = os.path.join(model_dir, 'training_log.csv')
    csv_exists = os.path.exists(csv_path) and cfg['TRAINING']['RESUME']
    csv_file = open(csv_path, 'a' if csv_exists else 'w', newline='', encoding='utf-8')
    csv_writer = csv.writer(csv_file)
    if not csv_exists:
        csv_writer.writerow(['epoch', 'train_loss', 'val_psnr', 'lr', 'time_sec'])

    # ---------- Training Loop ----------
    no_improve = 0
    total_train_time = 0.0

    print(f"==> Start Epoch {start_epoch}, End Epoch {num_epochs}")
    print(f"==> Train: {len(train_dataset)} samples, Val: {len(val_dataset)} samples")

    for epoch in range(start_epoch, num_epochs + 1):
        epoch_start = time.time()
        epoch_loss = []

        model.train()
        optimizer.zero_grad()

        for i, data in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs}", leave=False)):
            target = data[0].to(device)
            input_ = data[1].to(device)

            with autocast():
                restored = model(input_)

                if model_type == 'ctm':
                    # Multi-scale loss (original CTM training)
                    target2 = F.interpolate(target, scale_factor=0.5, mode='bilinear', align_corners=False)
                    target4 = F.interpolate(target, scale_factor=0.25, mode='bilinear', align_corners=False)

                    loss_e4 = criterion_edge(restored[0], target4)
                    loss_e2 = criterion_edge(restored[1], target2)
                    loss_e1 = criterion_edge(restored[2], target)

                    if use_vgg:
                        loss_v4 = criterion_vgg(restored[0], target4)
                        loss_v2 = criterion_vgg(restored[1], target2)
                        loss_v1 = criterion_vgg(restored[2], target)
                        loss4 = loss_e4 + 0.05 * loss_v4
                        loss2 = loss_e2 + 0.05 * loss_v2
                        loss1 = loss_e1 + 0.05 * loss_v1
                    else:
                        loss4 = loss_e4
                        loss2 = loss_e2
                        loss1 = loss_e1

                    loss = loss1 + loss2 + loss4

                else:
                    # L²UWE: single-scale Charbonnier + VGG
                    loss = criterion_char(restored[0], target)
                    if use_vgg:
                        loss = loss + 0.04 * criterion_vgg(restored[0], target)

                loss = loss / grad_accum

            # Mixed precision backward
            scaler.scale(loss).backward()

            if (i + 1) % grad_accum == 0 or (i + 1) == len(train_loader):
                # Gradient clipping
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            epoch_loss.append(loss.item() * grad_accum)

        # NaN check
        avg_loss = np.mean(epoch_loss)
        if np.isnan(avg_loss):
            print(f"[!] NaN loss at epoch {epoch}. Stopping.")
            break

        elapsed = time.time() - epoch_start
        total_train_time += elapsed
        current_lr = optimizer.param_groups[0]['lr']

        # ---------- Validation ----------
        val_psnr = 0.0
        if epoch % val_every == 0:
            model.eval()
            psnr_sum = 0.0
            val_count = 0

            with torch.no_grad():
                for data_val in val_loader:
                    target = data_val[0].to(device)
                    input_ = data_val[1].to(device)

                    with autocast():
                        restored = model(input_)

                    # Use final scale output
                    out_idx = 2 if model_type == 'ctm' else 0
                    psnr_val = torchPSNR(restored[out_idx], target)
                    psnr_sum += psnr_val.item()
                    val_count += 1

            val_psnr = psnr_sum / max(val_count, 1)

            if val_psnr > best_psnr:
                best_psnr = val_psnr
                best_epoch = epoch
                no_improve = 0
                torch.save({
                    'epoch': epoch,
                    'state_dict': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_psnr': best_psnr,
                    'best_epoch': best_epoch,
                }, os.path.join(model_dir, 'model_best.pth'))
            else:
                no_improve += 1

            print(f"[Epoch {epoch}] Loss: {avg_loss:.4f} | PSNR: {val_psnr:.4f} | "
                  f"Best: {best_psnr:.4f} (ep {best_epoch}) | LR: {current_lr:.6f} | "
                  f"Time: {elapsed:.1f}s")
        else:
            print(f"[Epoch {epoch}] Loss: {avg_loss:.4f} | LR: {current_lr:.6f} | Time: {elapsed:.1f}s")

        # Log to CSV
        csv_writer.writerow([epoch, f"{avg_loss:.6f}", f"{val_psnr:.4f}", f"{current_lr:.8f}", f"{elapsed:.2f}"])
        csv_file.flush()

        # Save latest
        torch.save({
            'epoch': epoch,
            'state_dict': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'best_psnr': best_psnr,
            'best_epoch': best_epoch,
        }, os.path.join(model_dir, 'model_latest.pth'))

        scheduler.step()

        # Early stopping
        if no_improve >= patience:
            print(f"\n[!] Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
            break

    csv_file.close()

    print(f"\n{'='*60}")
    print(f"  {session} Training Complete")
    print(f"  Best PSNR: {best_psnr:.4f} at epoch {best_epoch}")
    print(f"  Total training time: {total_train_time:.1f}s ({total_train_time/60:.1f} min)")
    print(f"  Checkpoints: {model_dir}")
    print(f"{'='*60}\n")

    return {
        'session': session,
        'model_type': model_type,
        'best_psnr': best_psnr,
        'best_epoch': best_epoch,
        'total_time': total_train_time,
    }


def main():
    parser = argparse.ArgumentParser(description='Train L2UWE or CTM on UFO-120')
    parser.add_argument('--config', type=str, required=True, help='Path to YAML config')
    parser.add_argument('--epochs', type=int, default=None, help='Override number of epochs')
    args = parser.parse_args()

    cfg = load_config(args.config)
    result = train_one_model(cfg, epoch_override=args.epochs)

    print("\nTraining Result:")
    print(f"  Model: {result['session']} ({result['model_type'].upper()})")
    print(f"  Best PSNR: {result['best_psnr']:.4f} (epoch {result['best_epoch']})")
    print(f"  Time: {result['total_time']:.1f}s")


if __name__ == '__main__':
    main()
