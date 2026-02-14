"""
Evaluation script for comparing L²UWE and CTM on UFO-120 test set.

Computes: PSNR, SSIM, LPIPS, FSIM, UICM, UIQM
Saves per-method CSV and a final comparison table.

Usage:
    python evaluate_ufo120.py
    python evaluate_ufo120.py --l2uwe_weights ./checkpoints/UFO120_L2UWE/model_best.pth
                              --ctm_weights ./checkpoints/UFO120_CTM/model_best.pth
"""

import os
import sys
import csv
import time
import argparse
import warnings
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as compute_psnr
from skimage.metrics import structural_similarity as compute_ssim
from tqdm import tqdm

from dataset_ufo120 import UFO120Test
from Networks.model import Net as CTMNet
from Networks.l2uwe_net import L2UWENet


# ─────────────────────────────────────────────────────────
# LPIPS (lazy import, graceful fallback)
# ─────────────────────────────────────────────────────────
def get_lpips_fn(device):
    """Try to load LPIPS. Return function or None."""
    try:
        import lpips
        loss_fn = lpips.LPIPS(net='alex').to(device)
        loss_fn.eval()

        def compute_lpips(img1, img2):
            """img1, img2: numpy HWC uint8 [0,255]"""
            t1 = torch.from_numpy(img1).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
            t2 = torch.from_numpy(img2).permute(2, 0, 1).unsqueeze(0).float() / 127.5 - 1.0
            with torch.no_grad():
                return loss_fn(t1.to(device), t2.to(device)).item()

        return compute_lpips
    except ImportError:
        print("[WARN] lpips not installed. LPIPS will be N/A. Install: pip install lpips")
        return None


# ─────────────────────────────────────────────────────────
# FSIM (Feature Similarity Index)
# ─────────────────────────────────────────────────────────
def _gradient_magnitude(img_gray):
    """Compute gradient magnitude using Sobel filters."""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float64)
    sobel_y = sobel_x.T
    from scipy.ndimage import convolve
    gx = convolve(img_gray, sobel_x)
    gy = convolve(img_gray, sobel_y)
    return np.sqrt(gx**2 + gy**2)


def compute_fsim(img1, img2):
    """
    Simplified FSIM between two RGB uint8 images.
    Based on gradient magnitude similarity.
    """
    try:
        from scipy.ndimage import convolve
    except ImportError:
        return float('nan')

    # Convert to grayscale float
    g1 = np.mean(img1.astype(np.float64), axis=2)
    g2 = np.mean(img2.astype(np.float64), axis=2)

    gm1 = _gradient_magnitude(g1)
    gm2 = _gradient_magnitude(g2)

    T1 = 0.85
    T2 = 160.0

    # Gradient magnitude similarity
    S_g = (2 * gm1 * gm2 + T2) / (gm1**2 + gm2**2 + T2)

    # Luminance similarity
    S_l = (2 * g1 * g2 + T1) / (g1**2 + g2**2 + T1)

    S = S_g * S_l
    weight = np.maximum(gm1, gm2)

    if weight.sum() == 0:
        return 1.0
    return float(np.sum(S * weight) / np.sum(weight))


# ─────────────────────────────────────────────────────────
# UICM (Underwater Image Colorfulness Measure)
# ─────────────────────────────────────────────────────────
def compute_uicm(img):
    """UICM for a single RGB uint8 image."""
    img = img.astype(np.float64)
    R, G, B = img[:,:,0], img[:,:,1], img[:,:,2]

    rg = R - G
    yb = 0.5 * (R + G) - B

    sigma_rg = np.std(rg)
    sigma_yb = np.std(yb)
    mu_rg = np.mean(rg)
    mu_yb = np.mean(yb)

    return -0.0268 * np.sqrt(mu_rg**2 + mu_yb**2) + 0.1586 * np.sqrt(sigma_rg**2 + sigma_yb**2)


# ─────────────────────────────────────────────────────────
# UISM (Underwater Image Sharpness Measure)
# ─────────────────────────────────────────────────────────
def _eme(channel, block_size=8):
    """EME (Enhancement Measure Estimation) for a single channel."""
    h, w = channel.shape
    n_h = h // block_size
    n_w = w // block_size
    if n_h == 0 or n_w == 0:
        return 0.0

    eme_val = 0.0
    for i in range(n_h):
        for j in range(n_w):
            block = channel[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size]
            bmax = block.max()
            bmin = block.min()
            if bmin > 0 and bmax > 0:
                eme_val += 20.0 * math.log(bmax / (bmin + 1e-10))

    return eme_val / (n_h * n_w)


def compute_uism(img):
    """UISM using EME on Sobel-filtered image."""
    try:
        from scipy.ndimage import sobel
    except ImportError:
        return float('nan')

    img = img.astype(np.float64)
    uism_val = 0.0
    lambdas = [0.299, 0.587, 0.114]

    for c in range(3):
        edge = np.sqrt(sobel(img[:,:,c], axis=0)**2 + sobel(img[:,:,c], axis=1)**2)
        uism_val += lambdas[c] * _eme(edge)

    return uism_val


# ─────────────────────────────────────────────────────────
# UIConM (Underwater Image Contrast Measure)
# ─────────────────────────────────────────────────────────
def compute_uiconm(img, block_size=8):
    """UIConM using logAMEE."""
    gray = np.mean(img.astype(np.float64), axis=2)
    h, w = gray.shape
    n_h = h // block_size
    n_w = w // block_size
    if n_h == 0 or n_w == 0:
        return 0.0

    val = 0.0
    for i in range(n_h):
        for j in range(n_w):
            block = gray[i*block_size:(i+1)*block_size, j*block_size:(j+1)*block_size]
            bmax = block.max()
            bmin = block.min()
            top = bmax - bmin
            bot = bmax + bmin + 1e-10
            alpha = top / bot
            if alpha > 0:
                val += alpha * math.log(alpha + 1e-10)

    return val / (n_h * n_w)


# ─────────────────────────────────────────────────────────
# UIQM (Underwater Image Quality Measure)
# ─────────────────────────────────────────────────────────
def compute_uiqm(img):
    """UIQM = c1*UICM + c2*UISM + c3*UIConM"""
    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    uicm = compute_uicm(img)
    uism = compute_uism(img)
    uiconm = compute_uiconm(img)
    return c1 * uicm + c2 * uism + c3 * uiconm


# ─────────────────────────────────────────────────────────
# Inference helper
# ─────────────────────────────────────────────────────────
def pad_to_multiple(img_tensor, multiple=16):
    """Pad tensor so H,W are multiples of `multiple`. Returns padded tensor and original size."""
    _, _, h, w = img_tensor.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h > 0 or pad_w > 0:
        img_tensor = F.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')
    return img_tensor, h, w


def run_inference(model, input_tensor, model_type, device):
    """Run inference and return enhanced image as uint8 numpy HWC."""
    input_tensor = input_tensor.unsqueeze(0).to(device)
    input_padded, orig_h, orig_w = pad_to_multiple(input_tensor, 16)

    with torch.no_grad():
        with autocast():
            outputs = model(input_padded)

    # Get final-scale output
    out_idx = 2 if model_type == 'ctm' else 0
    restored = torch.clamp(outputs[out_idx], 0, 1)
    restored = restored[:, :, :orig_h, :orig_w]
    restored = restored.squeeze(0).permute(1, 2, 0).cpu().numpy()
    restored = (restored * 255.0).astype(np.uint8)
    return restored


# ─────────────────────────────────────────────────────────
# Main evaluation
# ─────────────────────────────────────────────────────────
def evaluate_model(model, model_type, test_dataset, device, lpips_fn=None):
    """Evaluate model on test set, return list of per-image metrics."""
    model.eval()
    results = []

    for idx in tqdm(range(len(test_dataset)), desc=f"Evaluating {model_type.upper()}"):
        inp_tensor, tar_tensor, filename = test_dataset[idx]

        # Run inference
        enhanced = run_inference(model, inp_tensor, model_type, device)

        # Ground truth to uint8 numpy
        gt = tar_tensor.permute(1, 2, 0).numpy()
        gt = (gt * 255.0).astype(np.uint8)

        # Resize enhanced to match GT if needed
        if enhanced.shape[:2] != gt.shape[:2]:
            enhanced = np.array(Image.fromarray(enhanced).resize(
                (gt.shape[1], gt.shape[0]), Image.BICUBIC))

        # Compute metrics
        psnr = compute_psnr(gt, enhanced, data_range=255)
        ssim = compute_ssim(gt, enhanced, data_range=255, channel_axis=2)
        lpips_val = lpips_fn(gt, enhanced) if lpips_fn else float('nan')
        fsim = compute_fsim(gt, enhanced)
        uicm = compute_uicm(enhanced)
        uiqm = compute_uiqm(enhanced)

        results.append({
            'filename': filename,
            'PSNR': psnr,
            'SSIM': ssim,
            'LPIPS': lpips_val,
            'FSIM': fsim,
            'UICM': uicm,
            'UIQM': uiqm,
        })

        # Free GPU memory
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    return results


def save_metrics_csv(results, csv_path):
    """Save per-image metrics to CSV."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'PSNR', 'SSIM', 'LPIPS', 'FSIM', 'UICM', 'UIQM'])
        writer.writeheader()
        for row in results:
            writer.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in row.items()})


def compute_averages(results):
    """Compute mean of all metrics."""
    metrics = ['PSNR', 'SSIM', 'LPIPS', 'FSIM', 'UICM', 'UIQM']
    avgs = {}
    for m in metrics:
        vals = [r[m] for r in results if not (isinstance(r[m], float) and math.isnan(r[m]))]
        avgs[m] = np.mean(vals) if vals else float('nan')
    return avgs


def main():
    parser = argparse.ArgumentParser(description='Evaluate L2UWE and CTM on UFO-120 test set')
    parser.add_argument('--test_dir', type=str, default='./datasets/UFO-120/TEST',
                        help='Path to test directory')
    parser.add_argument('--l2uwe_weights', type=str,
                        default='./checkpoints/UFO120_L2UWE/model_best.pth',
                        help='Path to L2UWE best checkpoint')
    parser.add_argument('--ctm_weights', type=str,
                        default='./checkpoints/UFO120_CTM/model_best.pth',
                        help='Path to CTM best checkpoint')
    parser.add_argument('--output_dir', type=str, default='./evaluation/UFO120',
                        help='Output directory for metrics')
    parser.add_argument('--gpu', type=str, default='0', help='GPU device ID')
    args = parser.parse_args()

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Load test dataset
    test_dataset = UFO120Test(args.test_dir)
    print(f"Test samples: {len(test_dataset)}")

    # LPIPS function
    lpips_fn = get_lpips_fn(device)

    os.makedirs(args.output_dir, exist_ok=True)
    all_avgs = {}

    # ── Evaluate L²UWE ──
    if os.path.exists(args.l2uwe_weights):
        print(f"\n{'='*60}")
        print(f"  Evaluating L²UWE")
        print(f"  Weights: {args.l2uwe_weights}")
        print(f"{'='*60}")

        model_l2uwe = L2UWENet().to(device)
        ckpt = torch.load(args.l2uwe_weights, map_location=device)
        model_l2uwe.load_state_dict(ckpt['state_dict'])

        t0 = time.time()
        results_l2uwe = evaluate_model(model_l2uwe, 'l2uwe', test_dataset, device, lpips_fn)
        t_l2uwe = time.time() - t0

        save_metrics_csv(results_l2uwe, os.path.join(args.output_dir, 'metrics_L2UWE.csv'))
        avgs_l2uwe = compute_averages(results_l2uwe)
        all_avgs['L²UWE'] = avgs_l2uwe

        print(f"  L²UWE evaluation time: {t_l2uwe:.1f}s")
        del model_l2uwe
        torch.cuda.empty_cache()
    else:
        print(f"[SKIP] L²UWE weights not found: {args.l2uwe_weights}")

    # ── Evaluate CTM ──
    if os.path.exists(args.ctm_weights):
        print(f"\n{'='*60}")
        print(f"  Evaluating CTM")
        print(f"  Weights: {args.ctm_weights}")
        print(f"{'='*60}")

        model_ctm = CTMNet().to(device)
        ckpt = torch.load(args.ctm_weights, map_location=device)
        model_ctm.load_state_dict(ckpt['state_dict'])

        t0 = time.time()
        results_ctm = evaluate_model(model_ctm, 'ctm', test_dataset, device, lpips_fn)
        t_ctm = time.time() - t0

        save_metrics_csv(results_ctm, os.path.join(args.output_dir, 'metrics_CTM.csv'))
        avgs_ctm = compute_averages(results_ctm)
        all_avgs['CTM'] = avgs_ctm

        print(f"  CTM evaluation time: {t_ctm:.1f}s")
        del model_ctm
        torch.cuda.empty_cache()
    else:
        print(f"[SKIP] CTM weights not found: {args.ctm_weights}")

    # ── Comparison Table ──
    if len(all_avgs) > 0:
        metrics = ['PSNR', 'SSIM', 'LPIPS', 'FSIM', 'UICM', 'UIQM']
        # Higher is better for all except LPIPS (lower is better)
        higher_better = {'PSNR': True, 'SSIM': True, 'LPIPS': False,
                         'FSIM': True, 'UICM': True, 'UIQM': True}

        print(f"\n{'='*80}")
        print(f"  FINAL COMPARISON TABLE")
        print(f"{'='*80}")

        # Header
        header = f"{'Method':<10}"
        for m in metrics:
            header += f" | {m:>8}"
        print(header)
        print("-" * len(header))

        # Rows
        for method, avgs in all_avgs.items():
            row = f"{method:<10}"
            for m in metrics:
                val = avgs.get(m, float('nan'))
                row += f" | {val:>8.4f}"
            print(row)

        # Better highlights
        if len(all_avgs) == 2:
            methods = list(all_avgs.keys())
            print("\n  Better method per metric:")
            for m in metrics:
                v0 = all_avgs[methods[0]].get(m, float('nan'))
                v1 = all_avgs[methods[1]].get(m, float('nan'))
                if math.isnan(v0) or math.isnan(v1):
                    winner = "N/A"
                elif higher_better[m]:
                    winner = methods[0] if v0 > v1 else methods[1]
                else:
                    winner = methods[0] if v0 < v1 else methods[1]
                print(f"    {m}: {winner}")

        print(f"{'='*80}\n")

        # Save comparison CSV
        comp_path = os.path.join(args.output_dir, 'final_comparison_table.csv')
        with open(comp_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Method'] + metrics)
            for method, avgs in all_avgs.items():
                row = [method] + [f"{avgs.get(m, float('nan')):.4f}" for m in metrics]
                writer.writerow(row)
        print(f"Comparison saved to: {comp_path}")

    # ── Training time report ──
    print("\nTraining Time Report:")
    for session, name in [('UFO120_L2UWE', 'L²UWE'), ('UFO120_CTM', 'CTM')]:
        log_path = os.path.join('./checkpoints', session, 'training_log.csv')
        if os.path.exists(log_path):
            total_time = 0.0
            with open(log_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    total_time += float(row['time_sec'])
            print(f"  {name}: {total_time:.1f}s ({total_time/60:.1f} min)")
        else:
            print(f"  {name}: training log not found")


if __name__ == '__main__':
    main()
