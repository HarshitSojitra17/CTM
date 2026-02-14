"""
Unified paired dataset for UFO-120 (underwater image enhancement).

UFO-120 layout:
    datasets/UFO-120/
        train_val/lrd/  (input, 320x240)
        train_val/hr/   (ground truth, 640x480 -> downscaled to 320x240)
        TEST/lrd/       (test input)
        TEST/hr/        (test ground truth)

Returns (target, input, filename) to match CTM convention.
"""

import os
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF


def is_image_file(filename):
    return any(filename.lower().endswith(ext) for ext in
               ['.jpeg', '.jpg', '.png', '.bmp', '.gif', '.tiff', '.tif'])


class UFO120Train(Dataset):
    """Training dataset with random crop + augmentation."""

    def __init__(self, root_dir, patch_size=128):
        super().__init__()
        self.ps = patch_size

        inp_dir = os.path.join(root_dir, 'lrd')
        tar_dir = os.path.join(root_dir, 'hr')

        inp_files = sorted([f for f in os.listdir(inp_dir) if is_image_file(f)])
        tar_files = sorted([f for f in os.listdir(tar_dir) if is_image_file(f)])

        # Match by filename stem (ignore extension differences)
        inp_stems = {os.path.splitext(f)[0]: f for f in inp_files}
        tar_stems = {os.path.splitext(f)[0]: f for f in tar_files}
        common = sorted(set(inp_stems.keys()) & set(tar_stems.keys()))

        self.inp_filenames = [os.path.join(inp_dir, inp_stems[s]) for s in common]
        self.tar_filenames = [os.path.join(tar_dir, tar_stems[s]) for s in common]
        self.size = len(common)

        print(f"[UFO120Train] Loaded {self.size} paired samples from {root_dir}")

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        index_ = index % self.size
        ps = self.ps

        inp_img = Image.open(self.inp_filenames[index_]).convert('RGB')
        tar_img = Image.open(self.tar_filenames[index_]).convert('RGB')

        # Downscale GT to match input resolution (enhancement, not SR)
        inp_w, inp_h = inp_img.size
        tar_img = tar_img.resize((inp_w, inp_h), Image.BICUBIC)

        # Pad if smaller than patch
        w, h = inp_img.size
        padw = ps - w if w < ps else 0
        padh = ps - h if h < ps else 0
        if padw != 0 or padh != 0:
            inp_img = TF.pad(inp_img, (0, 0, padw, padh), padding_mode='reflect')
            tar_img = TF.pad(tar_img, (0, 0, padw, padh), padding_mode='reflect')

        # Random saturation augmentation
        if random.random() > 0.5:
            sat_factor = 1 + (0.2 - 0.4 * np.random.rand())
            inp_img = TF.adjust_saturation(inp_img, sat_factor)
            tar_img = TF.adjust_saturation(tar_img, sat_factor)

        inp_img = TF.to_tensor(inp_img)
        tar_img = TF.to_tensor(tar_img)

        # Random crop
        _, hh, ww = tar_img.shape
        rr = random.randint(0, hh - ps)
        cc = random.randint(0, ww - ps)
        inp_img = inp_img[:, rr:rr + ps, cc:cc + ps]
        tar_img = tar_img[:, rr:rr + ps, cc:cc + ps]

        # Random augmentation
        aug = random.randint(0, 7)
        if aug == 1:
            inp_img = inp_img.flip(1)
            tar_img = tar_img.flip(1)
        elif aug == 2:
            inp_img = inp_img.flip(2)
            tar_img = tar_img.flip(2)
        elif aug == 3:
            inp_img = torch.rot90(inp_img, dims=(1, 2))
            tar_img = torch.rot90(tar_img, dims=(1, 2))
        elif aug == 4:
            inp_img = torch.rot90(inp_img, dims=(1, 2), k=2)
            tar_img = torch.rot90(tar_img, dims=(1, 2), k=2)
        elif aug == 5:
            inp_img = torch.rot90(inp_img, dims=(1, 2), k=3)
            tar_img = torch.rot90(tar_img, dims=(1, 2), k=3)
        elif aug == 6:
            inp_img = torch.rot90(inp_img.flip(1), dims=(1, 2))
            tar_img = torch.rot90(tar_img.flip(1), dims=(1, 2))
        elif aug == 7:
            inp_img = torch.rot90(inp_img.flip(2), dims=(1, 2))
            tar_img = torch.rot90(tar_img.flip(2), dims=(1, 2))

        filename = os.path.splitext(os.path.basename(self.tar_filenames[index_]))[0]
        return tar_img, inp_img, filename


class UFO120Val(Dataset):
    """Validation dataset with center crop, no augmentation."""

    def __init__(self, root_dir, patch_size=128):
        super().__init__()
        self.ps = patch_size

        inp_dir = os.path.join(root_dir, 'lrd')
        tar_dir = os.path.join(root_dir, 'hr')

        inp_files = sorted([f for f in os.listdir(inp_dir) if is_image_file(f)])
        tar_files = sorted([f for f in os.listdir(tar_dir) if is_image_file(f)])

        inp_stems = {os.path.splitext(f)[0]: f for f in inp_files}
        tar_stems = {os.path.splitext(f)[0]: f for f in tar_files}
        common = sorted(set(inp_stems.keys()) & set(tar_stems.keys()))

        self.inp_filenames = [os.path.join(inp_dir, inp_stems[s]) for s in common]
        self.tar_filenames = [os.path.join(tar_dir, tar_stems[s]) for s in common]
        self.size = len(common)

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        index_ = index % self.size

        inp_img = Image.open(self.inp_filenames[index_]).convert('RGB')
        tar_img = Image.open(self.tar_filenames[index_]).convert('RGB')

        inp_w, inp_h = inp_img.size
        tar_img = tar_img.resize((inp_w, inp_h), Image.BICUBIC)

        if self.ps is not None:
            inp_img = TF.center_crop(inp_img, (self.ps, self.ps))
            tar_img = TF.center_crop(tar_img, (self.ps, self.ps))

        inp_img = TF.to_tensor(inp_img)
        tar_img = TF.to_tensor(tar_img)

        filename = os.path.splitext(os.path.basename(self.tar_filenames[index_]))[0]
        return tar_img, inp_img, filename


class UFO120Test(Dataset):
    """Test dataset - returns paired images at full resolution for evaluation."""

    def __init__(self, root_dir):
        super().__init__()

        inp_dir = os.path.join(root_dir, 'lrd')
        tar_dir = os.path.join(root_dir, 'hr')

        inp_files = sorted([f for f in os.listdir(inp_dir) if is_image_file(f)])
        tar_files = sorted([f for f in os.listdir(tar_dir) if is_image_file(f)])

        inp_stems = {os.path.splitext(f)[0]: f for f in inp_files}
        tar_stems = {os.path.splitext(f)[0]: f for f in tar_files}
        common = sorted(set(inp_stems.keys()) & set(tar_stems.keys()))

        self.inp_filenames = [os.path.join(inp_dir, inp_stems[s]) for s in common]
        self.tar_filenames = [os.path.join(tar_dir, tar_stems[s]) for s in common]
        self.size = len(common)

        print(f"[UFO120Test] Loaded {self.size} test samples from {root_dir}")

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        inp_img = Image.open(self.inp_filenames[index]).convert('RGB')
        tar_img = Image.open(self.tar_filenames[index]).convert('RGB')

        inp_w, inp_h = inp_img.size
        tar_img = tar_img.resize((inp_w, inp_h), Image.BICUBIC)

        inp_img = TF.to_tensor(inp_img)
        tar_img = TF.to_tensor(tar_img)

        filename = os.path.splitext(os.path.basename(self.inp_filenames[index]))[0]
        return inp_img, tar_img, filename


if __name__ == '__main__':
    # Quick sanity check
    train_ds = UFO120Train('./datasets/UFO-120/train_val', patch_size=128)
    print(f"Train size: {len(train_ds)}")
    tar, inp, fn = train_ds[0]
    print(f"  Sample: input={inp.shape}, target={tar.shape}, name={fn}")

    test_ds = UFO120Test('./datasets/UFO-120/TEST')
    print(f"Test size: {len(test_ds)}")
    inp, tar, fn = test_ds[0]
    print(f"  Sample: input={inp.shape}, target={tar.shape}, name={fn}")
