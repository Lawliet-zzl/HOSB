"""Automatic dataset downloader, manual-setup guide, and `.npz` feature-cache builder for HO-SB.

No raw datasets or copyrighted images are redistributed in this repository.
This script automatically downloads all freely redistributable upstream benchmarks
(MNIST, CIFAR-10/100, CIFAR-10-C, CIFAR-100-C, ImageNet-R, ImageNet-C) and official
pretrained models, provides step-by-step official instructions for license-gated
ImageNet-1K, and exports `.npz` feature/latent caches compatible with `run_experiments.py`.

Examples:
    python scripts/prepare_datasets.py --list
    python scripts/prepare_datasets.py --dataset mnist_cmnist --extract-cache
    python scripts/prepare_datasets.py --dataset cifar10c --extract-cache
    python scripts/prepare_datasets.py --dataset cifar100c --extract-cache
    python scripts/prepare_datasets.py --dataset imagenet_r
    python scripts/prepare_datasets.py --dataset imagenet_c --corruptions blur --confirm-large
    python scripts/prepare_datasets.py --dataset imagenet1k
    python scripts/prepare_datasets.py --dataset imagenet_r --extract-cache --imagenet-root /path/to/imagenet/val
    python scripts/prepare_datasets.py --dataset sdxl_10cls --extract-cache --imagenet-root /path/to/imagenet/val
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Ensure repository src/ is importable when running directly from repo root
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from hosb.benchmarks import get_data_root  # noqa: E402


# Official upstream dataset download URLs (zero data hosted in this repository)
DATASET_URLS: Dict[str, str] = {
    "cifar10": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
    "cifar100": "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz",
    "cifar10c": "https://zenodo.org/records/2535967/files/CIFAR-10-C.tar?download=1",
    "cifar100c": "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1",
    "imagenet_r": "https://people.eecs.berkeley.edu/~hendrycks/imagenet-r.tar",
    "imagenet_c_blur": "https://zenodo.org/records/2235448/files/blur.tar?download=1",
    "imagenet_c_noise": "https://zenodo.org/records/2235448/files/noise.tar?download=1",
    "imagenet_c_weather": "https://zenodo.org/records/2235448/files/weather.tar?download=1",
    "imagenet_c_digital": "https://zenodo.org/records/2235448/files/digital.tar?download=1",
}

# Exact paper constants for Colored-MNIST and 10-class SDXL latent diffusion
CYAN_RGB = np.array([56.0, 196.0, 250.0], dtype=np.float32) / 255.0
CORAL_RGB = np.array([252.0, 118.0, 68.0], dtype=np.float32) / 255.0
CIFAR_CORRUPTIONS = ("contrast", "defocus_blur", "fog", "gaussian_noise")

ICONIC_10_CLASSES: List[Tuple[int, str, str]] = [
    (1, "n01443537", "Goldfish"),
    (22, "n01614925", "Bald Eagle"),
    (130, "n02007558", "Flamingo"),
    (292, "n02129604", "Tiger"),
    (323, "n02279972", "Monarch"),
    (388, "n02510455", "Giant Panda"),
    (437, "n02814860", "Lighthouse"),
    (483, "n02980441", "Castle"),
    (812, "n04266014", "Space Shuttle"),
    (980, "n09472597", "Volcano"),
]


DATASET_CATALOG = [
    (
        "synthetic",
        "Built-in",
        "Zero download",
        "1D Spectral, 2D Curved Twin-Lane, Curved Shell (d=2..64), 4D Doob SDE (via run_experiments.py)",
    ),
    (
        "mnist_cmnist",
        "Auto-download",
        "~12 MB",
        "MNIST via torchvision -> 64x64 bidirectional Cyan/Coral Colored-MNIST + 24D Conv-VAE cache",
    ),
    (
        "cifar10c",
        "Auto-download",
        "~3.0 GB",
        "Clean CIFAR-10 + Hendrycks CIFAR-10-C (Zenodo 2535967) + pretrained RN56 64D cache",
    ),
    (
        "cifar100c",
        "Auto-download",
        "~3.0 GB",
        "Clean CIFAR-100 + Hendrycks CIFAR-100-C (Zenodo 3555552) + pretrained RN56 64D cache",
    ),
    (
        "imagenet_r",
        "Auto-download",
        "~2.2 GB",
        "Hendrycks ImageNet-R (EECS Berkeley); pair with local ImageNet-1K for ViT-B/16 768D cache",
    ),
    (
        "imagenet_c",
        "Auto-download*",
        "~20-80 GB",
        "Hendrycks ImageNet-C (Zenodo 2235448: blur/noise/weather/digital; requires --confirm-large)",
    ),
    (
        "imagenet1k",
        "Manual (official)",
        "~6.7 GB (val)",
        "License-gated ImageNet-1K from https://www.image-net.org/download.php (prints setup guide)",
    ),
    (
        "sdxl_10cls",
        "HF Auto + IN-1K",
        "~10 GB weights",
        "128D SDXL + IP-Adapter-Plus OpenCLIP Resampler PCA cache on 10 ImageNet classes",
    ),
]


def print_catalog() -> None:
    print("HO-SB Dataset & Pretrained-Model Preparation Catalog")
    print("=" * 100)
    print(f"{'Dataset ID':<14} {'Mode':<18} {'Size':<15} Description")
    print("-" * 100)
    for name, mode, size, desc in DATASET_CATALOG:
        print(f"{name:<14} {mode:<18} {size:<15} {desc}")
    print("-" * 100)
    print("Official upstream URLs:")
    for k, url in DATASET_URLS.items():
        print(f"  {k:<20s}: {url}")
    print("  imagenet1k          : https://www.image-net.org/download.php (registration required)")
    print("  sdxl_base           : https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0")
    print("  ip_adapter_plus     : https://huggingface.co/h94/IP-Adapter")


def print_imagenet1k_instructions(data_root: Path) -> None:
    target = data_root / "imagenet" / "val"
    print("\nImageNet-1K (ILSVRC2012) Manual Download Instructions")
    print("=" * 72)
    print("ImageNet-1K cannot be redistributed or downloaded anonymously due to")
    print("its official license agreement. Please obtain it from the official site:")
    print("  1. Register / sign in at: https://www.image-net.org/download.php")
    print("  2. Download `ILSVRC2012_img_val.tar` (~6.7 GB; and optionally train).")
    print("  3. Organize validation images into standard WNID subfolders:")
    print(f"       {target}/n01440764/ILSVRC2012_val_*.JPEG")
    print(f"       {target}/n01443537/ILSVRC2012_val_*.JPEG")
    print("       ...")
    print("     (Standard PyTorch / ImageFolder layout; helper scripts such as")
    print("      `valprep.sh` from PyTorch ImageNet examples split val into WNID dirs.)")
    print("  4. Then run feature extraction with `--imagenet-root`, for example:")
    print(f"       python scripts/prepare_datasets.py --dataset imagenet_r --extract-cache --imagenet-root \"{target}\"")
    print(f"       python scripts/prepare_datasets.py --dataset sdxl_10cls --extract-cache --imagenet-root \"{target}\"")
    print("\nThe 10 ImageNet classes used in the SDXL benchmark (Section 6.4):")
    for idx, wnid, label in ICONIC_10_CLASSES:
        print(f"  class {idx:3d}  {wnid}  {label}")


def _download_file(url: str, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"[SKIP] Already downloaded: {dst}")
        return dst
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"[DOWNLOAD] {url}\n        -> {dst}")

    def _progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        done = min(block_num * block_size, total_size)
        pct = 100.0 * done / total_size
        mb_done = done / (1024 * 1024)
        mb_tot = total_size / (1024 * 1024)
        if block_num % 256 == 0 or done >= total_size:
            print(f"\r  {pct:5.1f}% ({mb_done:.1f} / {mb_tot:.1f} MB)", end="", flush=True)

    urllib.request.urlretrieve(url, tmp, reporthook=_progress)
    print()
    shutil.move(str(tmp), str(dst))
    return dst


def _safe_extract_tar(archive: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    print(f"[EXTRACT] {archive.name} -> {dst_dir}")
    dst_resolved = dst_dir.resolve()
    with tarfile.open(archive, "r:*") as tf:
        for member in tf.getmembers():
            member_path = (dst_dir / member.name).resolve()
            if not str(member_path).startswith(str(dst_resolved)):
                raise RuntimeError(f"Unsafe tar path detected: {member.name}")
        tf.extractall(dst_dir)


def prepare_mnist_cmnist(data_root: Path, extract_cache: bool, seed: int) -> None:
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from torchvision import datasets
    except ImportError as exc:
        raise RuntimeError(
            "Preparing Colored-MNIST requires PyTorch and torchvision "
            "(`pip install torch torchvision`)."
        ) from exc

    mnist_dir = data_root / "mnist"
    print(f"[DOWNLOAD] MNIST via torchvision -> {mnist_dir}")
    train_ds = datasets.MNIST(root=str(mnist_dir), train=True, download=True)
    test_ds = datasets.MNIST(root=str(mnist_dir), train=False, download=True)
    print(f"[OK] MNIST ready: {len(train_ds)} train, {len(test_ds)} test images.")

    if not extract_cache:
        print("Pass `--extract-cache` to render 64x64 Colored-MNIST and export the 24D Conv-VAE .npz cache.")
        return

    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def render_colored(gray_u8: np.ndarray, labels: np.ndarray, domain: str) -> np.ndarray:
        # Bidirectional protocol: even digits Cyan -> Coral, odd digits Coral -> Cyan
        if domain == "source":
            is_coral = (labels % 2) == 1
        else:
            is_coral = (labels % 2) == 0
        imgs_t = torch.from_numpy(gray_u8).float().unsqueeze(1) / 255.0
        imgs_64 = F.interpolate(imgs_t, size=(64, 64), mode="bilinear", align_corners=False)
        colors = np.where(is_coral[:, None], CORAL_RGB[None, :], CYAN_RGB[None, :]).astype(np.float32)
        jitter = rng.normal(0.0, 0.03, size=colors.shape).astype(np.float32)
        colors = np.clip(colors + jitter, 0.05, 1.0)
        col_t = torch.from_numpy(colors)[:, :, None, None]
        return (imgs_64 * col_t).numpy().astype(np.float32)

    x_tr_raw = train_ds.data.numpy()
    y_tr_raw = train_ds.targets.numpy()
    x_te_raw = test_ds.data.numpy()
    y_te_raw = test_ds.targets.numpy()

    idx_src = rng.choice(len(x_tr_raw), size=2500, replace=False)
    rem_mask = np.ones(len(x_tr_raw), dtype=bool)
    rem_mask[idx_src] = False
    idx_tgt = rng.choice(np.flatnonzero(rem_mask), size=2500, replace=False)

    idx_src_te = rng.choice(len(x_te_raw), size=1000, replace=False)
    rem_te = np.ones(len(x_te_raw), dtype=bool)
    rem_te[idx_src_te] = False
    idx_tgt_te = rng.choice(np.flatnonzero(rem_te), size=1000, replace=False)

    src_tr_img = render_colored(x_tr_raw[idx_src], y_tr_raw[idx_src], "source")
    tgt_tr_img = render_colored(x_tr_raw[idx_tgt], y_tr_raw[idx_tgt], "target")
    src_te_img = render_colored(x_te_raw[idx_src_te], y_te_raw[idx_src_te], "source")
    tgt_te_img = render_colored(x_te_raw[idx_tgt_te], y_te_raw[idx_tgt_te], "target")

    # Lightweight 4-stage Conv-VAE (d_z = 24) trained on unlabeled source + target images
    class ConvVAE24(nn.Module):
        def __init__(self, latent_dim: int = 24):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(3, 32, 4, 2, 1), nn.SiLU(),
                nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
                nn.Conv2d(64, 128, 4, 2, 1), nn.SiLU(),
                nn.Conv2d(128, 256, 4, 2, 1), nn.SiLU(),
            )
            self.fc_mu = nn.Linear(256 * 4 * 4, latent_dim)
            self.fc_lv = nn.Linear(256 * 4 * 4, latent_dim)
            self.fc_dec = nn.Linear(latent_dim, 256 * 4 * 4)
            self.dec = nn.Sequential(
                nn.ConvTranspose2d(256, 128, 4, 2, 1), nn.SiLU(),
                nn.ConvTranspose2d(128, 64, 4, 2, 1), nn.SiLU(),
                nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
                nn.ConvTranspose2d(32, 3, 4, 2, 1), nn.Sigmoid(),
            )

        def encode(self, x: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor"]:
            h = self.enc(x).flatten(1)
            return self.fc_mu(h), self.fc_lv(h)

        def forward(self, x: "torch.Tensor"):
            mu, lv = self.encode(x)
            z = mu + torch.exp(0.5 * lv) * torch.randn_like(mu)
            rec = self.dec(self.fc_dec(z).view(-1, 256, 4, 4))
            return rec, mu, lv

    vae = ConvVAE24(latent_dim=24).to(device)
    opt = torch.optim.Adam(vae.parameters(), lr=1e-3)
    unlabeled = np.concatenate([src_tr_img, tgt_tr_img], axis=0)
    print(f"[TRAIN] 4-stage Conv-VAE (24D) on {len(unlabeled)} unlabeled Colored-MNIST images ({device})...")
    vae.train()
    for epoch in range(15):
        perm = rng.permutation(len(unlabeled))
        for i in range(0, len(unlabeled), 128):
            xb = torch.from_numpy(unlabeled[perm[i : i + 128]]).to(device)
            rec, mu, lv = vae(xb)
            loss = F.mse_loss(rec, xb, reduction="mean") + 1e-4 * (-0.5 * torch.mean(1 + lv - mu.pow(2) - lv.exp()))
            opt.zero_grad()
            loss.backward()
            opt.step()

    vae.eval()

    def encode_all(arr: np.ndarray) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(arr), 256):
                xb = torch.from_numpy(arr[i : i + 256]).to(device)
                mu, _ = vae.encode(xb)
                outs.append(mu.cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float64)

    x0_tr = encode_all(src_tr_img)
    x1_tr = encode_all(tgt_tr_img)
    x0_te = encode_all(src_te_img)
    x1_te = encode_all(tgt_te_img)

    # Fit frozen color-agnostic linear digit head on source digits rendered in BOTH colors
    # (zero target images and zero target labels, preventing color shortcuts)
    src_tr_swapped = render_colored(x_tr_raw[idx_src], y_tr_raw[idx_src], "target")
    x0_tr_swapped = encode_all(src_tr_swapped)
    z_cls_train = np.concatenate([x0_tr, x0_tr_swapped], axis=0)
    y_cls_train = np.concatenate([y_tr_raw[idx_src], y_tr_raw[idx_src]], axis=0)

    head_lin = nn.Linear(24, 10).to(device)
    opt_h = torch.optim.Adam(head_lin.parameters(), lr=2e-2, weight_decay=1e-4)
    z_src_t = torch.from_numpy(z_cls_train).float().to(device)
    y_src_t = torch.from_numpy(y_cls_train).long().to(device)
    for _ in range(300):
        loss_h = F.cross_entropy(head_lin(z_src_t), y_src_t)
        opt_h.zero_grad()
        loss_h.backward()
        opt_h.step()

    out_npz = data_root / "caches" / "colored_mnist_24d.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        x0_train=x0_tr,
        y0_train=y_tr_raw[idx_src],
        x1_train=x1_tr,
        y1_train=y_tr_raw[idx_tgt],
        x0_test=x0_te,
        y0_test=y_te_raw[idx_src_te],
        x1_test=x1_te,
        y1_test=y_te_raw[idx_tgt_te],
        head_weight=head_lin.weight.detach().cpu().numpy().astype(np.float64),
        head_bias=head_lin.bias.detach().cpu().numpy().astype(np.float64),
        temperature=np.array(1.0, dtype=np.float64),
    )
    print(f"[DONE] Saved Colored-MNIST cache: {out_npz}")
    print(f"       Run: python run_experiments.py --exp latent_stress --cache-path \"{out_npz}\"")


def prepare_cifar_c(dataset: str, data_root: Path, extract_cache: bool, severity: int, seed: int) -> None:
    is_100 = dataset == "cifar100c"
    clean_key = "cifar100" if is_100 else "cifar10"
    corr_dir_name = "CIFAR-100-C" if is_100 else "CIFAR-10-C"

    raw_dir = data_root / "raw"
    clean_tar = _download_file(DATASET_URLS[clean_key], raw_dir / f"{clean_key}-python.tar.gz")
    corr_tar = _download_file(DATASET_URLS[dataset], raw_dir / f"{corr_dir_name}.tar")

    clean_out = data_root / clean_key
    corr_out = data_root / corr_dir_name
    if not clean_out.exists():
        _safe_extract_tar(clean_tar, clean_out)
    if not corr_out.exists():
        _safe_extract_tar(corr_tar, data_root)
    print(f"[OK] {corr_dir_name} extracted under {data_root}")

    if not extract_cache:
        print(f"Pass `--extract-cache` to extract pretrained ResNet-56 64D embeddings into {data_root / 'caches'}.")
        return

    try:
        import torch
        from torchvision import datasets, transforms
    except ImportError as exc:
        raise RuntimeError(
            "Feature extraction requires PyTorch and torchvision (`pip install torch torchvision`)."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hub_name = "cifar100_resnet56" if is_100 else "cifar10_resnet56"
    print(f"[MODEL] Loading pretrained {hub_name} via torch.hub (chenyaofo/pytorch-cifar-models)...")
    model = torch.hub.load("chenyaofo/pytorch-cifar-models", hub_name, pretrained=True).to(device).eval()

    mean = (0.5070, 0.4865, 0.4409) if is_100 else (0.4914, 0.4822, 0.4465)
    std = (0.2673, 0.2564, 0.2761) if is_100 else (0.2023, 0.1994, 0.2010)
    tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])

    ds_cls = datasets.CIFAR100 if is_100 else datasets.CIFAR10
    clean_test = ds_cls(root=str(data_root / f"{clean_key}_tv"), train=False, download=True)
    clean_imgs = np.asarray(clean_test.data, dtype=np.uint8)
    clean_lbls = np.asarray(clean_test.targets, dtype=np.int64)

    # Load selected CIFAR-C corruptions at requested severity (1..5)
    s0, s1 = (severity - 1) * 10000, severity * 10000
    corr_labels_all = np.load(corr_out / "labels.npy")[s0:s1].astype(np.int64)
    corr_imgs_list, corr_lbls_list = [], []
    for cname in CIFAR_CORRUPTIONS:
        arr = np.load(corr_out / f"{cname}.npy")[s0:s1]
        corr_imgs_list.append(arr)
        corr_lbls_list.append(corr_labels_all)
    corr_imgs = np.concatenate(corr_imgs_list, axis=0)
    corr_lbls = np.concatenate(corr_lbls_list, axis=0)

    # Extract penultimate 64D features before model.fc
    feats_buf: List[np.ndarray] = []

    def _hook(_mod, inp, _out):
        feats_buf.append(inp[0].detach().cpu().numpy())

    handle = model.fc.register_forward_hook(_hook)

    def extract_u8(imgs_u8: np.ndarray) -> np.ndarray:
        feats_buf.clear()
        with torch.no_grad():
            for i in range(0, len(imgs_u8), 256):
                batch = torch.stack([tf(im) for im in imgs_u8[i : i + 256]]).to(device)
                _ = model(batch)
        return np.concatenate(feats_buf, axis=0).astype(np.float64)

    rng = np.random.default_rng(seed)
    idx_cl = rng.permutation(len(clean_imgs))
    idx_cr = rng.permutation(len(corr_imgs))

    # Disjoint train/test pools matching the Vision DV protocol (1000 train, 1000 test)
    x0_tr = extract_u8(clean_imgs[idx_cl[:1000]])
    y0_tr = clean_lbls[idx_cl[:1000]]
    x0_te = extract_u8(clean_imgs[idx_cl[1000:2000]])
    y0_te = clean_lbls[idx_cl[1000:2000]]

    x1_tr = extract_u8(corr_imgs[idx_cr[:1000]])
    y1_tr = corr_lbls[idx_cr[:1000]]
    x1_te = extract_u8(corr_imgs[idx_cr[1000:2000]])
    y1_te = corr_lbls[idx_cr[1000:2000]]
    handle.remove()

    out_npz = data_root / "caches" / f"{dataset}_rn56_sev{severity}.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        x0_train=x0_tr,
        y0_train=y0_tr,
        x1_train=x1_tr,
        y1_train=y1_tr,
        x0_test=x0_te,
        y0_test=y0_te,
        x1_test=x1_te,
        y1_test=y1_te,
        head_weight=model.fc.weight.detach().cpu().numpy().astype(np.float64),
        head_bias=model.fc.bias.detach().cpu().numpy().astype(np.float64),
        temperature=np.array(1.0, dtype=np.float64),
    )
    print(f"[DONE] Saved {corr_dir_name} RN56 cache: {out_npz}")
    print(f"       Run: python run_experiments.py --exp sinkhorn --cache-path \"{out_npz}\"")


def prepare_imagenet_r(
    data_root: Path,
    extract_cache: bool,
    imagenet_root: Optional[Path],
    seed: int,
) -> None:
    raw_dir = data_root / "raw"
    tar_path = _download_file(DATASET_URLS["imagenet_r"], raw_dir / "imagenet-r.tar")
    inr_dir = data_root / "imagenet-r"
    if not inr_dir.exists():
        _safe_extract_tar(tar_path, data_root)
    print(f"[OK] ImageNet-R ready at: {inr_dir}")

    if not extract_cache:
        print("To build the 768D ViT-B/16 cache, supply clean ImageNet-1K val via `--extract-cache --imagenet-root <dir>`.")
        return

    if imagenet_root is None or not imagenet_root.exists():
        print_imagenet1k_instructions(data_root)
        raise FileNotFoundError("Valid `--imagenet-root` pointing to ImageNet-1K val/ WNID subfolders is required.")

    _extract_vit_pair_cache(
        clean_root=imagenet_root,
        shifted_root=inr_dir,
        out_npz=data_root / "caches" / "imagenet_r_vitb16.npz",
        seed=seed,
    )


def prepare_imagenet_c(
    data_root: Path,
    corruptions: Sequence[str],
    confirm_large: bool,
    extract_cache: bool,
    imagenet_root: Optional[Path],
    severity: int,
    seed: int,
) -> None:
    valid = ("blur", "noise", "weather", "digital")
    chosen = [c for c in corruptions if c in valid]
    if not chosen:
        raise ValueError(f"--corruptions must choose from {valid}")

    if not confirm_large:
        print("[NOTICE] ImageNet-C Zenodo archives are ~20 GB each (~80 GB total).")
        print("Official URLs:")
        for c in chosen:
            print(f"  {c:<8s}: {DATASET_URLS[f'imagenet_c_{c}']}")
        print("Re-run with `--confirm-large` to start automatic download.")
        return

    raw_dir = data_root / "raw"
    inc_root = data_root / "imagenet-c"
    for c in chosen:
        tar_path = _download_file(DATASET_URLS[f"imagenet_c_{c}"], raw_dir / f"imagenet_c_{c}.tar")
        _safe_extract_tar(tar_path, inc_root)
    print(f"[OK] ImageNet-C ({', '.join(chosen)}) extracted under {inc_root}")

    if extract_cache:
        if imagenet_root is None or not imagenet_root.exists():
            print_imagenet1k_instructions(data_root)
            raise FileNotFoundError("Valid `--imagenet-root` is required for ViT-B/16 extraction.")
        # Pick the first extracted corruption/<severity> folder as shifted source
        sev_dirs = sorted(inc_root.glob(f"*/{severity}"))
        if not sev_dirs:
            raise FileNotFoundError(f"No severity-{severity} directories found under {inc_root}")
        _extract_vit_pair_cache(
            clean_root=imagenet_root,
            shifted_root=sev_dirs[0],
            out_npz=data_root / "caches" / f"imagenet_c_{sev_dirs[0].parent.name}_sev{severity}_vitb16.npz",
            seed=seed,
        )


def _extract_vit_pair_cache(clean_root: Path, shifted_root: Path, out_npz: Path, seed: int) -> None:
    try:
        import torch
        from torchvision import datasets, models
    except ImportError as exc:
        raise RuntimeError(
            "ViT-B/16 extraction requires PyTorch and torchvision (`pip install torch torchvision`)."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    weights = models.ViT_B_16_Weights.IMAGENET1K_V1
    print(f"[MODEL] Loading torchvision ViT-B/16 ({weights}) on {device}...")
    model = models.vit_b_16(weights=weights).to(device).eval()
    tf = weights.transforms()

    clean_ds = datasets.ImageFolder(str(clean_root), transform=tf)
    shift_ds = datasets.ImageFolder(str(shifted_root), transform=tf)
    shared_wnids = sorted(set(clean_ds.class_to_idx.keys()) & set(shift_ds.class_to_idx.keys()))
    if not shared_wnids:
        raise RuntimeError(
            f"No overlapping WNID subfolders found between {clean_root} and {shifted_root}."
        )
    wnid_to_new = {w: i for i, w in enumerate(shared_wnids)}
    keep_in1k_idx = [clean_ds.class_to_idx[w] for w in shared_wnids]

    feats_buf: List[np.ndarray] = []

    def _hook(_mod, inp, _out):
        feats_buf.append(inp[0].detach().cpu().numpy())

    handle = model.heads.head.register_forward_hook(_hook)

    def _sample_and_extract(ds, max_n: int, rng_local: np.random.Generator):
        valid_indices = [
            i for i, (_, cls_idx) in enumerate(ds.samples)
            if ds.classes[cls_idx] in wnid_to_new
        ]
        chosen = rng_local.choice(valid_indices, size=min(max_n, len(valid_indices)), replace=False)
        sub_labels = np.array([wnid_to_new[ds.classes[ds.samples[i][1]]] for i in chosen], dtype=np.int64)
        feats_buf.clear()
        with torch.no_grad():
            for i in range(0, len(chosen), 64):
                xb = torch.stack([ds[int(idx)][0] for idx in chosen[i : i + 64]]).to(device)
                _ = model(xb)
        return np.concatenate(feats_buf, axis=0).astype(np.float64), sub_labels

    rng = np.random.default_rng(seed)
    # Shifted -> clean ImageNet-1K orientation matching Sections 6.2 and 6.4
    x_sh, y_sh = _sample_and_extract(shift_ds, max_n=1200, rng_local=rng)
    x_cl, y_cl = _sample_and_extract(clean_ds, max_n=1200, rng_local=rng)
    handle.remove()

    n_tr = min(1000, len(x_sh) - 100, len(x_cl) - 100)
    w_full = model.heads.head.weight.detach().cpu().numpy().astype(np.float64)
    b_full = model.heads.head.bias.detach().cpu().numpy().astype(np.float64)

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        x0_train=x_sh[:n_tr],
        y0_train=y_sh[:n_tr],
        x1_train=x_cl[:n_tr],
        y1_train=y_cl[:n_tr],
        x0_test=x_sh[n_tr:],
        y0_test=y_sh[n_tr:],
        x1_test=x_cl[n_tr:],
        y1_test=y_cl[n_tr:],
        head_weight=w_full[keep_in1k_idx],
        head_bias=b_full[keep_in1k_idx],
        temperature=np.array(1.0, dtype=np.float64),
    )
    print(f"[DONE] Saved ViT-B/16 ({len(shared_wnids)}-class, 768D) cache: {out_npz}")
    print(f"       Run: python run_experiments.py --exp sinkhorn --cache-path \"{out_npz}\"")


def prepare_sdxl_10cls(
    data_root: Path,
    extract_cache: bool,
    imagenet_root: Optional[Path],
    seed: int,
) -> None:
    print("SDXL + IP-Adapter-Plus 128D Latent Preparation (10 ImageNet Classes)")
    print("=" * 72)
    print("Pretrained weights auto-downloaded via Hugging Face diffusers/transformers:")
    print("  - Base SDXL      : stabilityai/stable-diffusion-xl-base-1.0")
    print("  - IP-Adapter-Plus: h94/IP-Adapter (sdxl_models/ip-adapter-plus_sdxl_vit-h.safetensors)")
    print("  - Image Encoder  : h94/IP-Adapter (models/image_encoder, OpenCLIP ViT-H/14)")
    print("Selected 10 ImageNet classes:")
    for idx, wnid, label in ICONIC_10_CLASSES:
        print(f"  class {idx:3d}  {wnid}  {label}")

    if not extract_cache:
        print("\nPass `--extract-cache --imagenet-root <path/to/imagenet/val>` (with ImageNet-R downloaded)")
        print("to extract 128D clean-PCA OpenCLIP Resampler latents and the 10-class linear head.")
        return

    if imagenet_root is None or not imagenet_root.exists():
        print_imagenet1k_instructions(data_root)
        raise FileNotFoundError("Valid `--imagenet-root` pointing to ImageNet-1K val/ WNID subfolders is required.")

    inr_dir = data_root / "imagenet-r"
    if not inr_dir.exists():
        prepare_imagenet_r(data_root, extract_cache=False, imagenet_root=None, seed=seed)

    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
        from PIL import Image
        from diffusers import StableDiffusionXLPipeline
        from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection
    except ImportError as exc:
        raise RuntimeError(
            "SDXL latent extraction requires `torch`, `diffusers`, `transformers`, and `Pillow` "
            "(`pip install torch diffusers transformers accelerate safetensors pillow`)."
        ) from exc

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"[MODEL] Loading OpenCLIP ViT-H/14 + SDXL IP-Adapter-Plus on {device}...")
    img_enc = CLIPVisionModelWithProjection.from_pretrained(
        "h94/IP-Adapter", subfolder="models/image_encoder", torch_dtype=dtype
    ).to(device).eval()
    img_proc = CLIPImageProcessor.from_pretrained("h94/IP-Adapter", subfolder="models/image_encoder")
    pipe = StableDiffusionXLPipeline.from_pretrained(
        "stabilityai/stable-diffusion-xl-base-1.0",
        image_encoder=img_enc,
        torch_dtype=dtype,
        variant="fp16" if dtype == torch.float16 else None,
    ).to(device)
    pipe.load_ip_adapter(
        "h94/IP-Adapter",
        subfolder="sdxl_models",
        weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
    )
    proj = pipe.unet.encoder_hid_proj.image_projection_layers[0].eval()

    def collect_paths(root_dir: Path) -> Tuple[List[Path], np.ndarray]:
        paths, labels = [], []
        for local_y, (_, wnid, _) in enumerate(ICONIC_10_CLASSES):
            cdir = root_dir / wnid
            if not cdir.exists():
                continue
            for fp in sorted(cdir.iterdir()):
                if fp.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                    paths.append(fp)
                    labels.append(local_y)
        return paths, np.asarray(labels, dtype=np.int64)

    def encode_tokens(paths: Sequence[Path]) -> np.ndarray:
        outs = []
        with torch.no_grad():
            for i in range(0, len(paths), 16):
                imgs = [Image.open(p).convert("RGB") for p in paths[i : i + 16]]
                pv = img_proc(images=imgs, return_tensors="pt").pixel_values.to(device=device, dtype=dtype)
                hidden = img_enc(pv, output_hidden_states=True).hidden_states[-2]
                toks = proj(hidden)  # (B, 16, 2048)
                outs.append(toks.float().reshape(len(imgs), -1).cpu().numpy())
        return np.concatenate(outs, axis=0).astype(np.float64)

    cl_paths, cl_y = collect_paths(imagenet_root)
    sh_paths, sh_y = collect_paths(inr_dir)
    if not cl_paths or not sh_paths:
        raise RuntimeError("Could not find the 10 WNID folders under ImageNet-1K or ImageNet-R.")

    print(f"[ENCODE] Encoding {len(cl_paths)} clean ImageNet-1K and {len(sh_paths)} ImageNet-R images...")
    z_cl = encode_tokens(cl_paths)
    z_sh = encode_tokens(sh_paths)

    # Fit strict clean-domain 128D PCA (zero shifted-domain leakage)
    mu_cl = z_cl.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(z_cl - mu_cl, full_matrices=False)
    basis_128 = vt[:128].T  # (32768, 128)
    x_cl_128 = (z_cl - mu_cl) @ basis_128
    x_sh_128 = (z_sh - mu_cl) @ basis_128

    # Train 10-class linear head strictly on clean ImageNet-1K embeddings
    torch.manual_seed(seed)
    lin = nn.Linear(128, 10).to(device)
    opt = torch.optim.Adam(lin.parameters(), lr=2e-2, weight_decay=1e-4)
    xt = torch.from_numpy(x_cl_128).float().to(device)
    yt = torch.from_numpy(cl_y).long().to(device)
    for _ in range(400):
        loss = F.cross_entropy(lin(xt), yt)
        opt.zero_grad()
        loss.backward()
        opt.step()

    rng = np.random.default_rng(seed)
    p_sh = rng.permutation(len(x_sh_128))
    n_sh_tr = min(600, int(0.75 * len(p_sh)))
    out_npz = data_root / "caches" / "sdxl_imagenet_r_128d.npz"
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        x0_train=x_sh_128[p_sh[:n_sh_tr]],
        y0_train=sh_y[p_sh[:n_sh_tr]],
        x0_test=x_sh_128[p_sh[n_sh_tr:]],
        y0_test=sh_y[p_sh[n_sh_tr:]],
        x1_train=x_cl_128,
        y1_train=cl_y,
        head_weight=lin.weight.detach().cpu().numpy().astype(np.float64),
        head_bias=lin.bias.detach().cpu().numpy().astype(np.float64),
        temperature=np.array(1.0, dtype=np.float64),
    )
    print(f"[DONE] Saved SDXL 128D PCA cache: {out_npz}")
    print(f"       Run: python run_experiments.py --exp lowrank_sde --cache-path \"{out_npz}\"")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Download public HO-SB datasets, view ImageNet-1K setup steps, and build .npz caches."
    )
    parser.add_argument("--list", action="store_true", help="List all paper datasets and upstream download sources.")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["mnist_cmnist", "cifar10c", "cifar100c", "imagenet_r", "imagenet_c", "imagenet1k", "sdxl_10cls"],
        help="Dataset suite to prepare.",
    )
    parser.add_argument("--data-root", type=str, default=None, help="Target data directory (default: $HOSB_DATA_ROOT or ./data).")
    parser.add_argument("--imagenet-root", type=str, default=None, help="Path to local ImageNet-1K val/ WNID directory.")
    parser.add_argument("--extract-cache", action="store_true", help="Also extract `.npz` feature/latent cache for run_experiments.py.")
    parser.add_argument("--severity", type=int, default=5, choices=[1, 2, 3, 4, 5], help="Corruption severity for CIFAR-C / ImageNet-C (default: 5).")
    parser.add_argument(
        "--corruptions",
        nargs="+",
        default=["blur"],
        help="ImageNet-C archive categories to download (subset of: blur noise weather digital).",
    )
    parser.add_argument("--confirm-large", action="store_true", help="Confirm downloading large ImageNet-C archives (~20 GB each).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible splits and VAE/head fitting.")
    args = parser.parse_args(argv)

    data_root = get_data_root(args.data_root)
    imagenet_root = Path(args.imagenet_root) if args.imagenet_root else None

    if args.list or args.dataset is None:
        print_catalog()
        return

    if args.dataset == "imagenet1k":
        print_imagenet1k_instructions(data_root)
    elif args.dataset == "mnist_cmnist":
        prepare_mnist_cmnist(data_root, extract_cache=args.extract_cache, seed=args.seed)
    elif args.dataset in ("cifar10c", "cifar100c"):
        prepare_cifar_c(args.dataset, data_root, extract_cache=args.extract_cache, severity=args.severity, seed=args.seed)
    elif args.dataset == "imagenet_r":
        prepare_imagenet_r(data_root, extract_cache=args.extract_cache, imagenet_root=imagenet_root, seed=args.seed)
    elif args.dataset == "imagenet_c":
        prepare_imagenet_c(
            data_root,
            corruptions=args.corruptions,
            confirm_large=args.confirm_large,
            extract_cache=args.extract_cache,
            imagenet_root=imagenet_root,
            severity=args.severity,
            seed=args.seed,
        )
    elif args.dataset == "sdxl_10cls":
        prepare_sdxl_10cls(data_root, extract_cache=args.extract_cache, imagenet_root=imagenet_root, seed=args.seed)


if __name__ == "__main__":
    main()
