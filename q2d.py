#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 14 22:39:06 2025

@author: vincevidallon
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

image1_path = "contrast_img1.jpeg"
image2_path = "contrast_img2.jpeg"


def load_image_float01(path):
    img = mpimg.imread(path).astype(np.float64)
    if img.max() > 1.0:
        img = img / 255.0
    if img.ndim == 3 and img.shape[2] == 4:
        img = img[..., :3]
    assert img.ndim == 3 and img.shape[2] == 3, "Expecting an RGB image"
    return img


def svd_rgb(img):
    U, S, Vt = [], [], []
    for c in range(3):
        Uc, Sc, Vtc = np.linalg.svd(img[..., c], full_matrices=False)
        U.append(Uc)
        S.append(Sc)
        Vt.append(Vtc)
        
    return U, S, Vt


def panel(original, recs, ks, title):
    n = 1 + len(recs)
    fig, axes = plt.subplots(1, n, figsize=(3.0*n, 3.2))
    axes = list(axes) if hasattr(axes, "__iter__") else [axes]
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis("off")
    for ax, img, k in zip(axes[1:], recs, ks):
        ax.imshow(img)
        ax.set_title(f"rank {k}")
        ax.axis("off")
    fig.suptitle(title, y=1.02)
    plt.show()


def reconstruct_rgb_same_k(U, S, Vt, k):
    H, W = U[0].shape[0], Vt[0].shape[1]
    out = np.zeros((H, W, 3), dtype=np.float64)
    for c in range(3):
        kc = int(min(k, S[c].size))
        out[..., c] = (U[c][:, :kc] * S[c][:kc]) @ Vt[c][:kc, :]
        
    return np.clip(out, 0.0, 1.0)


def numbers_original(H, W):
    return 3 * H * W


def numbers_svd_same_k(H, W, k):
    return 3 * k * (H + W + 1)


def numbers_svd_per_channel(H, W, kR, kG, kB):
    return (H + W + 1) * (kR + kG + kB)


img1 = load_image_float01(image1_path)
img2 = load_image_float01(image2_path)

U1, S1, Vt1 = svd_rgb(img1)
U2, S2, Vt2 = svd_rgb(img2)

H1, W1 = img1.shape[:2]
H2, W2 = img2.shape[:2]



def reconstruct_rgb_ktriplet(U, S, Vt, kR, kG, kB):
    H = U[0].shape[0]
    W = Vt[0].shape[1]
    out = np.zeros((H, W, 3), dtype=np.float64)
    ks = [kR, kG, kB]
    for c in range(3):
        kc = int(min(ks[c], S[c].size))
        out[..., c] = (U[c][:, :kc] * S[c][:kc]) @ Vt[c][:kc, :]
    return np.clip(out, 0.0, 1.0)

def mse(a, b):
    return float(np.mean((a - b) ** 2))

def psnr(a, b):
    m = mse(a, b)
    return float('inf') if m == 0 else 10 * np.log10(1.0 / m)

def choose_k_for_energy(S, tau=0.99):
    csum = np.cumsum(S ** 2)
    total = float(csum[-1]) + 1e-18
    return int(np.searchsorted(csum, tau * total) + 1)

def same_k_for_budget(H, W, stored_triplet):
    return max(1, int(stored_triplet // (3 * (H + W + 1))))



tau = 0.99

kR1 = choose_k_for_energy(S1[0], tau)
kG1 = choose_k_for_energy(S1[1], tau)
kB1 = choose_k_for_energy(S1[2], tau)
rec1_pc = reconstruct_rgb_ktriplet(U1, S1, Vt1, kR1, kG1, kB1)
stored1_pc = numbers_svd_per_channel(H1, W1, kR1, kG1, kB1)

kR2 = choose_k_for_energy(S2[0], tau)
kG2 = choose_k_for_energy(S2[1], tau)
kB2 = choose_k_for_energy(S2[2], tau)
rec2_pc = reconstruct_rgb_ktriplet(U2, S2, Vt2, kR2, kG2, kB2)
stored2_pc = numbers_svd_per_channel(H2, W2, kR2, kG2, kB2)


k_same_1 = same_k_for_budget(H1, W1, stored1_pc)
k_same_2 = same_k_for_budget(H2, W2, stored2_pc)

rec1_same = reconstruct_rgb_same_k(U1, S1, Vt1, k_same_1)
rec2_same = reconstruct_rgb_same_k(U2, S2, Vt2, k_same_2)

print(f"Image1 per-channel (kR,kG,kB)=({kR1},{kG1},{kB1})  stored={stored1_pc:,}  PSNR={psnr(img1, rec1_pc):.2f} dB")
print(f"Image1 same-k baseline k={k_same_1}  stored≈{numbers_svd_same_k(H1,W1,k_same_1):,}  PSNR={psnr(img1, rec1_same):.2f} dB")

print(f"Image2 per-channel (kR,kG,kB)=({kR2},{kG2},{kB2})  stored={stored2_pc:,}  PSNR={psnr(img2, rec2_pc):.2f} dB")
print(f"Image2 same-k baseline k={k_same_2}  stored≈{numbers_svd_same_k(H2,W2,k_same_2):,}  PSNR={psnr(img2, rec2_same):.2f} dB")


fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
axes[0].imshow(img1)
axes[0].set_title("Original")
axes[0].axis("off")
axes[1].imshow(rec1_same)
axes[1].set_title(f"Same-k k={k_same_1}")
axes[1].axis("off")
axes[2].imshow(rec1_pc)
axes[2].set_title(f"Per-channel {kR1},{kG1},{kB1}")
axes[2].axis("off")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
axes[0].imshow(img2)
axes[0].set_title("Original")
axes[0].axis("off")
axes[1].imshow(rec2_same)
axes[1].set_title(f"Same-k k={k_same_2}")
axes[1].axis("off")
axes[2].imshow(rec2_pc)
axes[2].set_title(f"Per-channel {kR2},{kG2},{kB2}")
axes[2].axis("off")
plt.tight_layout()
plt.show()