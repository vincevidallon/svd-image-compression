#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Oct  6 22:43:32 2025

@author: vincevidallon
"""
import numpy as np
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import os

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

def reconstruct_rgb_same_k(U, S, Vt, k):
    H, W = U[0].shape[0], Vt[0].shape[1]
    out = np.zeros((H, W, 3), dtype=np.float64)
    for c in range(3):
        kc = int(min(k, S[c].size))
        out[..., c] = (U[c][:, :kc] * S[c][:kc]) @ Vt[c][:kc, :]
        
    return np.clip(out, 0.0, 1.0)


def save_as_png(img, prefix, k, outdir="svd_out"):
    os.makedirs(outdir, exist_ok=True)
    fname = f"{prefix}_svd_{k}.png"
    path = os.path.join(outdir, fname)
    mpimg.imsave(path, img)
    return path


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
    
    
img1 = load_image_float01(image1_path)
img2 = load_image_float01(image2_path)

U1, S1, Vt1 = svd_rgb(img1)
U2, S2, Vt2 = svd_rgb(img2)

print("Image 1:", img1.shape, "SV counts:", [len(S1[0]),len(S1[1]),len(S1[2])])
print("Image 2:", img2.shape, "SV counts:", [len(S2[0]),len(S2[1]),len(S2[2])])

r1 = min(img1.shape[0], img1.shape[1])
r2 = min(img2.shape[0], img2.shape[1])

k_vals1 = [5, 10, 20, 40, 80, min(160, r1)]
k_vals2 = [5, 10, 20, 40, 80, min(160, r2)]

recs1 = []
for k in k_vals1:
    rec = reconstruct_rgb_same_k(U1, S1, Vt1, k)
    save_as_png(rec, "image1", k, outdir="svd_out")
    recs1.append(rec)
    
recs2 = []
for k in k_vals2:
    rec = reconstruct_rgb_same_k(U2, S2, Vt2, k)
    save_as_png(rec, "image2", k, outdir="svd_out")
    recs2.append(rec)
    
panel(img1, recs1, k_vals1, "Image 1: rank-k reconstruction")
panel(img2, recs2, k_vals2, "Image 2: rank-k reconstruction")