#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Oct  5 22:42:00 2025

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


def reconstruct_rgb(U, S, Vt, ranks):
    if isinstance(ranks, int):
        ranks = (ranks, ranks, ranks)
    out = np.zeros((U[0].shape[0], Vt[0].shape[1], 3), dtype=np.float64)
    for c, kc in enumerate(ranks):
        out[..., c] = (U[c][:, :kc] * S[c][:kc]) @ Vt[c][:kc, :]
        
    return np.clip(out, 0.0, 1.0)


def show_side_by_side(images, titles, figsize=(12,4)):
    n = len(images)
    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]
    for ax, im, title in zip (axes, images, titles):
        ax.imshow(im)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()
        

img1 = load_image_float01(image1_path)
img2 = load_image_float01(image2_path)

U1, S1, Vt1 = svd_rgb(img1)
U2, S2, Vt2 = svd_rgb(img2)

print("Image 1:", img1.shape, "SV counts:", [len(S1[0]),len(S1[1]),len(S1[2])])
print("Image 2:", img2.shape, "SV counts:", [len(S2[0]),len(S2[1]),len(S2[2])])


show_side_by_side([img1, img2], ["Image 1", "Image 2"], figsize=(10, 4.5))