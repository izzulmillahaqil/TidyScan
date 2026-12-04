"""Ekstraksi 14 fitur citra digital (9 Momen Warna RGB + 5 Tekstur GLCM Haralick)."""

import io
import numpy as np
import scipy.stats as stats
from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass

try:
    from skimage.color import rgb2gray as _sk_rgb2gray
    from skimage.feature import graycomatrix as _sk_graycomatrix
    from skimage.feature import graycoprops as _sk_graycoprops
    from skimage.util import img_as_ubyte as _sk_img_as_ubyte

    _HAS_SKIMAGE = True
except ImportError:
    _HAS_SKIMAGE = False

IMG_SIZE = (256, 256)

FEATURE_COLUMNS = [
    "mean_r",
    "std_r",
    "skew_r",
    "mean_g",
    "std_g",
    "skew_g",
    "mean_b",
    "std_b",
    "skew_b",
    "glcm_energy",
    "glcm_entropy",
    "glcm_contrast",
    "glcm_correlation",
    "glcm_homogeneity",
]


def _compute_glcm_numpy(gray_ubyte: np.ndarray) -> dict[str, float]:
    """Fallback GLCM Haralick (d=1, 4 arah) tanpa scikit-image."""
    levels = 256
    # 4 arah sesuai skimage: 0, 45, 90, 135 derajat pada d=1
    offsets = [(0, 1), (-1, 1), (-1, 0), (-1, -1)]
    h, w = gray_ubyte.shape
    i_idx, j_idx = np.ogrid[0:levels, 0:levels]
    diff = i_idx - j_idx
    diff_sq = diff * diff
    homog_w = 1.0 / (1.0 + diff_sq)

    energies, contrasts, correlations, homogeneities, entropies = [], [], [], [], []

    for dr, dc in offsets:
        r0 = max(0, -dr)
        r1 = h - max(0, dr)
        c0 = max(0, -dc)
        c1 = w - max(0, dc)

        p = gray_ubyte[r0:r1, c0:c1].ravel()
        q = gray_ubyte[r0 + dr : r1 + dr, c0 + dc : c1 + dc].ravel()

        mat = np.zeros((levels, levels), dtype=np.float64)
        np.add.at(mat, (p, q), 1.0)
        mat = mat + mat.T  # symmetric=True
        total = mat.sum()
        if total > 0:
            mat /= total  # normed=True

        energies.append(float(np.sqrt(np.sum(mat * mat))))
        contrasts.append(float(np.sum(mat * diff_sq)))
        homogeneities.append(float(np.sum(mat * homog_w)))

        p_i = mat.sum(axis=1, keepdims=True)
        p_j = mat.sum(axis=0, keepdims=True)
        mu_i = float(np.sum(i_idx * p_i))
        mu_j = float(np.sum(j_idx * p_j))
        std_i = float(np.sqrt(np.sum(((i_idx - mu_i) ** 2) * p_i)))
        std_j = float(np.sqrt(np.sum(((j_idx - mu_j) ** 2) * p_j)))
        if std_i > 1e-12 and std_j > 1e-12:
            corr = float(np.sum(mat * (i_idx - mu_i) * (j_idx - mu_j)) / (std_i * std_j))
        else:
            corr = 1.0
        correlations.append(corr)

        mask = mat > 0
        entropies.append(float(-np.sum(mat[mask] * np.log2(mat[mask]))))

    return {
        "glcm_energy": float(np.mean(energies)),
        "glcm_contrast": float(np.mean(contrasts)),
        "glcm_correlation": float(np.mean(correlations)),
        "glcm_homogeneity": float(np.mean(homogeneities)),
        "glcm_entropy": float(np.mean(entropies)),
    }


def load_and_preprocess_image(image_bytes: bytes) -> Image.Image:
    """Membaca bytes citra, perbaiki orientasi EXIF, konversi RGB, dan resize 256x256."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    return img.resize(IMG_SIZE)


def extract_14_features(img_pil: Image.Image) -> dict[str, float]:
    """
    Mengekstrak 14 fitur inti dari citra PIL (256x256 RGB):
    - 9 Fitur Momen Warna RGB (mean, std, skew per kanal R, G, B)
    - 5 Fitur Tekstur Spasial GLCM Haralick (energy, entropy, contrast, correlation, homogeneity)
    """
    if img_pil.size != IMG_SIZE or img_pil.mode != "RGB":
        img_pil = img_pil.convert("RGB").resize(IMG_SIZE)

    arr = np.array(img_pil)
    feats: dict[str, float] = {}

    for idx, ch in enumerate(["r", "g", "b"]):
        vals = arr[:, :, idx].ravel().astype(np.float64)
        std_val = float(np.std(vals))
        feats[f"mean_{ch}"] = float(np.mean(vals))
        feats[f"std_{ch}"] = std_val
        if std_val < 1e-12:
            feats[f"skew_{ch}"] = 0.0
        else:
            skew_val = float(stats.skew(vals))
            feats[f"skew_{ch}"] = 0.0 if np.isnan(skew_val) else skew_val

    if _HAS_SKIMAGE:
        gray = _sk_rgb2gray(arr)
        gray_ubyte = _sk_img_as_ubyte(gray)
        angles = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
        glcm = _sk_graycomatrix(
            gray_ubyte,
            distances=[1],
            angles=angles,
            levels=256,
            symmetric=True,
            normed=True,
        )
        feats["glcm_energy"] = float(_sk_graycoprops(glcm, "energy").mean())
        feats["glcm_contrast"] = float(_sk_graycoprops(glcm, "contrast").mean())
        feats["glcm_correlation"] = float(_sk_graycoprops(glcm, "correlation").mean())
        feats["glcm_homogeneity"] = float(_sk_graycoprops(glcm, "homogeneity").mean())

        entropies = []
        for a in range(glcm.shape[3]):
            p_matrix = glcm[:, :, 0, a]
            mask = p_matrix > 0
            entropies.append(float(-np.sum(p_matrix[mask] * np.log2(p_matrix[mask]))))
        feats["glcm_entropy"] = float(np.mean(entropies))
    else:
        arr_f = arr.astype(np.float64) / 255.0
        gray = 0.2125 * arr_f[:, :, 0] + 0.7154 * arr_f[:, :, 1] + 0.0721 * arr_f[:, :, 2]
        gray_ubyte = np.clip(np.round(gray * 255.0), 0, 255).astype(np.uint8)
        feats.update(_compute_glcm_numpy(gray_ubyte))

    return feats
