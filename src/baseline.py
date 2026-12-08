"""Classical baseline: Gabor filter bank + per-fabric Gaussian model of normal texture."""
import cv2
import numpy as np


def gabor_bank(wavelengths, n_orient):
    """List of (real kernel, imaginary kernel, smoothing sigma), one per scale/orientation."""
    bank = []
    for lam in wavelengths:
        sigma = 0.56 * lam                      # about one octave of bandwidth
        size = int(6 * sigma) | 1               # odd kernel size
        for k in range(n_orient):
            theta = np.pi * k / n_orient
            pair = []
            for psi in (0.0, np.pi / 2):
                kern = cv2.getGaborKernel((size, size), sigma, theta, lam, 1.0, psi,
                                          ktype=cv2.CV_32F)
                pair.append(kern - kern.mean())  # no response to flat regions
            bank.append((pair[0], pair[1], 0.5 * lam))
    return bank


class GaborBaseline:
    def __init__(self, cfg):
        g = cfg["gabor"]
        self.bank = gabor_bank(g["wavelengths"], g["n_orient"])
        self.n_pix = g["fit_pixels_per_image"]
        self.shrink = g["cov_shrinkage"]
        self.score_sigma = g["score_sigma"]
        self.seed = cfg.get("seed", 42)

    def features(self, img):
        """(H, W, channels) Gabor energy. Input: preprocessed uint8 image."""
        f = img.astype(np.float32)
        chans = []
        for re_k, im_k, smooth in self.bank:
            r = cv2.filter2D(f, -1, re_k, borderType=cv2.BORDER_REFLECT)
            i = cv2.filter2D(f, -1, im_k, borderType=cv2.BORDER_REFLECT)
            energy = cv2.GaussianBlur(np.sqrt(r * r + i * i), (0, 0), smooth)
            chans.append(np.log1p(energy))
        return np.stack(chans, axis=-1)

    def fit(self, images):
        """images: iterable of (preprocessed image, valid mask), defect-free only."""
        rng = np.random.default_rng(self.seed)
        samples = []
        for img, valid in images:
            feats = self.features(img)[valid]
            pick = rng.choice(len(feats), min(self.n_pix, len(feats)), replace=False)
            samples.append(feats[pick])
        data = np.concatenate(samples).astype(np.float64)
        cov = np.cov(data, rowvar=False)
        cov += self.shrink * np.trace(cov) / len(cov) * np.eye(len(cov))
        self.mean = data.mean(axis=0).astype(np.float32)
        self.inv = np.linalg.inv(cov).astype(np.float32)

    def score_map(self, img, valid):
        """Anomaly map (H, W). Zero where valid is False."""
        feats = self.features(img)
        diff = feats.reshape(-1, feats.shape[-1]) - self.mean
        dist = np.sqrt(np.maximum(((diff @ self.inv) * diff).sum(axis=1), 0))
        amap = dist.reshape(img.shape).astype(np.float32)
        amap = cv2.GaussianBlur(amap, (0, 0), self.score_sigma)
        amap[~valid] = 0
        return amap
