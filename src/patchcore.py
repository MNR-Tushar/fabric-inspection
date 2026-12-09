"""PatchCore: memory bank of normal patch features, nearest-neighbour anomaly score."""
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

from src.tiling import split_tiles, stitch

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def pick_device(name):
    if name == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return name


def build_backbone(name, pretrained=True):
    if name == "resnet18":
        weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        return torchvision.models.resnet18(weights=weights)
    if name == "wide_resnet50_2":
        weights = torchvision.models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        return torchvision.models.wide_resnet50_2(weights=weights)
    raise ValueError(f"unknown backbone {name}")


def greedy_coreset(x, n, proj_dim=128, seed=0):
    """Greedy k-center selection on a random projection. Returns indices (long tensor)."""
    total = x.shape[0]
    if n >= total:
        return torch.arange(total)
    gen = torch.Generator().manual_seed(seed)
    proj = (torch.randn(x.shape[1], proj_dim, generator=gen) / proj_dim ** 0.5).to(x.device)
    z = (x @ proj).contiguous()
    z_sq = (z * z).sum(1)
    chosen = torch.empty(n, dtype=torch.long, device=x.device)
    c0 = int(torch.randint(total, (1,), generator=gen))
    chosen[0] = c0
    nearest = z_sq + z_sq[c0] - 2.0 * (z @ z[c0])
    for k in range(1, n):
        c = int(torch.argmax(nearest))
        chosen[k] = c
        d2 = z_sq + z_sq[c] - 2.0 * (z @ z[c])
        nearest = torch.minimum(nearest, d2)
    return chosen.cpu()


class PatchCore:
    def __init__(self, cfg, pretrained=True):
        self.cfg = cfg
        self.device = pick_device(cfg.get("device", "auto"))
        self.net = build_backbone(cfg["backbone"], pretrained).eval().to(self.device)
        self.layers = cfg["layers"]
        self.bank = None

    # ---- features ----
    def _forward(self, x):
        net, out = self.net, {}
        x = net.maxpool(net.relu(net.bn1(net.conv1(x))))
        for name in ("layer1", "layer2", "layer3", "layer4"):
            x = getattr(net, name)(x)
            out[name] = x
            if name == max(self.layers):
                break
        return [out[name] for name in self.layers]

    @torch.no_grad()
    def embed(self, tiles):
        """list of 2-D uint8 tiles -> (B, h, w, D) patch features."""
        batch = torch.from_numpy(np.stack(tiles)).float().div(255).unsqueeze(1)
        batch = batch.repeat(1, 3, 1, 1)
        batch = ((batch - MEAN) / STD).to(self.device)
        k = self.cfg.get("pool_kernel", 3)
        feats = [F.avg_pool2d(f, k, 1, k // 2) for f in self._forward(batch)]
        size = feats[0].shape[-2:]
        feats = [feats[0]] + [F.interpolate(f, size=size, mode="bilinear", align_corners=False)
                              for f in feats[1:]]
        x = torch.cat(feats, dim=1).permute(0, 2, 3, 1)
        dim = self.cfg.get("feature_dim")
        if dim and dim < x.shape[-1]:
            b, h, w, c = x.shape
            x = F.adaptive_avg_pool1d(x.reshape(-1, 1, c), dim).reshape(b, h, w, dim)
        return x

    def embed_batches(self, tiles):
        size = self.cfg.get("batch_size", 16)
        return torch.cat([self.embed(tiles[i:i + size]) for i in range(0, len(tiles), size)])

    def _tiles(self, img, valid):
        """Tiles of the image and of the valid mask (None positions if not tiled)."""
        if self.cfg["tiling"]:
            size, stride = self.cfg["tile_size"], self.cfg["tile_stride"]
            tiles, pos = split_tiles(img, size, stride)
            vtiles, _ = split_tiles(valid.astype(np.uint8), size, stride)
            return tiles, vtiles, pos
        r = self.cfg["resize"]
        return ([cv2.resize(img, (r, r), interpolation=cv2.INTER_AREA)],
                [cv2.resize(valid.astype(np.uint8), (r, r), interpolation=cv2.INTER_NEAREST)],
                None)

    # ---- fit ----
    def fit(self, images, log=print):
        """images: iterable of (preprocessed image, valid mask), defect-free only."""
        parts = []
        for img, valid in images:
            tiles, vtiles, _ = self._tiles(img, valid)
            feats = self.embed_batches(tiles)                       # (T, h, w, D)
            h, w = feats.shape[1:3]
            keep = torch.from_numpy(np.stack(
                [cv2.resize(v.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA) > 0.5
                 for v in vtiles]))
            parts.append(feats[keep.to(feats.device)].cpu())
        feats = torch.cat(parts).to(self.device)
        n = max(1, int(len(feats) * self.cfg["coreset_ratio"]))
        log(f"  patches {len(feats)} -> coreset {n}")
        idx = greedy_coreset(feats, n, self.cfg.get("coreset_proj_dim", 128),
                             self.cfg.get("seed", 0))
        self.bank = feats[idx.to(feats.device)].contiguous()

    # ---- score ----
    @torch.no_grad()
    def patch_scores(self, feats):
        """Distance of every patch to its nearest memory-bank vector (exact, faster than cdist)."""
        if getattr(self, "_bank_ref", None) is not self.bank:      # cache once per bank
            self._bank_ref = self.bank
            self._bank_t = self.bank.T.contiguous()
            self._bank_sq = (self.bank * self.bank).sum(1)
        flat = feats.reshape(-1, feats.shape[-1])
        out = []
        for chunk in flat.split(512):               # small chunks stay in the CPU cache
            d2 = torch.addmm(self._bank_sq, chunk, self._bank_t, alpha=-2)   # |b|^2 - 2 c.b
            out.append((d2.min(dim=1).values + (chunk * chunk).sum(1)).clamp_min(0).sqrt())
        return torch.cat(out).reshape(feats.shape[:-1])

    def score_map(self, img, valid, timings=None):
        """Anomaly map (H, W) of the full image. Zero where valid is False.

        Tiles that contain no fabric at all are skipped (no effect on the valid area).
        `timings`: optional dict that collects seconds per stage."""
        clock = time.perf_counter
        t0 = clock()
        tiles, vtiles, pos = self._tiles(img, valid)
        active = [i for i, v in enumerate(vtiles) if v.any()]
        if not active:
            return np.zeros(img.shape, np.float32)
        feats = self.embed_batches([tiles[i] for i in active])
        t1 = clock()
        part = self.patch_scores(feats)                             # (active, h, w)
        t2 = clock()
        scores = torch.zeros((len(tiles),) + tuple(part.shape[1:]), device=part.device)
        scores[active] = part
        size = tiles[0].shape
        scores = F.interpolate(scores.unsqueeze(1), size=size, mode="bilinear",
                               align_corners=False).squeeze(1).cpu().numpy()
        if pos is None:
            amap = cv2.resize(scores[0], img.shape[::-1], interpolation=cv2.INTER_LINEAR)
        else:
            amap = stitch(list(scores), pos, img.shape)
        amap = cv2.GaussianBlur(amap.astype(np.float32), (0, 0), self.cfg.get("score_sigma", 4))
        amap[~valid] = 0
        if timings is not None:
            for name, sec in (("features", t1 - t0), ("nearest_neighbour", t2 - t1),
                              ("stitch_blur", clock() - t2)):
                timings[name] = timings.get(name, 0.0) + sec
        return amap

    # ---- save / load ----
    def save(self, path):
        """Bank + backbone weights in one file, so the demo runs offline."""
        torch.save({"bank": self.bank.cpu(), "cfg": self.cfg,
                    "backbone": {k: v.cpu() for k, v in self.net.state_dict().items()}}, path)
        return self.bank.numel() * 4 / 1e6                           # bank size in MB

    @classmethod
    def load(cls, path, cfg):
        data = torch.load(path, map_location="cpu", weights_only=True)
        saved = {k: data["cfg"][k] for k in ("backbone", "layers")}
        model = cls({**cfg, **saved}, pretrained=False)
        model.net.load_state_dict(data["backbone"])
        model.bank = data["bank"].to(model.device)
        return model
