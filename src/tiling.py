"""Cut wide images into overlapping tiles and stitch score maps back."""
import numpy as np


def tile_starts(length, size, stride):
    """Left edges of the tiles. The last tile always touches the image end."""
    if length < size:
        raise ValueError(f"image side {length} is smaller than tile size {size}")
    starts = list(range(0, length - size + 1, stride))
    if starts[-1] != length - size:
        starts.append(length - size)
    return starts


def split_tiles(img, size, stride):
    """Returns (list of tiles, list of (y, x) positions)."""
    positions = [(y, x)
                 for y in tile_starts(img.shape[0], size, stride)
                 for x in tile_starts(img.shape[1], size, stride)]
    tiles = [img[y:y + size, x:x + size] for y, x in positions]
    return tiles, positions


def stitch(maps, positions, shape):
    """Put tile maps back together, averaging where tiles overlap."""
    total = np.zeros(shape, dtype=np.float32)
    count = np.zeros(shape, dtype=np.float32)
    for tile, (y, x) in zip(maps, positions):
        h, w = tile.shape
        total[y:y + h, x:x + w] += tile
        count[y:y + h, x:x + w] += 1
    return total / count
