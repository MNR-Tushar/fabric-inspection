"""Find dataset files from the relative paths stored in the split lists."""
from pathlib import Path


class Resolver:
    """root/rel if it exists. AITEX file names are unique, so a different folder
    layout (for example on Kaggle) is handled by looking the file name up."""

    def __init__(self, root, dataset):
        self.root, self.dataset, self.index, self.fallback = Path(root), dataset, None, 0

    def path(self, rel):
        direct = self.root / rel
        if direct.exists():
            return direct
        if self.dataset != "aitex":
            raise SystemExit(f"Missing file: {direct}")
        if self.index is None:
            self.index = {p.name: p for p in self.root.rglob("*.png")}
        name = Path(rel).name
        if name not in self.index:
            raise SystemExit(f"Cannot find {name} under {self.root}")
        self.fallback += 1
        return self.index[name]
