from pathlib import Path

class ImageFolderDataset:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    def __init__(self, path):
        self.path = Path(path).resolve()
        if not self.path.is_dir(): raise FileNotFoundError(f"image dataset directory does not exist: {self.path}")
        self.files = sorted(file for file in self.path.rglob("*") if file.suffix.lower() in self.extensions)
        if not self.files: raise ValueError(f"image dataset directory contains no supported images: {self.path}")
    def __len__(self): return len(self.files)
    def __iter__(self):
        from PIL import Image
        for file in self.files: yield {"image": Image.open(file).convert("RGB"), "identifier": str(file)}
