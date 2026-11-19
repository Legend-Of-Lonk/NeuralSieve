from ..base import Transform
from ._utils import is_spatial_image
class Grayscale(Transform):
    name = "grayscale"
    def __init__(self): super().__init__()
    def compatible(self, spec): return is_spatial_image(spec) and (spec.channels or 3) >= 3
    def apply(self, sample):
        if hasattr(sample, "convert") and sample.__class__.__module__.startswith("PIL"): return sample.convert("L").convert("RGB")
        return [[[sum(pixel) / len(pixel)] for pixel in row] for row in sample]
