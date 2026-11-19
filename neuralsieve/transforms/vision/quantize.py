from ..base import Transform
from ._utils import is_spatial_image
class Quantize(Transform):
    name = "quantize"
    def __init__(self, bits=2): self.bits = bits; super().__init__(bits=bits)
    def compatible(self, spec): return is_spatial_image(spec) and spec.values == "continuous"
    def apply(self, sample):
        if hasattr(sample, "point") and sample.__class__.__module__.startswith("PIL"):
            levels = 2 ** self.bits - 1
            return sample.point(lambda value: round(value / 255 * levels) / levels * 255)
        levels = 2 ** self.bits - 1
        return [[[round(max(0, min(1, value)) * levels) / levels for value in pixel] for pixel in row] for row in sample]
