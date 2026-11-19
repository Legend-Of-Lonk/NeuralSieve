from ..base import Transform
from ._utils import is_spatial_image
class GaussianBlur(Transform):
    name = "gaussian_blur"
    def __init__(self, sigma=1.0): self.sigma = sigma; super().__init__(sigma=sigma)
    def compatible(self, spec): return is_spatial_image(spec)
    def apply(self, sample):
        if hasattr(sample, "filter") and sample.__class__.__module__.startswith("PIL"):
            from PIL import ImageFilter
            return sample.filter(ImageFilter.GaussianBlur(self.sigma))
        radius = max(1, round(self.sigma)); h, w, c = len(sample), len(sample[0]), len(sample[0][0]); out = []
        for y in range(h):
            row = []
            for x in range(w):
                vals = [sample[yy][xx] for yy in range(max(0, y-radius), min(h, y+radius+1)) for xx in range(max(0, x-radius), min(w, x+radius+1))]
                row.append([sum(pixel[k] for pixel in vals) / len(vals) for k in range(c)])
            out.append(row)
        return out
