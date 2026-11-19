from ..base import Transform
from ._utils import is_spatial_image, resize
class Resize(Transform):
    name = "resize"
    def __init__(self, width, height=None):
        self.width, self.height = width, height or width
        super().__init__(width=self.width, height=self.height)
    def compatible(self, spec): return is_spatial_image(spec)
    def apply(self, sample): return resize(sample, self.width, self.height)
