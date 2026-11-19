class TransformRegistry:
    def __init__(self): self._items = {}
    def register(self, transform): self._items[transform.name] = transform; return transform
    def get(self, name): return self._items[name]
    def all(self): return dict(self._items)
