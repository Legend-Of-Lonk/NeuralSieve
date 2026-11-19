from .base import LoadedModel, ModelLoader, LoaderRegistry
from .dav2 import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter
default_registry = LoaderRegistry()
default_registry.register(DAV2Loader())
__all__ = ["LoadedModel", "ModelLoader", "LoaderRegistry", "default_registry", "DAV2Loader", "DAV2InputAdapter", "DAV2OutputAdapter"]
