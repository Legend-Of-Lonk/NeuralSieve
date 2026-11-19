from contextlib import contextmanager
from pathlib import Path
import sys
from .base import LoadedModel, ModelLoader

@contextmanager
def _external_import_path(path):
    path = str(Path(path).resolve()); old = list(sys.path)
    if path not in sys.path: sys.path.insert(0, path)
    try: yield
    finally: sys.path[:] = old

class DAV2InputAdapter:
    """Official DAV2 image preprocessing, isolated from core NeuralSieve transforms."""
    def __init__(self, project_path, input_size=518, device="cpu"):
        self.project_path, self.input_size, self.device = str(project_path), input_size, device
    def adapt(self, raw_image):
        try:
            import cv2, numpy as np, torch
            from torchvision.transforms import Compose
            with _external_import_path(self.project_path):
                from depth_anything_v2.util.transform import Resize, NormalizeImage, PrepareForNet
            if hasattr(raw_image, "convert"): raw_image = np.asarray(raw_image.convert("RGB"))
            raw_image = np.asarray(raw_image)
            if raw_image.ndim != 3 or raw_image.shape[2] != 3: raise ValueError("DAV2 input must be an RGB HWC image")
            h, w = raw_image.shape[:2]
            image = cv2.cvtColor(raw_image, cv2.COLOR_RGB2BGR)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB) / 255.0
            transform = Compose([Resize(width=self.input_size, height=self.input_size, resize_target=False, keep_aspect_ratio=True, ensure_multiple_of=14, resize_method="lower_bound", image_interpolation_method=cv2.INTER_CUBIC), NormalizeImage(mean=[.485, .456, .406], std=[.229, .224, .225]), PrepareForNet()])
            image = transform({"image": image})["image"]
            return {"tensor": torch.from_numpy(image).unsqueeze(0).to(self.device), "original_size": (h, w)}
        except ImportError as exc: raise RuntimeError("DAV2 preprocessing requires the external environment's torch, torchvision, numpy, and cv2") from exc

class DAV2OutputAdapter:
    def adapt(self, raw_output): return {"depth": raw_output}

class DAV2Loader(ModelLoader):
    name = "dav2"
    def load(self, project_spec, checkpoint=None, model_size="small", device="auto", allow_device_fallback=False, input_size=518, **options):
        project_path = Path(project_spec.path).resolve(); checkpoint = Path(checkpoint or "").resolve()
        if not project_path.is_dir(): raise FileNotFoundError(f"DAV2 external project does not exist: {project_path}")
        if not checkpoint.is_file(): raise FileNotFoundError(f"DAV2 checkpoint does not exist: {checkpoint}")
        try:
            import torch
            with _external_import_path(project_path):
                from depth_anything_v2.dpt import DepthAnythingV2
            requested = device
            if device == "auto": device = "cuda" if torch.cuda.is_available() else "mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"
            elif device == "cuda" and not torch.cuda.is_available():
                if allow_device_fallback: device = "cpu"
                else: raise RuntimeError("CUDA was requested for DAV2 but is unavailable; enable allow_device_fallback to use CPU")
            configs = {"small": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]}, "base": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]}, "large": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]}}
            if model_size not in configs: raise ValueError(f"unsupported DAV2 model_size: {model_size}")
            model = DepthAnythingV2(**configs[model_size]); model.load_state_dict(torch.load(checkpoint, map_location="cpu")); model.to(device).eval()
            def predict(prepared):
                with torch.no_grad(): depth = model(prepared["tensor"])
                depth = torch.nn.functional.interpolate(depth[:, None], prepared["original_size"], mode="bilinear", align_corners=True)[0, 0]
                return depth.detach().cpu().numpy()
            parameters = sum(parameter.numel() for parameter in model.parameters())
            return LoadedModel(predict, "pytorch", device, f"Depth Anything V2 {model_size}", str(checkpoint), str(project_path), parameters, {"requested_device": requested, "input_size": input_size, "semantics": "relative_depth", "orientation": "larger_is_nearer"}, model)
        except ImportError as exc: raise RuntimeError("DAV2 loading requires the external environment's PyTorch and project dependencies") from exc
