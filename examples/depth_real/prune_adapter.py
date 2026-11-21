"""DAV2 backend for the unified ``neuralsieve.prune`` workflow."""

from pathlib import Path

import torch

from neuralsieve import DAV2StructuredMaterializer, TorchHookProfiler
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter


class DAV2PruneBackend:
    name = "dav2"

    def __init__(self, input_adapter, output_adapter, materializer, device):
        self.input_adapter = input_adapter
        self.output_adapter = output_adapter
        self.materializer = materializer
        self.device = device
        self._reported_device = False

    def predict(self, model, sample):
        prepared = self.input_adapter.adapt(sample["image"] if isinstance(sample, dict) else sample)
        # Deep-copied candidates normally retain their CUDA placement, but make
        # the backend boundary explicit so a materializer cannot accidentally
        # return a CPU candidate while the input adapter is on CUDA.
        parameter = next(model.parameters(), None)
        if parameter is not None and parameter.device != prepared["tensor"].device:
            model = model.to(prepared["tensor"].device)
        if not self._reported_device:
            parameter_device = next(model.parameters()).device if parameter is not None else "unknown"
            print(
                f"DAV2 inference devices: model={parameter_device} input={prepared['tensor'].device}",
                flush=True,
            )
            self._reported_device = True
        with torch.no_grad():
            depth = model(prepared["tensor"])
        depth = torch.nn.functional.interpolate(
            depth[:, None], prepared["original_size"], mode="bilinear", align_corners=True
        )[0, 0].detach().cpu().numpy()
        return self.output_adapter.adapt(depth)

    def materialize(self, model, component_ids):
        altered, metadata = self.materializer.materialize_components(
            model, component_ids, "dav2_demo"
        )
        if hasattr(metadata, "to_dict"):
            metadata = metadata.to_dict()
        before = metadata.get("parameter_count_before")
        after = metadata.get("parameter_count_after")
        metadata.setdefault(
            "compression_fraction", (before - after) / before if before else 0.0
        )
        return altered.to(self.device).eval(), metadata

    def discover_components(self, model, granularity=0):
        types = ("transformer_block",) if granularity <= 1 else ("transformer_block", "mlp_group")
        return [component.component_id for component in TorchHookProfiler(types).discover_components(model)]

    def capabilities(self):
        return {
            "granularity_levels": {
                0: "transformer blocks",
                5: "transformer blocks and 256-neuron MLP groups",
                10: "backend maximum",
            },
            "physical_materialization": True,
        }


def build(config):
    project = config["external_projects"]["dav2"]
    teacher = config["teacher"]
    loaded = DAV2Loader().load(
        type("Project", (), {"path": project["path"]})(),
        teacher["checkpoint"],
        model_size=teacher.get("model_size", "small"),
        device=teacher.get("device", "auto"),
        allow_device_fallback=teacher.get("allow_device_fallback", False),
    )
    print(f"DAV2 device: {loaded.device}", flush=True)
    samples = list(ImageFolderDataset(config["dataset"]["path"]))
    return {
        "model": loaded.model,
        "backend": DAV2PruneBackend(
            DAV2InputAdapter(project["path"], device=loaded.device),
            DAV2OutputAdapter(),
            DAV2StructuredMaterializer(),
            loaded.device,
        ),
        "evaluator": DepthPreservationEvaluator(),
        "samples": samples[: int(config.get("sample_limit", len(samples)))],
        "task_identifier": "depth_real_dav2",
        "contract_id": config.get("contract_id", "dav2_demo_v1"),
    }
