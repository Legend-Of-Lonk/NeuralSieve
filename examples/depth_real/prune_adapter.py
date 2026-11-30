"""DAV2 backend for the unified ``neuralsieve.prune`` workflow."""

from pathlib import Path

import torch

from neuralsieve import DAV2StructuredMaterializer, TorchHookProfiler
from neuralsieve.data import ImageFolderDataset
from neuralsieve.depth import DepthPreservationEvaluator
from neuralsieve.loaders import DAV2InputAdapter, DAV2Loader, DAV2OutputAdapter


class DAV2TaskEvaluator(DepthPreservationEvaluator):
    """Depth evaluator with the scalar required by generic search.

    The individual depth metrics remain authoritative and are returned
    unchanged. ``evaluator_quality`` is only the search ordering signal: an
    equal-weight mean of stable bounded preservation metrics, with normalized
    error converted into preservation as ``1 - error``. Fine-gradient
    correlations remain in the raw metric vector; degenerate constant-gradient
    images are not allowed to make the scalar baseline artificially fail.
    """

    version = "dav2_depth_vector_v1"

    def evaluate(self, references, candidates, samples):
        metrics = super().evaluate(references, candidates, samples)
        if not metrics:
            return metrics
        components = {
            "correlation_preservation": max(0.0, min(1.0, metrics.get("correlation_preservation", 0.0))),
            "edge_f1": max(0.0, min(1.0, metrics.get("edge_f1", 0.0))),
            "gradient_preservation": max(0.0, min(1.0, metrics.get("gradient_preservation", 0.0))),
            "ordinal_preservation": max(0.0, min(1.0, metrics.get("ordinal_preservation", 0.0))),
            "normalized_error_preservation": max(0.0, min(1.0, 1.0 - metrics.get("normalized_error", 0.0))),
        }
        metrics["evaluator_quality"] = sum(components.values()) / len(components)
        metrics["evaluator_quality_components"] = components
        metrics["evaluator_version"] = self.version
        return metrics


class DAV2PruneBackend:
    name = "dav2"

    def __init__(
        self,
        input_adapter,
        output_adapter,
        materializer,
        device,
        batch_size=4,
        cache_inputs=True,
    ):
        self.input_adapter = input_adapter
        self.output_adapter = output_adapter
        self.materializer = materializer
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.cache_inputs = bool(cache_inputs)
        self._prepared_cache = {}
        self._reported_device = False

    def _prepare(self, sample):
        key = None
        if self.cache_inputs and isinstance(sample, dict):
            key = sample.get("identifier") or sample.get("path")
        if key is not None and key in self._prepared_cache:
            return self._prepared_cache[key]
        prepared = self.input_adapter.adapt(
            sample["image"] if isinstance(sample, dict) else sample
        )
        if key is not None:
            self._prepared_cache[key] = prepared
        return prepared

    def prepare_samples(self, samples, progress=None):
        """Preprocess and stage every input before model evaluation begins."""
        if not self.cache_inputs:
            return
        total = len(samples)
        if progress is not None:
            progress(0, total)
        for index, sample in enumerate(samples, start=1):
            self._prepare(sample)
            if progress is not None:
                progress(index, total)

    def _report_devices(self, model, tensor):
        parameter = next(model.parameters(), None)
        if parameter is not None and parameter.device != tensor.device:
            model = model.to(tensor.device)
        if not self._reported_device:
            parameter_device = next(model.parameters()).device if parameter is not None else "unknown"
            print(
                f"DAV2 inference devices: model={parameter_device} input={tensor.device} "
                f"batch_size={self.batch_size} input_cache={self.cache_inputs}",
                flush=True,
            )
            self._reported_device = True
        return model

    def predict(self, model, sample):
        prepared = self._prepare(sample)
        # Deep-copied candidates normally retain their CUDA placement, but make
        # the backend boundary explicit so a materializer cannot accidentally
        # return a CPU candidate while the input adapter is on CUDA.
        model = self._report_devices(model, prepared["tensor"])
        with torch.no_grad():
            depth = model(prepared["tensor"])
        depth = torch.nn.functional.interpolate(
            depth[:, None], prepared["original_size"], mode="bilinear", align_corners=True
        )[0, 0].detach().cpu().numpy()
        return self.output_adapter.adapt(depth)

    def predict_batch(self, model, samples):
        """Run same-shaped DAV2 inputs together while preserving sample order.

        DAV2's aspect-preserving preprocessing can produce different spatial
        sizes. We therefore batch only compatible tensors; this avoids padding
        or resizing changes that would alter the scientific measurement.
        """
        prepared = [self._prepare(sample) for sample in samples]
        outputs = [None] * len(prepared)
        groups = {}
        for index, item in enumerate(prepared):
            key = tuple(item["tensor"].shape[1:])
            groups.setdefault(key, []).append(index)
        for indices in groups.values():
            for start in range(0, len(indices), self.batch_size):
                batch_indices = indices[start : start + self.batch_size]
                batch = torch.cat(
                    [prepared[index]["tensor"] for index in batch_indices], dim=0
                )
                model = self._report_devices(model, batch)
                with torch.no_grad():
                    depths = model(batch)
                for offset, index in enumerate(batch_indices):
                    item = prepared[index]
                    depth = torch.nn.functional.interpolate(
                        depths[offset : offset + 1, None],
                        item["original_size"],
                        mode="bilinear",
                        align_corners=True,
                    )[0, 0].detach().cpu().numpy()
                    outputs[index] = self.output_adapter.adapt(depth)
        return outputs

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
            batch_size=config.get("inference_batch_size", 4),
            cache_inputs=config.get("cache_preprocessed_inputs", True),
        ),
        "evaluator": DAV2TaskEvaluator(),
        "samples": samples[: int(config.get("sample_limit", len(samples)))],
        "task_identifier": "depth_real_dav2",
        "contract_id": config.get("contract_id", "dav2_demo_v1"),
    }
