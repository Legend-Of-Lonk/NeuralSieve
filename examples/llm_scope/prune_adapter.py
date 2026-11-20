"""User-owned Qwen adapter for the generic ``neuralsieve.prune`` command."""
import importlib
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .conditional_probe import EXPANDED_PROMPTS
from .evaluator import ArithmeticScopeEvaluator
from .qwen_materializer import QwenMaterializer


class QwenPruneBackend:
    name = 'qwen2'

    def __init__(self, tokenizer, materializer, device, max_new_tokens):
        self.tokenizer = tokenizer; self.materializer = materializer
        self.device = device; self.max_new_tokens = max_new_tokens

    def predict(self, model, sample):
        text = self.tokenizer.apply_chat_template([{'role': 'user', 'content': sample['prompt']}], tokenize=False, add_generation_prompt=True)
        encoded = self.tokenizer(text, return_tensors='pt').to(self.device)
        with torch.no_grad():
            generated = model.generate(**encoded, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self.tokenizer.decode(generated[0][encoded['input_ids'].shape[1]:], skip_special_tokens=True).strip()

    def materialize(self, model, component_ids):
        return self.materializer.materialize(model, component_ids)

    def discover_components(self, model, granularity=0):
        layers = model.model.layers
        if granularity <= 1:
            return [f'model.layers[{i}]' for i in range(len(layers))]
        if granularity <= 5:
            return self.materializer.discover_components(model)
        # Fine levels retain coarse structural candidates and add 32-neuron
        # MLP slices. The backend can later expose smaller units as supported.
        coarse = self.materializer.discover_components(model)
        fine = self.materializer.discover_fine_mlp_components(model, unit_size=32)
        return coarse + fine

    def capabilities(self):
        return {'granularity_levels': {0: 'transformer layers', 5: 'attention/MLP groups', 8: '32-neuron MLP units', 10: 'backend maximum'}}


def build(config):
    model_name = config.get('model', 'Qwen/Qwen2.5-0.5B-Instruct')
    device_name = config.get('device', 'auto')
    device = torch.device('cuda' if device_name == 'cuda' or (device_name == 'auto' and torch.cuda.is_available()) else 'cpu')
    offline = bool(config.get('offline', False))
    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=offline)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype='auto', local_files_only=offline).to(device).eval()
    backend = QwenPruneBackend(tokenizer, QwenMaterializer(), device, int(config.get('max_new_tokens', 24)))
    evaluator_spec = config.get('evaluator')
    if evaluator_spec:
        module_name, class_name = evaluator_spec.split(':', 1)
        evaluator = getattr(importlib.import_module(module_name), class_name)()
    else:
        evaluator = ArithmeticScopeEvaluator()
    return {'model': model, 'backend': backend, 'evaluator': evaluator,
            'samples': EXPANDED_PROMPTS, 'task_identifier': 'llm_exact_arithmetic_v2',
            'contract_id': 'exact_arithmetic_v2'}
