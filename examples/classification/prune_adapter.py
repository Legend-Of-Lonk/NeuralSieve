"""ResNet-18/ImageNet-dog adapter for the generic NeuralSieve pruner."""
import copy
from pathlib import Path
import torch
from PIL import Image
from torchvision.datasets import ImageFolder
from torchvision.models import resnet18, ResNet18_Weights

from .dog_evaluator import DogRecognitionEvaluator


class ResNetClassificationBackend:
    name = 'resnet18_torchvision'

    def __init__(self, transform, device):
        self.transform = transform
        self.device = device

    def predict(self, model, sample):
        with torch.no_grad():
            image = sample['image'].unsqueeze(0).to(self.device)
            return model(image)[0].detach().cpu().numpy()

    def materialize(self, model, component_ids):
        result = copy.deepcopy(model)
        channel_parts = {}
        removed_blocks = {}
        for component in sorted(component_ids, reverse=True):
            if '.channel' in component:
                import re
                match = re.fullmatch(r'model\.(layer\d+)\[(\d+)\]\.channel(\d+)\[(\d+)\]', component)
                if not match: raise ValueError(f'unsupported ResNet channel component: {component}')
                stage, block, group_size, group = match.groups()
                channel_parts.setdefault((stage, int(block), int(group_size)), set()).update(range(int(group) * int(group_size), (int(group) + 1) * int(group_size)))
                continue
            if not component.startswith('model.'):
                raise ValueError(f'unsupported ResNet component: {component}')
            stage, index = component.removeprefix('model.').split('[', 1)
            index = int(index.rstrip(']'))
            removed_blocks.setdefault(stage, set()).add(index)
        for stage, indices in removed_blocks.items():
            for index in sorted(indices, reverse=True):
                getattr(result, stage).__delitem__(index)
        for (stage, block_index, group_size), removed in channel_parts.items():
            compacted_index = block_index - sum(previous < block_index for previous in removed_blocks.get(stage, set()))
            block = getattr(result, stage)[compacted_index]
            width = block.conv1.out_channels
            keep = [i for i in range(width) if i not in removed]
            if not keep: raise ValueError('cannot remove every internal ResNet channel')
            old_conv1, old_bn1, old_conv2 = block.conv1, block.bn1, block.conv2
            conv1 = torch.nn.Conv2d(old_conv1.in_channels, len(keep), old_conv1.kernel_size, old_conv1.stride, old_conv1.padding, bias=old_conv1.bias is not None)
            bn1 = torch.nn.BatchNorm2d(len(keep), eps=old_bn1.eps, momentum=old_bn1.momentum, affine=old_bn1.affine, track_running_stats=old_bn1.track_running_stats)
            conv2 = torch.nn.Conv2d(len(keep), old_conv2.out_channels, old_conv2.kernel_size, old_conv2.stride, old_conv2.padding, bias=old_conv2.bias is not None)
            conv1 = conv1.to(old_conv1.weight.device, old_conv1.weight.dtype); bn1 = bn1.to(old_bn1.weight.device, old_bn1.weight.dtype); conv2 = conv2.to(old_conv2.weight.device, old_conv2.weight.dtype)
            with torch.no_grad():
                conv1.weight.copy_(old_conv1.weight[keep])
                if old_conv1.bias is not None: conv1.bias.copy_(old_conv1.bias[keep])
                if old_bn1.affine: bn1.weight.copy_(old_bn1.weight[keep]); bn1.bias.copy_(old_bn1.bias[keep])
                if old_bn1.track_running_stats: bn1.running_mean.copy_(old_bn1.running_mean[keep]); bn1.running_var.copy_(old_bn1.running_var[keep])
                conv2.weight.copy_(old_conv2.weight[:, keep])
                if old_conv2.bias is not None: conv2.bias.copy_(old_conv2.bias)
            block.conv1, block.bn1, block.conv2 = conv1, bn1, conv2
        before = sum(p.numel() for p in model.parameters())
        after = sum(p.numel() for p in result.parameters())
        return result.eval(), {
            'physical_pruning_status': 'physically_materialized',
            'materializer': self.__class__.__name__, 'removed_components': list(component_ids),
            'parameter_count_before': before, 'parameter_count_after': after,
            'parameter_equivalent_removed': before - after,
            'compression_fraction': (before - after) / before,
        }

    def discover_components(self, model, granularity=0, family='combined'):
        # These are the last residual blocks of each stage, which can be
        # physically removed without changing stage channel dimensions.
        if family == 'blocks' or granularity <= 5:
            return [f'model.{stage}[1]' for stage in ('layer1', 'layer2', 'layer3', 'layer4')]
        group_size = 1 if granularity >= 10 else 8
        components = []
        if family == 'combined':
            components.extend(f'model.{stage}[1]' for stage in ('layer1', 'layer2', 'layer3', 'layer4'))
        for stage in ('layer1', 'layer2', 'layer3', 'layer4'):
            for block_index, block in enumerate(getattr(model, stage)):
                width = block.conv1.out_channels
                for group in range((width + group_size - 1) // group_size):
                    components.append(f'model.{stage}[{block_index}].channel{group_size}[{group}]')
        return components

    def capabilities(self):
        return {'granularity_levels': {0: 'residual blocks', 6: '8-channel internal BasicBlock groups', 10: 'individual internal BasicBlock channels'},
                'physical_channel_reduction': True}


def build(config):
    checkpoint = Path(config.get('checkpoint', 'results/model_weights/hub/checkpoints/resnet18-f37072fd.pth'))
    model = resnet18(weights=None)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    requested_device = config.get('device', 'auto')
    device = 'cuda' if requested_device == 'auto' and torch.cuda.is_available() else requested_device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda' and not torch.cuda.is_available():
        if config.get('allow_device_fallback', True):
            device = 'cpu'
        else:
            raise RuntimeError('CUDA was requested for ResNet but is unavailable')
    model.to(device).eval()
    weights = ResNet18_Weights.DEFAULT
    root = Path(config.get('dataset_root', 'data/imagenet-mini/imagenet-mini/val'))
    dataset = ImageFolder(root)
    transform = weights.transforms()
    dog_classes = set(range(151, 269))
    dog = [(path, label) for path, label in dataset.samples if label in dog_classes]
    non_dog = [(path, label) for path, label in dataset.samples if label not in dog_classes]
    limit = int(config.get('samples_per_class', 25))
    selected = dog[:limit] + non_dog[:limit]
    samples = [{'image': transform(Image.open(path).convert('RGB')), 'label': label, 'path': path} for path, label in selected]
    return {
        'model': model, 'backend': ResNetClassificationBackend(transform, device),
        'evaluator': DogRecognitionEvaluator(dog_classes), 'samples': samples,
        'task_identifier': 'imagenet_dog_superclass', 'contract_id': 'dog_recognition_v1',
    }
