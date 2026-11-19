"""Config-driven NeuralSieve evaluation entrypoint."""
import argparse
import importlib
from pathlib import Path


def load_runner(spec):
    module_name, function_name = spec.split(':', 1)
    return getattr(importlib.import_module(module_name), function_name)


def main():
    import yaml
    parser = argparse.ArgumentParser(description='Run a configured NeuralSieve pipeline')
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    load_runner(config['runner'])(config)


if __name__ == '__main__':
    main()
