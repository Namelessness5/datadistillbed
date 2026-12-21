"""Generate non-identifying model overrides; keep sampled optimizer settings intact."""
import argparse
import json
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
EXAMPLE = BASE.parent / 'origin_exp/code/tools/configs/example.json'
PROFILES = {'cifar10': {}, 'cifar100': {}, 'cifar100_resnet': {'model_name': 'low_res_resnet18', 'model': 'resnet'}, 'cifar10_resnet': {'model_name': 'low_res_resnet18', 'model': 'resnet'}, 'imagenet': {'model_name': 'resnet18', 'model': 'resnet', 'use_amp': True}, 'imagenette': {'model': 'ConvNetD5', 'imagenette128': True}, 'imagenette_resnet': {'model_name': 'resnet18', 'model': 'resnet'}, 'tiny_convnet': {'model_name': 'ConvNetD4', 'model': 'ConvNetD4'}, 'tiny_resnet': {'model_name': 'low_res_resnet18', 'model': 'resnet'}}


def load_profile(profile):
    key = Path(profile).stem.removeprefix('origin_').replace('-', '_')
    if key not in PROFILES:
        raise ValueError(f'Unknown profile {profile!r}; choose from {sorted(PROFILES)}')
    values = json.loads(EXAMPLE.read_text(encoding='utf-8'))
    values.update(PROFILES[key])
    return values


def write_profile(profile, output):
    output = Path(output)
    values = load_profile(profile)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(values, indent=2) + '\n', encoding='utf-8')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    write_profile(args.profile, args.output)
