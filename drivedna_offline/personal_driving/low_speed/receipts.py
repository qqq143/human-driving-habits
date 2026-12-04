"""Verify an identification archive in both project Python environments."""
from pathlib import Path

from drivedna_offline.simulation.common import ROOT, file_digest, read_json


def verify_capture(folder):
    folder = Path(folder).resolve()
    folder.relative_to((ROOT / 'reports/low_speed').resolve())
    manifest = read_json(folder / 'manifest.json')
    if manifest.get('schema') != 'low-speed-capture-v1' or manifest['status'] == 'running':
        raise ValueError('Capture not finalized')
    for name, checksum in manifest['artifacts'].items():
        path = (folder / name).resolve()
        path.relative_to(folder)
        if file_digest(path) != checksum:
            raise ValueError('Capture artifact changed: ' + name)
    if any(plan['role'] not in ('train', 'validation') for plan in manifest['config']['plans']):
        raise ValueError('Test roles forbidden')
    return manifest


def parent_training_capture(receipt):
    """Resolve optional supplementary-training provenance before fitting or use."""
    parent = receipt['config'].get('parent_training')
    if parent is None:
        return None
    folder = (ROOT / parent['capture']).resolve()
    if file_digest(folder / 'manifest.json') != parent['sha256']:
        raise ValueError('Parent training receipt changed')
    source = verify_capture(folder)
    if source['status'] != 'passed' or source['source_kind'] != 'carla_simulation':
        raise ValueError('Incomplete parent training capture')
    for key in ('map_hash', 'vehicle', 'route'):
        if source['suite'][key] != receipt['suite'][key]:
            raise ValueError('Parent identification geometry/vehicle differs')
    for key in ('velocity_signal','model','rollout'):
        if source['config'][key] != receipt['config'][key]:
            raise ValueError('Parent signal definition or acceptance protocol differs')
    return folder, source
