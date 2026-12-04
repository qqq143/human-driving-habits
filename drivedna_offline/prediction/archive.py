"""Read a completed historical run after raw files move; never fit or evaluate."""
from pathlib import Path
from .common import require_inside,load_sealed,file_digest
from .report import load_result


def completed(folder):
    from drivedna_offline.round8.data import archived_source_path
    folder=require_inside(folder)
    result=load_result(folder)
    manifest=load_sealed(folder/'source_manifest.json')
    if file_digest(manifest['index_path'])!=manifest['index_sha256']: raise ValueError('Archived index changed')
    for entry in manifest['entries']:
        archived_source_path(entry,Path(manifest['index_path']).parent)
    return result,load_sealed(folder/'frozen_model.json')
