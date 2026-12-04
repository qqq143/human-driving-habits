"""Independent archives; never mutate old models, driver profiles or controls."""
from pathlib import Path
import ctypes
from ctypes import wintypes
import os

from drivedna_offline.prediction.common import (ROOT, load_task, versions, source_hashes as old_hashes,
    check_sources, write_once, load_sealed, seal, file_digest, read_json, write_json, utc_now, digest, require_inside)

CONFIG = ROOT / 'configs/round8.json'
REPORTS = ROOT / 'reports/round8'


def config_load(path=CONFIG):
    c = read_json(path)
    if c['protocol'] != 'round8-shared-forecast-v1' or c['seed'] != 42:
        raise ValueError('Unsupported round eight protocol')
    if [c['split'][k] for k in ('train_fraction','validation_fraction','test_fraction')] != [.6,.2,.2]:
        raise ValueError('Splitting fractions must be predeclared 60/20/20')
    if c['profiles']['features'] != ['acceleration_mps2.p50','deceleration_mps2.p50','jerk_abs_mps3.p50'] or c['profiles']['interactions']:
        raise ValueError('Unsupported profile feature scheme')
    if c['profiles']['minimum_users'] < 2 or c['profiles']['minimum_metric_samples'] < 30:
        raise ValueError('Insufficient profile evidence threshold')
    if c['max_window_array_bytes'] <= 0:
        raise ValueError('Invalid memory budget')
    return c


def code_hashes():
    hashes = old_hashes()
    for folder in ('round8','profiles'):
        hashes.update({str(p.relative_to(ROOT)):file_digest(p) for p in sorted((ROOT/'drivedna_offline'/folder).glob('*.py'))})
    return hashes


def memory_usage():
    """Actual process working set / process lifetime peak, not Python-only bytes."""
    if os.name != 'nt':
        return {'rss_bytes':None,'peak_rss_bytes':None,'measurement':'unavailable on this platform'}
    class Counters(ctypes.Structure):
        _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)] + [(n,ctypes.c_size_t) for n in
            ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    counters= Counters(); counters.cb=ctypes.sizeof(counters)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True); kernel.GetCurrentProcess.restype=wintypes.HANDLE
    psapi=ctypes.WinDLL('psapi',use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(counters),counters.cb):
        raise OSError(ctypes.get_last_error(),'GetProcessMemoryInfo failed')
    return {'rss_bytes':int(counters.WorkingSetSize),'peak_rss_bytes':int(counters.PeakWorkingSetSize),'measurement':'Windows process working set; peak includes entire command lifetime'}


def verify_files(folder, artifacts):
    for name, checksum in artifacts.items():
        if file_digest(require_inside(Path(folder)/name,folder)) != checksum:
            raise ValueError('Archived artifact changed: '+name)


def key_of(entry):
    return '/'.join((entry['dataset_id'],entry['driver_id'],entry['session_id']))
