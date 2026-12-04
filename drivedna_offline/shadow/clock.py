"""One explicit monotonic timebase across Python 3.8 and 3.13 processes."""
import os
import time

if os.name == 'nt':
    import ctypes
    _counter = ctypes.windll.kernel32.QueryPerformanceCounter
    _frequency = ctypes.c_longlong()
    if not ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(_frequency)):
        raise OSError('QueryPerformanceFrequency unavailable')

    def seconds():
        value = ctypes.c_longlong()
        if not _counter(ctypes.byref(value)):
            raise OSError('QueryPerformanceCounter failed')
        return value.value / _frequency.value
else:
    def seconds():
        return time.monotonic()
