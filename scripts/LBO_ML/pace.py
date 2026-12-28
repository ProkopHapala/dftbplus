"""Keeps the TOTAL load of the GPU below a limit, because the same card draws the desktop: tick() after every iteration waits for the GPU and then pauses; the pause follows the measured load (NVML, all programs together).
GPU_LOAD = target in percent (default 80; the user allows 90). Several programs with this module share the limit. GPU_LOAD_FILE: file with the target, read again every few seconds, so the limit can be changed while a training runs."""
import ctypes, os, time
class _U(ctypes.Structure): _fields_ = [('gpu', ctypes.c_uint), ('mem', ctypes.c_uint)]
TARGET = float(os.environ.get('GPU_LOAD', 80)); _n = ctypes.CDLL('libnvidia-ml.so.1'); _h = ctypes.c_void_p(); assert _n.nvmlInit_v2() == 0 and _n.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(_h)) == 0, 'NVML not available: no control of the GPU load'
_s = dict(pause=0.25, last=time.time(), t=0.0, load=[]); stats = _s                          # pause as a fraction of the working time


FILE = os.environ.get('GPU_LOAD_FILE')


def target():
    if FILE and time.time() - _s.get('read', 0) > 5: _s['read'] = time.time(); globals()['TARGET'] = min(90.0, float(open(FILE).read()))
    return TARGET


def tick():
    import torch
    torch.cuda.synchronize(); now = time.time(); work = now - _s['last']
    if now - _s['t'] > 0.4:
        u = _U(); assert _n.nvmlDeviceGetUtilizationRates(_h, ctypes.byref(u)) == 0; _s['t'] = now; _s['load'].append(u.gpu); m = sum(_s['load'][-3:]) / len(_s['load'][-3:]); _s['pause'] = min(4.0, max(0.03, _s['pause'] * (1 + 0.02 * max(-10, min(15, m - target())))))
    time.sleep(min(2.0, _s['pause'] * work)); _s['last'] = time.time()


def summary(): l = sorted(_s['load'][3:]) or [0]; return f'GPU load mean {sum(l) / len(l):.0f} %, 95 % of the time below {l[int(0.95 * (len(l) - 1))]} %, pause {_s["pause"]:.2f}'
