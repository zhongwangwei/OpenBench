"""Copy-on-write file copies shared by evaluation and report exports."""

import os
import shutil
import sys


def try_clonefile(src: str, dst: str) -> bool:
    """Try macOS/APFS clonefile copy-on-write."""
    import ctypes

    if sys.platform != "darwin":
        return False
    libc = ctypes.CDLL(None, use_errno=True)
    clonefile = getattr(libc, "clonefile", None)
    if clonefile is None:
        return False
    clonefile.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    clonefile.restype = ctypes.c_int
    result = clonefile(os.fsencode(src), os.fsencode(dst), 0)
    if result == 0:
        return True
    errno_value = ctypes.get_errno()
    if errno_value:
        raise OSError(errno_value, os.strerror(errno_value), dst)
    return False


def try_reflink(src: str, dst: str) -> bool:
    """Try Linux FICLONE reflink copy-on-write."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        import fcntl
    except ImportError:  # pragma: no cover
        return False

    ficlone = 0x40049409
    with open(src, "rb") as src_fh, open(dst, "xb") as dst_fh:
        fcntl.ioctl(dst_fh.fileno(), ficlone, src_fh.fileno())
    shutil.copystat(src, dst, follow_symlinks=True)
    return True
