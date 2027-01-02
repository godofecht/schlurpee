"""Synchronous, per-invocation bindings for compiled Flow entry points."""
import ctypes as ct
from pathlib import Path

lib = ct.CDLL(str(Path(__file__).with_name("libdsp.so")))
callback = ct.CFUNCTYPE(ct.c_int32, ct.c_char_p, ct.c_char_p, ct.c_int32, ct.c_int32)


def execute(entry, operations):
    errors = []

    @callback
    def dispatch(name, value, a, b):
        if errors:
            return -1
        try:
            args = [value.decode()] if value else []
            args.extend(i for i in (a, b) if i >= 0)
            result = operations[name.decode()](*args)
            result = 0 if result is None else int(result)
            if not 0 <= result < 2**31:
                raise OverflowError(result)
            return result
        except BaseException as exc:
            errors.append(exc)
            return -1

    fn = getattr(lib, entry)
    fn.argtypes = [ct.c_int64]
    fn.restype = None
    fn(ct.cast(dispatch, ct.c_void_p).value)
    if errors:
        raise errors[0]
