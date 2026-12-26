"""Dataset Compiler error codes.

Every failure path in the CLI exits with one of these codes and prints
`error[DC-E00n] <message>` to stderr, so scripts (and humans) can tell
*what kind* of broken it is without reading a traceback.

    0  DC-E000  success
    2  DC-E002  usage / input error     (bad args, missing input paths/URL file)
    3  DC-E003  configuration error     (missing/invalid config file or values)
    4  DC-E004  nothing to process      (no files/URLs found, or zero documents loaded)
    5  DC-E005  processing failure      (pipeline, loaders, chunking, embedding)
    6  DC-E006  output / export failure (cannot write dataset/manifest)
    7  DC-E007  dependency failure      (missing optional package or native accelerator)
    8  DC-E008  interrupted             (Ctrl+C)
"""
import enum


class ErrorCode(enum.IntEnum):
    OK = 0
    USAGE = 2
    CONFIG = 3
    EMPTY = 4
    PROCESSING = 5
    OUTPUT = 6
    DEPENDENCY = 7
    INTERRUPTED = 8

    @property
    def tag(self) -> str:
        return f"DC-E{int(self):03d}"

    @property
    def label(self) -> str:
        return _LABELS[self]


_LABELS = {
    ErrorCode.OK: "success",
    ErrorCode.USAGE: "usage / input error",
    ErrorCode.CONFIG: "configuration error",
    ErrorCode.EMPTY: "nothing to process",
    ErrorCode.PROCESSING: "processing failure",
    ErrorCode.OUTPUT: "output / export failure",
    ErrorCode.DEPENDENCY: "dependency failure",
    ErrorCode.INTERRUPTED: "interrupted",
}


class DatasetError(Exception):
    """An error carrying a Dataset Compiler error code."""

    def __init__(self, code: ErrorCode, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def format(self) -> str:
        return f"error[{self.code.tag}] {self.code.label}: {self.message}"


def code_for_exception(exc: BaseException) -> ErrorCode:
    """Map an unexpected exception to the closest error code."""
    if isinstance(exc, DatasetError):
        return exc.code
    if isinstance(exc, KeyboardInterrupt):
        return ErrorCode.INTERRUPTED
    if isinstance(exc, (ImportError, ModuleNotFoundError)):
        return ErrorCode.DEPENDENCY
    if isinstance(exc, FileNotFoundError):
        return ErrorCode.USAGE
    if isinstance(exc, PermissionError):
        return ErrorCode.OUTPUT
    if isinstance(exc, (ValueError, TypeError, KeyError)):
        return ErrorCode.CONFIG
    if isinstance(exc, OSError):
        return ErrorCode.OUTPUT
    return ErrorCode.PROCESSING
