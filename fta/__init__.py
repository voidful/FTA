from .moving import sma

__all__ = ["sma", "TA_Features"]


def __getattr__(name):
    if name == "TA_Features":
        from .main import TA_Features
        return TA_Features
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
