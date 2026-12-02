"""JSON-only immutable application metadata, opaque to the execution layer."""

from math import isfinite


class _FrozenMetadata(dict):
    """Internal validated JSON mapping produced by freeze_metadata()."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("Run metadata is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable


def freeze_metadata(value):
    if type(value) is _FrozenMetadata:
        return value
    if not isinstance(value, dict):
        raise TypeError("Application metadata must be a mapping")

    def freeze(item):
        if isinstance(item, dict):
            if any(not isinstance(k, str) for k in item):
                raise TypeError("Metadata keys must be strings")
            return _FrozenMetadata((k, freeze(v)) for k, v in item.items())
        if isinstance(item, (list, tuple)):
            return tuple(freeze(v) for v in item)
        if isinstance(item, float) and not isfinite(item):
            raise ValueError("Out of range float values are not JSON compliant")
        if item is None or isinstance(item, (str, int, float)):
            return item
        raise TypeError("Metadata values must be JSON serializable")

    return freeze(value)
