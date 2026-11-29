"""JSON-only immutable application metadata, opaque to the execution layer."""

import json


class _FrozenMetadata(dict):
    """Internal validated JSON mapping produced by freeze_metadata()."""

    def _immutable(self, *args, **kwargs):
        raise TypeError("Run metadata is immutable")

    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _immutable


def freeze_metadata(value):
    if type(value) is _FrozenMetadata:
        return value
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise TypeError("Application metadata must be a mapping with string keys")

    def freeze(item):
        if isinstance(item, dict):
            if any(not isinstance(k, str) for k in item):
                raise TypeError("Metadata keys must be strings")
            return _FrozenMetadata((k, freeze(v)) for k, v in item.items())
        if isinstance(item, (list, tuple)):
            return tuple(freeze(v) for v in item)
        return item

    frozen = freeze(value)
    # Validate scalar JSON values (including non-finite floats) using the encoder.
    json.dumps(frozen, allow_nan=False)
    return frozen
