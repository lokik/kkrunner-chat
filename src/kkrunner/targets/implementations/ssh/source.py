"""Extract explicitly marked portable function sources for SSH delivery.

Only the @portable marker is checked at runtime. Validation of source
dependencies, globals and defaults belongs in the direct-backend tests.
"""

from __future__ import annotations

import ast
import inspect
import textwrap
from functools import lru_cache
from hashlib import sha256


def _function_node(fn, *, name):
    """Extract source, erasing client-side decorators and annotations."""
    source = textwrap.dedent(inspect.getsource(fn))
    node = ast.parse(source).body[0]
    # Client-side decorators have no meaning on the target. Tests reject
    # unsupported ones, avoiding the need to validate on every operation.
    node.decorator_list = []
    node.returns = None
    for parameter in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs,
                      node.args.vararg, node.args.kwarg):
        if parameter is not None:
            parameter.annotation = None
    node.name = name
    return node


def _symbol(module, qualname):
    return "_kkrunner_" + sha256(f"{module}.{qualname}".encode("utf8")).hexdigest()[:24]


def operation_bundle(operation, *helpers):
    """Compile the selected operation, importing an installed backend only remotely."""
    function = operation.resolve()
    if operation.backend is None or getattr(function, "__kkrunner_portable__", False):
        return portable_bundle(function, *helpers)
    backend, method = operation.backend, operation.method
    module, name = backend.__module__, backend.__name__
    if not all(part.isidentifier() for part in module.split(".")):
        raise ValueError("Backend module is not importable")
    symbol = _symbol(module, f"{name}.{method}")
    source = (
        f"def {symbol}(*args, **kwargs):\n"
        f"    from {module} import {name}\n"
        f"    return {name}.{method}(*args, **kwargs)\n"
    )
    entrypoints, definitions = portable_bundle(*helpers)
    return (symbol, *entrypoints), ((symbol, source), *definitions)


@lru_cache(maxsize=None)
def portable_bundle(*functions):
    """Compile a portable function and its dependencies into stable globals.

    Names depend *only* on module and qualname, not on source or dependencies.
    The caller must discard its sessions after reloading portable code.
    Returns (entrypoints, ((name, source), ...)), in dependency order.
    """

    compiled = {}  # None marks a function on the active dependency path.
    definitions = {}

    def visit(fn):
        if fn in compiled:
            if compiled[fn] is None:
                raise TypeError("Cyclic remote source dependencies")
            return compiled[fn]
        if not getattr(fn, "__kkrunner_portable__", False):
            raise TypeError("Remote operation must be marked with @portable")
        compiled[fn] = None
        bindings = {}
        for dependency in fn.__source_dependencies__:
            if dependency.__name__ in bindings:
                raise TypeError(f"Duplicate remote dependency name: {dependency.__name__}")
            bindings[dependency.__name__] = visit(dependency)

        name = _symbol(fn.__module__, fn.__qualname__)
        if name in definitions:
            raise TypeError(f"Conflicting remote dependency identity: {fn.__module__}.{fn.__qualname__}")
        node = _function_node(fn, name=name)
        aliases = [
            ast.Assign(
                targets=[ast.Name(id=binding, ctx=ast.Store())],
                value=ast.Name(id=target, ctx=ast.Load()),
            )
            for binding, target in bindings.items()
        ]
        if aliases:
            index = int(ast.get_docstring(node, clean=False) is not None)
            node.body[index:index] = aliases
            ast.fix_missing_locations(node)
        definitions[name] = ast.unparse(node) + "\n"
        compiled[fn] = name
        return name

    return tuple(map(visit, functions)), tuple(definitions.items())
