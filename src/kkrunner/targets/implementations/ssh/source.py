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
    source = textwrap.dedent(getattr(fn, "__source__", None) or inspect.getsource(fn))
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


@lru_cache(maxsize=None)
def portable_bundle(function):
    """Compile a portable function and its dependencies into stable globals.

    Names depend *only* on module and qualname, not on source or dependencies.
    The caller must discard its sessions after reloading portable code.
    Returns (entrypoint, ((name, source), ...)), in dependency order.
    """

    def symbol(fn):
        identity = f"{fn.__module__}.{fn.__qualname__}"
        return "_kkrunner_" + sha256(identity.encode("utf8")).hexdigest()[:24]

    compiled = {}
    visiting = set()
    emitted = set()

    def visit(fn):
        if fn in compiled:
            return compiled[fn][0]
        if not getattr(fn, "__kkrunner_portable__", False):
            raise TypeError("Remote operation must be marked with @portable")
        if fn in visiting:
            raise TypeError("Cyclic remote source dependencies")
        visiting.add(fn)
        bindings = {}
        for dependency in fn.__source_dependencies__:
            if dependency.__name__ in bindings:
                raise TypeError(f"Duplicate remote dependency name: {dependency.__name__}")
            bindings[dependency.__name__] = visit(dependency)

        name = symbol(fn)
        if name in emitted:
            raise TypeError(f"Conflicting remote dependency identity: {fn.__module__}.{fn.__qualname__}")
        emitted.add(name)
        node = _function_node(fn, name=name)
        aliases = [
            ast.Assign(
                targets=[ast.Name(id=binding, ctx=ast.Store())],
                value=ast.Name(id=target, ctx=ast.Load()),
            )
            for binding, target in bindings.items()
        ]
        # Preserve the function docstring at the beginning of its body.
        index = int(bool(node.body and isinstance(node.body[0], ast.Expr)
                         and isinstance(node.body[0].value, ast.Constant)
                         and isinstance(node.body[0].value.value, str)))
        node.body[index:index] = aliases
        ast.fix_missing_locations(node)
        compiled[fn] = name, ast.unparse(node) + "\n"
        visiting.remove(fn)
        return name

    entrypoint = visit(function)
    return entrypoint, tuple(compiled.values())
