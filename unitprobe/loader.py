"""Load real framework source on CPU with heavy dependencies replaced by *loud* stubs.

Rules (see README "Fidelity rules"):
  * Framework functions are never retyped. They are imported from the pinned checkout
    (``import_framework``) or, when a module cannot be imported at all, extracted from
    the source file by AST (``extract_functions``) and executed unchanged.
  * A dependency we cannot install (megatron, ray, sglang, vllm, deepspeed, ...) is
    replaced by a ``LoudStubModule``: ``from x import y`` succeeds, but *calling* or
    using ``y`` raises ``StubCalled``.  So if a real code path we exercise touches a
    dependency we did not explicitly emulate, the run fails instead of silently
    computing something else.
  * Explicit emulations (e.g. ``mpu.get_context_parallel_world_size() -> 1``) are
    registered with ``provide(...)`` and listed in each adapter's docstring.
"""

from __future__ import annotations

import ast
import importlib
import importlib.abc
import importlib.machinery
import os
import sys
import textwrap
import types
from pathlib import Path

# torch.compile is semantics-preserving; disabling dynamo avoids needing a C toolchain
# and makes CPU runs deterministic.  Must be set before torch is imported.
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

FW_DIR = Path(os.environ.get("FW_DIR", Path(__file__).resolve().parents[2] / "fw"))


class StubCalled(RuntimeError):
    pass


class _LoudAttr:
    """Placeholder for an attribute of a stubbed module. Any real use raises."""

    def __init__(self, qualname: str):
        object.__setattr__(self, "_qualname", qualname)

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _LoudAttr(f"{self._qualname}.{name}")

    def __call__(self, *a, **k):
        raise StubCalled(f"stubbed dependency called: {self._qualname}(...)")

    def __mro_entries__(self, bases):
        # allow ``class Foo(stubbed.Base)`` at import time
        return (type(self._qualname.rsplit(".", 1)[-1], (), {}),)

    def __bool__(self):
        raise StubCalled(f"stubbed dependency used in a condition: {self._qualname}")

    def __iter__(self):
        raise StubCalled(f"stubbed dependency iterated: {self._qualname}")

    def __repr__(self):
        return f"<LoudStub {self._qualname}>"

    # type-annotation tolerance: ``torch.Tensor | stub`` and ``stub[int]`` at import time
    def __or__(self, other):
        return self

    def __ror__(self, other):
        return self

    def __getitem__(self, item):
        return self


class LoudStubModule(types.ModuleType):
    def __init__(self, name: str):
        super().__init__(name)
        self.__path__ = []  # behave like a package so submodules resolve
        self.__file__ = f"<loud-stub {name}>"

    def __getattr__(self, name):
        if name.startswith("__") and name.endswith("__"):
            raise AttributeError(name)
        return _LoudAttr(f"{self.__name__}.{name}")


class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    def __init__(self, prefixes):
        self.prefixes = set(prefixes)

    def _match(self, fullname):
        return any(fullname == p or fullname.startswith(p + ".") for p in self.prefixes)

    def find_spec(self, fullname, path, target=None):
        if self._match(fullname):
            return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
        return None

    def create_module(self, spec):
        return LoudStubModule(spec.name)

    def exec_module(self, module):
        pass


_FINDER: _StubFinder | None = None


def stub_modules(*prefixes: str) -> None:
    """Make every module under these prefixes a loud stub (idempotent)."""
    global _FINDER
    if _FINDER is None:
        _FINDER = _StubFinder(prefixes)
        sys.meta_path.insert(0, _FINDER)
    else:
        _FINDER.prefixes.update(prefixes)


def provide(module: str, **attrs) -> types.ModuleType:
    """Explicitly emulate attributes of a (stubbed) module. Returns the module."""
    mod = sys.modules.get(module) or importlib.import_module(module)
    for k, v in attrs.items():
        setattr(mod, k, v)
    return mod


def emulate_module(name: str, **attrs) -> types.ModuleType:
    """Install an explicit emulation of module ``name`` (e.g. ``megatron.core.mpu``).

    Registered in sys.modules and set as an attribute of its parent, so both
    ``import a.b.c`` and function-local ``from a.b import c`` resolve to it.
    """
    mod = types.ModuleType(name)
    mod.__file__ = f"<emulated {name}>"
    for k, v in attrs.items():
        setattr(mod, k, v)
    sys.modules[name] = mod
    if "." in name:
        parent_name, child = name.rsplit(".", 1)
        parent = sys.modules.get(parent_name) or importlib.import_module(parent_name)
        setattr(parent, child, mod)
    return mod


def add_path(path: Path | str) -> None:
    p = str(path)
    if p not in sys.path:
        sys.path.insert(0, p)


def import_framework(root: Path | str, module: str, stubs=(), clear_prefix: str | None = None):
    """Import ``module`` from a pinned checkout at ``root`` with ``stubs`` loud-stubbed."""
    stub_modules(*stubs)
    add_path(root)
    if clear_prefix:
        for k in list(sys.modules):
            if k == clear_prefix or k.startswith(clear_prefix + "."):
                del sys.modules[k]
    mod = importlib.import_module(module)
    f = getattr(mod, "__file__", "") or ""
    if not str(Path(f).resolve()).startswith(str(Path(root).resolve())):
        raise ImportError(f"{module} resolved to {f}, not inside pinned checkout {root}")
    return mod


def _future_flags(src: str) -> int:
    """Compiler flags for the ``from __future__`` imports of the *source file*, so extracted
    code keeps the file's semantics (e.g. postponed evaluation of annotations)."""
    import __future__

    flags = 0
    for node in ast.parse(src).body:
        if isinstance(node, ast.ImportFrom) and node.module == "__future__":
            for a in node.names:
                flags |= getattr(__future__, a.name).compiler_flag
    return flags


def load_module_file(path: Path | str, name: str):
    """Execute one framework source file as module ``name`` without importing its package
    ``__init__`` chain (for leaf modules whose package init pulls in GPU-only code)."""
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def extract_functions(path: Path | str, names, namespace: dict, strip_decorators=()) -> dict:
    """Exec the *unchanged* source of top-level functions/classes ``names`` from ``path``.

    Only decorators listed in ``strip_decorators`` (e.g. ``torch.compile``) are removed;
    the function bodies are byte-for-byte the pinned source.  Returns the namespace.
    """
    src = Path(path).read_text()
    tree = ast.parse(src)
    lines = src.splitlines(keepends=True)
    wanted = set(names)
    found = {}
    for node in tree.body:
        tgt = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            tgt = node.targets[0].id
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            tgt = node.target.id
        if tgt in wanted:  # module-level constant / type alias, e.g. ``LossFn = Callable[...]``
            found[tgt] = ("".join(lines[node.lineno - 1 : node.end_lineno]), node.lineno)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in wanted:
            start = node.lineno - 1
            keep_decos = []
            for d in node.decorator_list:
                dsrc = ast.get_source_segment(src, d) or ""
                if not any(dsrc.startswith(s) for s in strip_decorators):
                    keep_decos.append("@" + dsrc + "\n")
            if node.decorator_list:
                start = node.decorator_list[0].lineno - 1
            body_start = node.lineno - 1
            code = "".join(keep_decos) + "".join(lines[body_start : node.end_lineno])
            found[node.name] = (code, node.lineno)
    missing = wanted - set(found)
    if missing:
        raise KeyError(f"{path}: functions not found: {sorted(missing)}")
    for name in names:
        code, lineno = found[name]
        # pad with newlines so tracebacks point at the real line numbers
        compiled = compile("\n" * (lineno - 1) + textwrap.dedent(code), str(path), "exec",
                           flags=_future_flags(src), dont_inherit=True)
        exec(compiled, namespace)
    return namespace


def git_head(root: Path | str) -> str:
    head = Path(root) / ".git" / "HEAD"
    try:
        ref = head.read_text().strip()
        if ref.startswith("ref:"):
            loose = Path(root) / ".git" / ref.split()[1]
            if loose.exists():
                return loose.read_text().strip()
            import subprocess  # packed refs: ask git (fixed 2026-12-17; was reported as "unknown")
            return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        return ref
    except Exception:  # noqa: BLE001
        return "unknown"


def _find_def(tree, qualname: str):
    node = tree
    for part in qualname.split("."):
        body = node.body
        for child in body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and child.name == part:
                node = child
                break
        else:
            raise KeyError(f"{qualname}: '{part}' not found")
    return node


def extract_method(path: Path | str, qualname: str, namespace: dict, strip_decorators=("profiling_decorator",)):
    """Exec the unchanged source of ``Class.method`` as a plain function in ``namespace``.

    Returns the function object (bind it to a stand-in ``self`` with types.MethodType).
    """
    src = Path(path).read_text()
    tree = ast.parse(src)
    node = _find_def(tree, qualname)
    lines = src.splitlines(keepends=True)
    keep = []
    for d in node.decorator_list:
        dsrc = ast.get_source_segment(src, d) or ""
        if dsrc in ("staticmethod", "classmethod"):
            continue
        if not any(dsrc.startswith(s) for s in strip_decorators):
            keep.append("@" + dsrc + "\n")
    code = textwrap.dedent("".join(lines[node.lineno - 1 : node.end_lineno]))
    code = "".join(keep) + code
    exec(compile("\n" * (node.lineno - 1 - len(keep)) + code, str(path), "exec",
                 flags=_future_flags(src), dont_inherit=True), namespace)
    return namespace[node.name], node.lineno, node.end_lineno


def extract_statements(path: Path | str, func_qualname: str, first_marker: str, last_marker: str):
    """Return (code, first_line, last_line) for the contiguous top-level statements of
    ``func_qualname``'s body from the one whose source contains ``first_marker`` through
    the one containing ``last_marker`` -- unchanged source, dedented, line numbers kept."""
    src = Path(path).read_text()
    tree = ast.parse(src)
    fn = _find_def(tree, func_qualname)
    stmts = fn.body
    seg = [ast.get_source_segment(src, s) or "" for s in stmts]
    i = next(k for k, s in enumerate(seg) if first_marker in s)
    j = next(k for k, s in enumerate(seg) if k >= i and last_marker in s)
    lines = src.splitlines(keepends=True)
    lo, hi = stmts[i].lineno, stmts[j].end_lineno
    code = textwrap.dedent("".join(lines[lo - 1 : hi]))
    return compile("\n" * (lo - 1) + code, str(path), "exec", flags=_future_flags(src), dont_inherit=True), lo, hi


def extract_block(path: Path | str, func_qualname: str, first_marker: str, last_marker: str, allow_await=False):
    """Like ``extract_statements`` but the contiguous statements may sit in a *nested* block
    (an ``if``/``else``/``with`` body) of ``func_qualname``.  The innermost statement list
    that holds both markers is used.  Source unchanged, dedented, line numbers kept."""
    src = Path(path).read_text()
    tree = ast.parse(src)
    fn = _find_def(tree, func_qualname)
    best = None
    for node in ast.walk(fn):
        for attr in ("body", "orelse", "finalbody"):
            stmts = getattr(node, attr, None)
            if not isinstance(stmts, list) or not stmts or not isinstance(stmts[0], ast.stmt):
                continue
            seg = [ast.get_source_segment(src, s) or "" for s in stmts]
            starts = [k for k, s in enumerate(seg) if first_marker in s]
            for i in starts:
                ends = [k for k in range(i, len(seg)) if last_marker in seg[k]]
                if ends:
                    j = ends[0]
                    span = stmts[j].end_lineno - stmts[i].lineno
                    if best is None or span < best[0]:
                        best = (span, stmts[i].lineno, stmts[j].end_lineno)
    if best is None:
        raise LookupError(f"markers not found in {func_qualname}: {first_marker!r} .. {last_marker!r}")
    _, lo, hi = best
    lines = src.splitlines(keepends=True)
    code = textwrap.dedent("".join(lines[lo - 1 : hi]))
    flags = _future_flags(src) | (ast.PyCF_ALLOW_TOP_LEVEL_AWAIT if allow_await else 0)
    return compile("\n" * (lo - 1) + code, str(path), "exec", flags=flags, dont_inherit=True), lo, hi
