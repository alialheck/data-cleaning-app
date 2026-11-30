"""Static check of an AI-written cleaning function, before it may run anywhere.

The function is untrusted.  It runs only in the sandbox container (see
``app.sandbox``); this check is the first of two walls, not the only one.  It
accepts a deliberately small language - an allow-list, never a deny-list:

    def clean(value):          exactly one top-level function, one argument
        ...                    if / for / while / try / return / assignments,
                               comprehensions, f-strings, slicing

* names: the argument, local variables, a fixed set of harmless built-ins and
  the modules ``re``, ``math``, ``unicodedata`` (given, never imported);
* attributes: only an allow-listed set of string / regex / list methods - no
  ``__dunder__``, no ``format`` (which can reach attributes), no frames;
* no import, class, global, lambda default tricks, decorators, nested
  functions, ``with``, ``del``, ``raise``, ``yield``, ``await``.

Returns a list of problems; an empty list means the code may be *tested*.
"""

from __future__ import annotations

import ast

MAX_CHARS = 4000
MAX_NODES = 800

MODULES = frozenset({"re", "math", "unicodedata"})
BUILTINS = frozenset({
    "abs", "all", "any", "bool", "dict", "enumerate", "float", "int", "isinstance",
    "len", "list", "max", "min", "range", "reversed", "round", "set", "sorted", "str",
    "sum", "tuple", "zip", "ValueError", "IndexError", "KeyError", "TypeError",
    "ZeroDivisionError", "True", "False", "None",
})
ATTRIBUTES = frozenset({
    # str
    "strip", "lstrip", "rstrip", "replace", "split", "rsplit", "join", "lower", "upper",
    "casefold", "startswith", "endswith", "isdigit", "isdecimal", "isnumeric", "isalpha",
    "isalnum", "isspace", "find", "rfind", "count", "translate", "maketrans", "zfill",
    "partition", "rpartition", "removeprefix", "removesuffix", "title", "capitalize",
    # re / match objects
    "sub", "subn", "match", "fullmatch", "search", "findall", "compile", "escape",
    "group", "groups", "start", "end", "span", "IGNORECASE", "I", "UNICODE", "ASCII",
    # containers
    "append", "extend", "insert", "pop", "get", "items", "keys", "values", "index",
    # math / unicodedata
    "isfinite", "floor", "ceil", "isclose", "normalize", "digit", "decimal", "numeric",
    "category",
})
_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign,
    ast.AugAssign, ast.AnnAssign, ast.If, ast.For, ast.While, ast.Break, ast.Continue,
    ast.Pass, ast.Try, ast.ExceptHandler, ast.Expr, ast.BoolOp, ast.BinOp, ast.UnaryOp,
    ast.IfExp, ast.Compare, ast.Call, ast.keyword, ast.Constant, ast.Name, ast.Load,
    ast.Store, ast.Attribute, ast.Subscript, ast.Slice, ast.List, ast.Tuple, ast.Dict,
    ast.Set, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension,
    ast.JoinedStr, ast.FormattedValue, ast.Starred, ast.operator, ast.boolop, ast.cmpop,
    ast.unaryop,
)


def check(code: str) -> list[str]:
    """Problems with ``code``; ``[]`` when it may be tested in the sandbox."""
    if not isinstance(code, str) or not code.strip():
        return ["no code"]
    if len(code) > MAX_CHARS:
        return [f"longer than {MAX_CHARS} characters"]
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return [f"syntax error: {exc.msg} (line {exc.lineno})"]
    problems = []
    nodes = list(ast.walk(tree))
    if len(nodes) > MAX_NODES:
        return [f"more than {MAX_NODES} syntax nodes"]
    if (len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef)
            or tree.body[0].name != "clean"):
        return ["the code must be exactly one function: def clean(value): ..."]
    fn = tree.body[0]
    a = fn.args
    if (len(a.args) != 1 or a.posonlyargs or a.kwonlyargs or a.vararg or a.kwarg
            or a.defaults or a.kw_defaults or fn.decorator_list):
        problems.append("clean must take exactly one argument, without defaults or decorators")
    allowed_names = BUILTINS | MODULES | {a.args[0].arg if a.args else "value"}
    assigned = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    assigned |= {n.name for n in nodes if isinstance(n, ast.ExceptHandler) and n.name}
    allowed_names |= assigned
    for node in nodes:
        if isinstance(node, ast.FunctionDef) and node is not fn:
            problems.append(f"line {node.lineno}: nested functions are not allowed")
        elif not isinstance(node, _NODES):
            problems.append(f"line {getattr(node, 'lineno', '?')}: "
                            f"{type(node).__name__} is not allowed")
        elif isinstance(node, ast.Name):
            if node.id.startswith("_") or node.id not in allowed_names:
                problems.append(f"line {node.lineno}: name {node.id!r} is not allowed")
            if isinstance(node.ctx, ast.Store) and (node.id in MODULES or node.id in BUILTINS):
                problems.append(f"line {node.lineno}: {node.id!r} cannot be reassigned")
        elif isinstance(node, ast.Attribute):
            if node.attr not in ATTRIBUTES:
                problems.append(f"line {node.lineno}: attribute .{node.attr} is not allowed")
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            names = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
            if not all(isinstance(n, ast.Name) and n.id in BUILTINS for n in names):
                problems.append(f"line {node.lineno}: only built-in errors may be caught")
        elif isinstance(node, ast.Constant) and isinstance(node.value, (bytes, complex)):
            problems.append(f"line {node.lineno}: bytes / complex constants are not allowed")
    return sorted(set(problems))
