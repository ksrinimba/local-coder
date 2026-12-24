"""Find where attributes such as `self.limit` are read, set, or given by a keyword argument.

Only the file itself is needed, so a change in another file cannot affect these. Which class
`other.limit` belongs to is decided later, once all classes are known.
"""

import ast
from collections.abc import Iterable

from local_coder.graph.store import Access, Node

MAX_VALUE = 40  # characters of a value to keep


def accesses(path: str, tree: ast.Module, nodes: Iterable[Node]) -> list[Access]:
    ids = {(node.start_line, node.name): node.id for node in nodes}
    found: list[Access] = []
    # (code, id of the function or class it is in, id of the class that `me` belongs to, me)
    stack: list[tuple[ast.AST, str, str | None, str | None]] = [(tree, path, None, None)]
    while stack:
        node, scope, owner, me = stack.pop()
        inner = (scope, owner, me)
        match node:
            case ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef():
                first = min([node.lineno, *(item.lineno for item in node.decorator_list)])
                code_id = ids.get((first, node.name), scope)
                if isinstance(node, ast.ClassDef):
                    inner = (code_id, code_id, None)
                    for item in node.body:
                        found += _declared(path, code_id, item)
                elif owner and me is None and scope == owner:  # a method
                    arguments = [*node.args.posonlyargs, *node.args.args]
                    static = any(
                        isinstance(item, ast.Name) and item.id == "staticmethod"
                        for item in node.decorator_list
                    )
                    me = arguments[0].arg if arguments and not static else None
                    inner = (code_id, owner, me)
                else:
                    inner = (code_id, owner, me)
            case ast.Call():
                found += _given(path, scope, node)
                if isinstance(node.func, ast.Attribute):  # a method, which has its own links
                    children = [node.func.value, *node.args, *node.keywords]
                    stack.extend((child, *inner) for child in children)
                    continue
            case ast.Attribute():
                mine = isinstance(node.value, ast.Name) and node.value.id == me
                access = "read" if isinstance(node.ctx, ast.Load) else "set"
                found.append(
                    Access(path, scope, owner if mine else None, node.attr, access, node.end_lineno)
                )
        stack.extend((child, *inner) for child in ast.iter_child_nodes(node))
    return found


def _declared(path: str, class_id: str, item: ast.stmt) -> list[Access]:
    """Fields written in the class itself, as in a dataclass."""
    if isinstance(item, ast.AnnAssign):
        targets = [item.target]
    elif isinstance(item, ast.Assign):
        targets = item.targets
    else:
        return []
    return [
        Access(path, class_id, class_id, target.id, "set", item.lineno)
        for target in targets
        if isinstance(target, ast.Name)
    ]


def _given(path: str, scope: str, call: ast.Call) -> list[Access]:
    """Keyword arguments, which often become attributes: `Agent(read_only=True)`."""
    if not isinstance(call.func, ast.Name | ast.Attribute):
        return []
    line = call.func.end_lineno  # the same line as the link to what is called
    result = []
    for keyword in call.keywords:
        if keyword.arg:
            value = keyword.value
            constant = isinstance(value, ast.Constant)
            text = (
                ast.unparse(value).encode("utf-8", "backslashreplace").decode() if constant else ""
            )
            result.append(Access(path, scope, None, keyword.arg, "given", line, text[:MAX_VALUE]))
    return result
