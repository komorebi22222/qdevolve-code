"""Policy API validation and per-episode isolated module namespaces."""
import ast
import types


def validate_source(source):
    blocked = {"open", "eval", "exec", "compile", "__import__", "globals", "locals",
               "getattr", "setattr", "delattr", "vars", "dir", "input", "breakpoint"}
    forbidden = {"load", "save", "loadtxt", "savetxt", "genfromtxt", "fromfile", "tofile",
                 "memmap", "ctypes", "ctypeslib", "random", "f2py", "source", "get_include"}
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(m.split(".")[0] not in {"numpy", "math"} or "random" in m.split(".") for m in modules):
                raise ValueError("Only deterministic numpy and math imports are allowed")
            if isinstance(node, ast.ImportFrom) and any(a.name in forbidden or a.name.startswith("_") for a in node.names):
                raise ValueError("Forbidden policy import")
        if isinstance(node, ast.Name) and (node.id in blocked or node.id.startswith("__")):
            raise ValueError(f"Forbidden policy name {node.id}")
        if isinstance(node, ast.Attribute) and (node.attr in forbidden or node.attr.startswith("_")):
            raise ValueError(f"Forbidden policy attribute {node.attr}")
    return tree


def load_policy(source):
    tree = validate_source(source)
    module = types.ModuleType("episode_policy")
    exec(compile(tree, "<candidate>", "exec"), module.__dict__)
    function = getattr(module, "compute_velocities", None)
    if not callable(function):
        raise ValueError("Missing compute_velocities(observation, step_idx, config)")
    return function
