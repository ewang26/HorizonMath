"""Strict JSON primitives for finite certificates. Never coerce floats or booleans."""

from functools import wraps

from . import failure


def certificate(check):
    """Only expected input failures are turned into negative verdicts."""
    @wraps(check)
    def validate(solution):
        try:
            require(type(solution) is dict, "Expected a JSON object")
            return check(solution)
        except KeyError as exc:
            return failure(f"Missing field {exc}")
        except ValueError as exc:
            return failure(str(exc))
    return validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(x, low=None, high=None):
    require(type(x) is int, "Expected an integer")
    if low is not None and x < low:
        raise ValueError(f"Expected an integer >= {low}")
    if high is not None and x > high:
        raise ValueError(f"Expected an integer <= {high}")
    return x


def array(xs, minimum, maximum=None):
    maximum = minimum if maximum is None else maximum
    require(type(xs) is list and minimum <= len(xs) <= maximum,
            f"Expected a list of length {minimum} to {maximum}")
    return xs


def vector(xs, size, low=None, high=None):
    return tuple(integer(x, low, high) for x in array(xs, size))


def word(s, alphabet, minimum, maximum=None):
    maximum = minimum if maximum is None else maximum
    require(type(s) is str and minimum <= len(s) <= maximum and set(s) <= set(alphabet),
            f"Expected a string of length {minimum} to {maximum} over {alphabet}")
    return s


def graph(n, edges):
    """Undirected simple graph on range(n), including isolated vertices."""
    adj = [set() for _ in range(n)]
    for edge in array(edges, 0, n * (n - 1) // 2):
        u, v = vector(edge, 2, 0, n - 1)
        require(u != v and v not in adj[u], "Loop or repeated edge")
        adj[u].add(v)
        adj[v].add(u)
    return adj


def check_connected(adj):
    """Require a nonempty connected graph."""
    require(adj, "Empty graph")
    seen = {0}
    todo = [0]
    for u in todo:
        for v in adj[u] - seen:
            seen.add(v)
            todo.append(v)
    require(len(seen) == len(adj), "Disconnected graph")
