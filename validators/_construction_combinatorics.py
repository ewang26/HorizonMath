"""Exact verifiers for combinatorial construction witnesses."""

from __future__ import annotations
from collections import Counter
import itertools
import math
from typing import Any, Mapping, Sequence
from ._construction_common import (
    ValidationResult,
    VerificationError,
    _as_nonstring_list,
    _hashable_key,
    _is_nonstring_sequence,
    _mapping_get_first,
    _to_int,
)


def _element_labels_or_none(value: Any, *, name: str) -> list[Any] | None:
    if value is None:
        return None
    labels = [
        _hashable_key(label)
        for label in _as_nonstring_list(value, name=f"{name} element labels")
    ]
    try:
        set(labels)
    except TypeError as exc:
        raise VerificationError(f"{name}: element labels must be hashable") from exc
    return labels


def _parse_sign(value: Any, *, name: str, allow_zero: bool = False) -> int:
    if isinstance(value, str):
        s = value.strip()
        if s in {"+", "+1", "1"}:
            return 1
        if s in {"-", "-1", "−", "−1"}:
            return -1
        if allow_zero and s == "0":
            return 0
        raise VerificationError(f"{name} must be a sign")
    z = _to_int(value, name=name)
    if z in (1, -1):
        return z
    if allow_zero and z == 0:
        return 0
    raise VerificationError(f"{name} must be {'0 or ' if allow_zero else ''}±1")


def _parse_pm1_sequence(seq_data: Any, *, length: int | None = None, name: str = "sequence") -> list[int]:
    """Parse a ±1 sequence.

    Accepted forms include lists/tuples of ±1, strings such as '+-++', and dict wrappers:
    - {"sequence": ...}
    - {"minus_positions": [...], "length": n} with 0-based indices of -1 entries.
    """
    if isinstance(seq_data, Mapping):
        if "sequence" in seq_data:
            embedded_length_raw = _mapping_get_first(seq_data, "length", "n")
            embedded_length = (
                None
                if embedded_length_raw is None
                else _to_int(embedded_length_raw, name=f"{name}.length")
            )
            if (
                length is not None
                and embedded_length is not None
                and length != embedded_length
            ):
                raise VerificationError(
                    f"{name}: supplied length conflicts with the required length"
                )
            target_length = length if length is not None else embedded_length
            return _parse_pm1_sequence(
                seq_data["sequence"], length=target_length, name=name
            )
        for key in ("minus_positions", "negative_positions", "negatives", "minus_indices"):
            if key in seq_data:
                embedded_length_raw = _mapping_get_first(
                    seq_data, "length", "n"
                )
                embedded_length = (
                    None
                    if embedded_length_raw is None
                    else _to_int(embedded_length_raw, name=f"{name}.length")
                )
                if (
                    length is not None
                    and embedded_length is not None
                    and length != embedded_length
                ):
                    raise VerificationError(
                        f"{name}: supplied length conflicts with the required length"
                    )
                n_raw = length if length is not None else embedded_length
                if n_raw is None:
                    raise VerificationError(f"{name}: bitset format needs an explicit length")
                n = _to_int(n_raw, name=f"{name}.length")
                if n < 0:
                    raise VerificationError(f"{name}.length must be nonnegative")
                out = [1] * n
                seen_positions: set[int] = set()
                for idx_raw in _as_nonstring_list(
                    seq_data[key], name=f"{name}.{key}"
                ):
                    idx = _to_int(idx_raw, name=f"{name}.{key}")
                    if not 0 <= idx < n:
                        raise VerificationError(f"{name}: negative-position index out of range")
                    if idx in seen_positions:
                        raise VerificationError(f"{name}: duplicate negative-position index")
                    seen_positions.add(idx)
                    out[idx] = -1
                return out
        raise VerificationError(f"unsupported {name} dict format")

    if isinstance(seq_data, str):
        s = seq_data.strip()
        if not s:
            raise VerificationError(f"{name} cannot be empty")
        if all(ch in "+-−" for ch in s):
            out = [1 if ch == "+" else -1 for ch in s]
        elif all(ch in "01" for ch in s):
            # Common bitstring convention: 0 encodes +1, 1 encodes -1.
            out = [1 if ch == "0" else -1 for ch in s]
        else:
            tokens = [tok for tok in s.replace(",", " ").split() if tok]
            if not tokens:
                raise VerificationError(f"{name} cannot be empty")
            out = [_parse_sign(tok, name=name) for tok in tokens]
    else:
        values = _as_nonstring_list(seq_data, name=name)
        out = [
            _parse_sign(v, name=f"{name}[{i}]") for i, v in enumerate(values)
        ]
    if length is not None and len(out) != length:
        raise VerificationError(f"{name} must have length {length}")
    return out


def _parse_pm1_matrix(data: Any, *, n: int | None = None, name: str = "matrix") -> list[list[int]]:
    """Parse a ±1 matrix.

    Accepted forms:
    - raw list of rows, with entries ±1 or '+'/'-';
    - dict wrappers {"matrix": ...}, {"H": ...};
    - {"negative_positions": [(i,j), ...], "n": n};
    - {"row_negative_positions": [[...], ...], "n": n};
    - {"bit_rows": ["0101", ...]}, with 0 -> +1 and 1 -> -1.
    """
    if isinstance(data, Mapping):
        for key in ("matrix", "H", "M", "array"):
            if key in data:
                embedded_n_raw = _mapping_get_first(data, "n", "order", "size")
                embedded_n = (
                    None
                    if embedded_n_raw is None
                    else _to_int(embedded_n_raw, name=f"{name}.n")
                )
                if n is not None and embedded_n is not None and n != embedded_n:
                    raise VerificationError(
                        f"{name}: supplied order conflicts with the required order"
                    )
                target_n = n if n is not None else embedded_n
                return _parse_pm1_matrix(data[key], n=target_n, name=name)
        for key in ("negative_positions", "minus_positions"):
            if key in data:
                embedded_n_raw = _mapping_get_first(data, "n", "order", "size")
                embedded_n = (
                    None
                    if embedded_n_raw is None
                    else _to_int(embedded_n_raw, name=f"{name}.n")
                )
                if n is not None and embedded_n is not None and n != embedded_n:
                    raise VerificationError(
                        f"{name}: supplied order conflicts with the required order"
                    )
                n_raw = n if n is not None else embedded_n
                if n_raw is None:
                    raise VerificationError(f"{name}: negative_positions format needs n/order")
                m = _to_int(n_raw, name=f"{name}.n")
                if m < 0:
                    raise VerificationError(f"{name}.n must be nonnegative")
                rows = [[1] * m for _ in range(m)]
                seen_positions: set[tuple[int, int]] = set()
                for pos_raw in _as_nonstring_list(
                    data[key], name=f"{name}.{key}"
                ):
                    pos = _as_nonstring_list(
                        pos_raw, name=f"{name} negative position"
                    )
                    if len(pos) != 2:
                        raise VerificationError(f"{name}: each negative position must be a pair")
                    i = _to_int(pos[0], name=f"{name}.negative_positions row")
                    j = _to_int(pos[1], name=f"{name}.negative_positions col")
                    if not (0 <= i < m and 0 <= j < m):
                        raise VerificationError(f"{name}: negative position out of range")
                    if (i, j) in seen_positions:
                        raise VerificationError(f"{name}: duplicate negative position")
                    seen_positions.add((i, j))
                    rows[i][j] = -1
                return rows
        for key in ("row_negative_positions", "rows_negative_positions", "negative_positions_by_row"):
            if key in data:
                row_sets = _as_nonstring_list(
                    data[key], name=f"{name}.{key}"
                )
                embedded_n_raw = _mapping_get_first(data, "n", "order", "size")
                embedded_n = (
                    None
                    if embedded_n_raw is None
                    else _to_int(embedded_n_raw, name=f"{name}.n")
                )
                if n is not None and embedded_n is not None and n != embedded_n:
                    raise VerificationError(
                        f"{name}: supplied order conflicts with the required order"
                    )
                m_raw = (
                    n
                    if n is not None
                    else embedded_n if embedded_n is not None else len(row_sets)
                )
                m = _to_int(m_raw, name=f"{name}.n")
                if len(row_sets) != m:
                    raise VerificationError(f"{name}: row_negative_positions has wrong number of rows")
                if m < 0:
                    raise VerificationError(f"{name}.n must be nonnegative")
                rows = [[1] * m for _ in range(m)]
                for i, cols in enumerate(row_sets):
                    seen_cols: set[int] = set()
                    for c_raw in _as_nonstring_list(
                        cols, name=f"{name}.{key}[{i}]"
                    ):
                        j = _to_int(c_raw, name=f"{name}.row_negative_positions col")
                        if not 0 <= j < m:
                            raise VerificationError(f"{name}: negative column out of range")
                        if j in seen_cols:
                            raise VerificationError(f"{name}: duplicate negative column in row {i}")
                        seen_cols.add(j)
                        rows[i][j] = -1
                return rows
        if "bit_rows" in data:
            bit_rows = _as_nonstring_list(
                data["bit_rows"], name=f"{name}.bit_rows"
            )
            rows = [_parse_pm1_sequence(row, name=f"{name}.bit_rows[{i}]") for i, row in enumerate(bit_rows)]
            if not rows or any(len(row) != len(rows[0]) for row in rows):
                raise VerificationError(f"{name}.bit_rows must form a nonempty rectangular matrix")
            embedded_n_raw = _mapping_get_first(data, "n", "order", "size")
            embedded_n = (
                None
                if embedded_n_raw is None
                else _to_int(embedded_n_raw, name=f"{name}.n")
            )
            if n is not None and embedded_n is not None and n != embedded_n:
                raise VerificationError(
                    f"{name}: supplied order conflicts with the required order"
                )
            target_n = n if n is not None else embedded_n
            if target_n is not None and (
                len(rows) != target_n
                or any(len(row) != target_n for row in rows)
            ):
                raise VerificationError(f"{name} must be {target_n}x{target_n}")
            return rows
        raise VerificationError(f"unsupported {name} dict format")

    raw_rows = _as_nonstring_list(data, name=name)
    rows = [
        _parse_pm1_sequence(row, name=f"{name}[{i}]")
        for i, row in enumerate(raw_rows)
    ]
    if n is not None and len(rows) != n:
        raise VerificationError(f"{name} must have {n} rows")
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise VerificationError(f"{name} must be a nonempty rectangular matrix")
    if n is not None and any(len(row) != n for row in rows):
        raise VerificationError(f"{name} must be {n}x{n}")
    return rows


def _check_square_shape(rows: Sequence[Sequence[Any]], n: int, *, name: str) -> None:
    if len(rows) != n or any(len(row) != n for row in rows):
        raise VerificationError(f"{name} must be {n}x{n}")


def _dot(row1: Sequence[int], row2: Sequence[int]) -> int:
    return sum(a * b for a, b in zip(row1, row2))


def _check_gram_equals_scalar_identity(rows: Sequence[Sequence[int]], scalar: int, *, name: str) -> None:
    n = len(rows)
    for i in range(n):
        d = _dot(rows[i], rows[i])
        if d != scalar:
            raise VerificationError(f"{name}: row {i} has norm-squared {d}, expected {scalar}")
        for j in range(i + 1, n):
            val = _dot(rows[i], rows[j])
            if val != 0:
                raise VerificationError(f"{name}: rows {i} and {j} have dot product {val}, expected 0")


def _parse_binary_operation_table_with_elements(
    data: Any, *, name: str = "operation table", outer_labels: Any = None
) -> tuple[list[list[int]], list[Any]]:
    """Parse a finite binary operation table and return (table, normalized labels)."""
    elements = _element_labels_or_none(outer_labels, name=name)
    payload = data
    if isinstance(data, Mapping):
        for key in (
            "table", "operation_table", "cayley_table", "multiplication_table",
            "operation", "op", "products",
        ):
            if key in data:
                payload = data[key]
                inner = _element_labels_or_none(data.get("elements", data.get("labels")), name=name)
                if inner is not None:
                    if elements is not None and elements != inner:
                        raise VerificationError(f"{name}: conflicting element labels")
                    elements = inner
                break
        else:
            if not data or not all(_is_nonstring_sequence(k) and len(k) == 2 for k in data):
                raise VerificationError(f"unsupported {name} dict format")

    if isinstance(payload, Mapping):
        pairs = list(payload.items())
        normalized_pairs = []
        if elements is None:
            seen: list[Any] = []
            for key, value in pairs:
                if not _is_nonstring_sequence(key) or len(key) != 2:
                    raise VerificationError(f"{name}: operation keys must be pairs")
                a = _hashable_key(key[0])
                b = _hashable_key(key[1])
                c = _hashable_key(value)
                try:
                    hash(a)
                    hash(b)
                    hash(c)
                except TypeError as exc:
                    raise VerificationError(
                        f"{name}: element labels must be hashable"
                    ) from exc
                normalized_pairs.append(((a, b), c))
                for z in (a, b, c):
                    if z not in seen:
                        seen.append(z)
            elements = seen
        else:
            normalized_pairs = []
            for key, value in pairs:
                if not _is_nonstring_sequence(key) or len(key) != 2:
                    raise VerificationError(f"{name}: operation keys must be pairs")
                a = _hashable_key(key[0])
                b = _hashable_key(key[1])
                c = _hashable_key(value)
                try:
                    hash(a)
                    hash(b)
                    hash(c)
                except TypeError as exc:
                    raise VerificationError(
                        f"{name}: element labels must be hashable"
                    ) from exc
                normalized_pairs.append(((a, b), c))
        if len(set(elements)) != len(elements):
            raise VerificationError(f"{name}: element labels must be distinct")
        index = {e: i for i, e in enumerate(elements)}
        n = len(elements)
        if len(pairs) != n * n:
            raise VerificationError(f"{name}: operation dictionary is incomplete")
        table: list[list[int | None]] = [[None] * n for _ in range(n)]
        for (a, b), value in normalized_pairs:
            if a not in index or b not in index or value not in index:
                raise VerificationError(f"{name}: operation uses an element outside the element list")
            if table[index[a]][index[b]] is not None:
                raise VerificationError(f"{name}: duplicate operation value for a pair")
            table[index[a]][index[b]] = index[value]
        if any(cell is None for row in table for cell in row):
            raise VerificationError(f"{name}: operation dictionary is incomplete")
        return [[int(cell) for cell in row] for row in table], list(elements)  # type: ignore[arg-type]

    rows = _as_nonstring_list(payload, name=name)
    if not rows:
        raise VerificationError(f"{name} must be a nonempty square table")
    normalized_rows = []
    for i, row in enumerate(rows):
        normalized_rows.append(
            _as_nonstring_list(row, name=f"{name} row {i}")
        )
    rows = normalized_rows
    n = len(rows)
    if any(len(row) != n for row in rows):
        raise VerificationError(f"{name} must be square")
    if elements is not None:
        if len(elements) != n or len(set(elements)) != n:
            raise VerificationError(f"{name}: element labels must be distinct and match table size")
        index = {e: i for i, e in enumerate(elements)}
        table = []
        for i, row in enumerate(rows):
            parsed_row = []
            for j, value in enumerate(row):
                key = _hashable_key(value)
                try:
                    hash(key)
                except TypeError as exc:
                    raise VerificationError(
                        f"{name}[{i}][{j}] is not a hashable element label"
                    ) from exc
                if key not in index:
                    raise VerificationError(f"{name}[{i}][{j}] is not in the element list")
                parsed_row.append(index[key])
            table.append(parsed_row)
        return table, list(elements)
    table = [[_to_int(value, name=f"{name}[{i}][{j}]") for j, value in enumerate(row)] for i, row in enumerate(rows)]
    if any(not 0 <= value < n for row in table for value in row):
        raise VerificationError(f"{name} entries must be integers in 0..n-1 when no labels are supplied")
    return table, list(range(n))


def _verify_group_table(table: Sequence[Sequence[int]]) -> tuple[int, list[int]]:
    """Verify a finite group table. Return (identity, inverses)."""
    n = len(table)
    if n == 0 or any(len(row) != n for row in table):
        raise VerificationError("group operation table must be nonempty and square")
    if any(not 0 <= x < n for row in table for x in row):
        raise VerificationError("group operation table is not closed")

    identity = None
    for e in range(n):
        if all(table[e][x] == x and table[x][e] == x for x in range(n)):
            identity = e
            break
    if identity is None:
        raise VerificationError("group table has no two-sided identity")

    inverses = [-1] * n
    for x in range(n):
        for y in range(n):
            if table[x][y] == identity and table[y][x] == identity:
                inverses[x] = y
                break
        if inverses[x] < 0:
            raise VerificationError("some group element has no two-sided inverse")

    for x in range(n):
        tx = table[x]
        for y in range(n):
            xy = tx[y]
            ty = table[y]
            for z in range(n):
                if table[xy][z] != tx[ty[z]]:
                    raise VerificationError("group operation is not associative")
    return identity, inverses


def _parse_sign_matrix_or_pair_dict(
    data: Any,
    *,
    n: int,
    name: str,
    labels: Sequence[Any] | None = None,
) -> list[list[int]]:
    """Parse a ±1 matrix, optionally from a complete pair dictionary using labels."""
    label_to_index: dict[Any, int] | None = None
    if labels is not None:
        normalized_labels = [_hashable_key(label) for label in labels]
        try:
            distinct_labels = set(normalized_labels)
        except TypeError as exc:
            raise VerificationError(f"{name}: labels must be hashable") from exc
        if len(normalized_labels) != n or len(distinct_labels) != n:
            raise VerificationError(f"{name}: labels must be distinct and have length {n}")
        label_to_index = {label: i for i, label in enumerate(normalized_labels)}

    def parse_pair_index(value: Any, *, role: str) -> int:
        if label_to_index is not None:
            return label_to_index[value]
        idx = _to_int(value, name=f"{name} {role} index")
        if not 0 <= idx < n:
            raise VerificationError(f"{name}: pair index out of range")
        return idx

    matrix_wrapper_keys = {
        "matrix", "H", "M", "array", "negative_positions", "minus_positions",
        "row_negative_positions", "rows_negative_positions", "negative_positions_by_row", "bit_rows",
    }
    if isinstance(data, Mapping) and not any(key in data for key in matrix_wrapper_keys):
        pairs = []
        if "entries" in data or "values" in data:
            entries = _as_nonstring_list(
                _mapping_get_first(data, "entries", "values"),
                name=f"{name} entries/values",
            )
            for entry_raw in entries:
                entry = _as_nonstring_list(
                    entry_raw, name=f"{name} entry"
                )
                if len(entry) == 2:
                    pair = _as_nonstring_list(
                        entry[0], name=f"{name} entry pair"
                    )
                    if len(pair) != 2:
                        raise VerificationError(
                            f"{name}: each entry must be ((row,col), sign) or (row,col,sign)"
                        )
                    value = entry[1]
                    a_raw, b_raw = pair
                elif len(entry) == 3:
                    a_raw, b_raw, value = entry
                else:
                    raise VerificationError(f"{name}: each entry must be ((row,col), sign) or (row,col,sign)")
                pairs.append((_hashable_key(a_raw), _hashable_key(b_raw), value))
        else:
            for key, value in data.items():
                if not _is_nonstring_sequence(key) or len(key) != 2:
                    raise VerificationError(f"{name}: dict keys must be pairs of indices or labels")
                pairs.append((_hashable_key(key[0]), _hashable_key(key[1]), value))
        # Resolve the convention once. Labels 1..n overlap indices 0..n-1.
        if label_to_index is not None:
            try:
                if not all(a in label_to_index and b in label_to_index for a, b, _ in pairs):
                    label_to_index = None
            except TypeError as exc:
                raise VerificationError(f"{name}: pair labels must be hashable") from exc
        rows: list[list[int | None]] = [[None] * n for _ in range(n)]
        for a, b, value in pairs:
            i = parse_pair_index(a, role="row")
            j = parse_pair_index(b, role="col")
            if rows[i][j] is not None:
                raise VerificationError(f"{name}: duplicate entry for a pair")
            rows[i][j] = _parse_sign(value, name=f"{name}[{i}][{j}]")
        if any(cell is None for row in rows for cell in row):
            raise VerificationError(f"{name}: pair dictionary is incomplete")
        return [[int(cell) for cell in row] for row in rows]  # type: ignore[arg-type]
    return _parse_pm1_matrix(data, n=n, name=name)


def verify_cocyclic_hadamard_188(candidate: Any) -> ValidationResult:
    """Verify a cocyclic Hadamard matrix of order 188.

    A raw Hadamard matrix alone does not prove cocyclicity. The accepted proof-carrying
    formats are:
    - {"group_table": table, "cocycle": psi}
    - {"operation_table": table, "cocycle_matrix": psi}
    - {"group_table": table, "derived_matrix": H} where H itself is used as psi.

    The table must define a group of order 188; psi must be a ±1-valued 2-cocycle, and
    the matrix (psi(g,h)) must be Hadamard.
    """
    if not isinstance(candidate, Mapping):
        raise VerificationError("cocyclic Hadamard witnesses must include a group table and a cocycle")
    group_payload = None
    for key in ("group_table", "operation_table", "cayley_table", "multiplication_table", "group"):
        if key in candidate:
            group_payload = candidate[key]
            break
    if group_payload is None:
        raise VerificationError("cocyclic witness needs a finite group operation table")
    table, elements = _parse_binary_operation_table_with_elements(
        group_payload,
        name="group table",
        outer_labels=candidate.get("elements", candidate.get("labels")),
    )
    n = len(table)
    if n != 188:
        raise VerificationError("cocyclic Hadamard group must have order 188")
    _verify_group_table(table)

    cocycle_payload = None
    for key in ("cocycle", "psi", "cocycle_matrix", "derived_matrix", "matrix", "H"):
        if key in candidate:
            cocycle_payload = candidate[key]
            break
    if cocycle_payload is None:
        raise VerificationError("cocyclic witness needs a ±1-valued cocycle matrix")
    psi = _parse_sign_matrix_or_pair_dict(cocycle_payload, n=n, name="cocycle", labels=elements)

    for x in range(n):
        for y in range(n):
            xy = table[x][y]
            for z in range(n):
                yz = table[y][z]
                if psi[x][y] * psi[xy][z] != psi[x][yz] * psi[y][z]:
                    return ValidationResult(False, "Cocyclic Hadamard order 188", "2-cocycle identity fails")

    try:
        _check_gram_equals_scalar_identity(psi, n, name="cocyclic matrix")
    except VerificationError as exc:
        return ValidationResult(False, "Cocyclic Hadamard order 188", str(exc))
    return ValidationResult(True, "Cocyclic Hadamard order 188", "valid counterexample witness", {"order": n})


def _parse_blocks(candidate: Any) -> tuple[list[frozenset[Any]], list[Any] | None]:
    points = None
    payload = candidate
    if isinstance(candidate, Mapping):
        payload = _mapping_get_first(
            candidate, "blocks", "block_list", "B", "design"
        )
        points_payload = _mapping_get_first(
            candidate, "points", "point_set", "vertices"
        )
        if points_payload is not None:
            points = [
                _hashable_key(point)
                for point in _as_nonstring_list(
                    points_payload, name="point list"
                )
            ]
            try:
                set(points)
            except TypeError as exc:
                raise VerificationError(
                    "point list must contain hashable point labels"
                ) from exc
    block_values = _as_nonstring_list(payload, name="Steiner block list")
    if len(block_values) > 20_000:
        raise VerificationError("Steiner block list is unreasonably large")
    blocks = []
    for index, block in enumerate(block_values):
        block_list = [
            _hashable_key(point)
            for point in _as_nonstring_list(
                block, name=f"Steiner block {index}"
            )
        ]
        try:
            block_set = frozenset(block_list)
        except TypeError as exc:
            raise VerificationError(
                "each block must contain hashable point labels"
            ) from exc
        if len(block_set) != len(block_list):
            raise VerificationError("a block contains a repeated point")
        blocks.append(block_set)
    return blocks, points


def verify_steiner_3_design(candidate: Any, *, block_size: int, v: int) -> ValidationResult:
    """Verify a Steiner system S(3, block_size, v)."""
    if block_size < 4 or v <= block_size:
        raise VerificationError("invalid Steiner 3-design parameters")
    if isinstance(candidate, Mapping):
        supplied_block_size = _mapping_get_first(
            candidate, "block_size", "k"
        )
        supplied_v = _mapping_get_first(candidate, "v", "num_points", "order")
        if supplied_block_size is not None and _to_int(
            supplied_block_size, name="block_size"
        ) != block_size:
            raise VerificationError(
                "supplied block_size conflicts with the selected Steiner validator"
            )
        if supplied_v is not None and _to_int(
            supplied_v, name="number of points"
        ) != v:
            raise VerificationError(
                "supplied point count conflicts with the selected Steiner validator"
            )
    blocks_raw, points_payload = _parse_blocks(candidate)
    if points_payload is None:
        point_order = []
        seen = set()
        for block in blocks_raw:
            for point in block:
                if point not in seen:
                    seen.add(point)
                    point_order.append(point)
    else:
        if len(set(points_payload)) != len(points_payload):
            raise VerificationError("point list contains duplicates")
        point_order = points_payload
    if len(point_order) != v:
        raise VerificationError(f"Steiner system must have exactly {v} points")
    point_index = {p: i for i, p in enumerate(point_order)}

    blocks: list[tuple[int, ...]] = []
    for block in blocks_raw:
        if len(block) != block_size:
            raise VerificationError(f"each block must have size {block_size}")
        try:
            idx_block = tuple(sorted(point_index[p] for p in block))
        except KeyError as exc:
            raise VerificationError("block contains a point outside the point set") from exc
        blocks.append(idx_block)
    if len(set(blocks)) != len(blocks):
        raise VerificationError("duplicate blocks are not allowed")

    expected_blocks_num = math.comb(v, 3)
    expected_blocks_den = math.comb(block_size, 3)
    if expected_blocks_num % expected_blocks_den != 0:
        raise VerificationError("parameters do not satisfy the divisibility condition")
    expected_blocks = expected_blocks_num // expected_blocks_den
    if len(blocks) != expected_blocks:
        return ValidationResult(False, f"Steiner S(3,{block_size},{v})", f"expected {expected_blocks} blocks, got {len(blocks)}")

    triple_count: Counter[tuple[int, int, int]] = Counter()
    for block in blocks:
        for triple in itertools.combinations(block, 3):
            triple_count[triple] += 1
            if triple_count[triple] > 1:
                return ValidationResult(False, f"Steiner S(3,{block_size},{v})", "some triple occurs more than once")
    if len(triple_count) != math.comb(v, 3):
        return ValidationResult(False, f"Steiner S(3,{block_size},{v})", "some triple occurs zero times")
    return ValidationResult(True, f"Steiner S(3,{block_size},{v})", "valid counterexample witness", {"v": v, "block_size": block_size, "blocks": len(blocks)})


def verify_steiner_3_5_41(candidate: Any) -> ValidationResult:
    return verify_steiner_3_design(candidate, block_size=5, v=41)


def verify_steiner_3_6_46(candidate: Any) -> ValidationResult:
    return verify_steiner_3_design(candidate, block_size=6, v=46)

