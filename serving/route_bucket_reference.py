"""Independent CPU ownership oracle for count-selected Marlin route tiles."""


def route_buckets(local_ids, experts):
    if not 1 <= experts <= 64:
        raise ValueError("expert count outside supported domain")
    ids = list(local_ids)
    if any(not isinstance(x, int) or x < -1 or x >= experts for x in ids):
        raise ValueError("invalid local expert ID")
    counts = [ids.count(expert) for expert in range(experts)]
    tables = {}
    for tile in (16, 32):
        routes, owners = [], []
        for expert, count in enumerate(counts):
            if count == 0 or (16 if count <= 16 else 32) != tile:
                continue
            live = [row for row, owner in enumerate(ids) if owner == expert]
            padded = (count + tile - 1) // tile * tile
            routes.extend(live + [len(ids)] * (padded - count))
            owners.extend([expert] * (padded // tile))
        tables[tile] = (routes, owners, [len(routes), 0])
    return counts, tables


def certify_buckets(local_ids, counts, tables):
    """Reject duplicates, omissions, wrong ownership, order or padding."""
    reference_counts, reference_tables = route_buckets(local_ids, len(counts))
    if list(counts) != reference_counts:
        raise AssertionError("histogram mismatch")
    seen = []
    for tile in (16, 32):
        routes, owners, metadata = tables[tile]
        expected_routes, expected_owners, expected_metadata = reference_tables[tile]
        if list(metadata) != expected_metadata:
            raise AssertionError("padded extent or inactive-prefix count mismatch")
        if list(routes[:metadata[0]]) != expected_routes:
            raise AssertionError("route order, coverage or sentinel mismatch")
        if list(owners[:metadata[0] // tile]) != expected_owners:
            raise AssertionError("expert block ownership mismatch")
        seen.extend(row for row in routes[:metadata[0]] if row < len(local_ids))
    expected = [i for i, owner in enumerate(local_ids) if owner >= 0]
    if sorted(seen) != expected:
        raise AssertionError("bucket output slots overlap or omit live routes")
    return True
