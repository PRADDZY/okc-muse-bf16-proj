"""S030b independent CPU oracle for parent-aware route-count buckets."""


def bucket_tiles(parent_tile):
    if parent_tile not in (8, 16, 32, 48, 64):
        raise ValueError('unsupported parent tile')
    return min(parent_tile, 16), max(parent_tile, 32)


def route_buckets(local_ids, experts, parent_tile):
    if not 1 <= experts <= 64:
        raise ValueError('expert count outside supported domain')
    ids = list(local_ids)
    if any(not isinstance(x, int) or x < -1 or x >= experts for x in ids):
        raise ValueError('invalid local expert ID')
    counts = [ids.count(expert) for expert in range(experts)]
    small, large = bucket_tiles(parent_tile)
    tables = {}
    for tile in (small, large):
        routes, owners = [], []
        for expert, count in enumerate(counts):
            if count == 0 or (small if count <= 16 else large) != tile:
                continue
            live = [row for row, owner in enumerate(ids) if owner == expert]
            padded = (count + tile - 1) // tile * tile
            routes.extend(live + [len(ids)] * (padded - count))
            owners.extend([expert] * (padded // tile))
        tables[tile] = (routes, owners, [len(routes), 0])
    return counts, tables


def certify_buckets(local_ids, counts, tables, parent_tile):
    reference_counts, reference_tables = route_buckets(local_ids, len(counts), parent_tile)
    if list(counts) != reference_counts or set(tables) != set(reference_tables):
        raise AssertionError('histogram or tile mismatch')
    seen = []
    for tile, (expected_routes, expected_owners, expected_meta) in reference_tables.items():
        routes, owners, metadata = tables[tile]
        if list(metadata) != expected_meta:
            raise AssertionError('padded extent or inactive-prefix count mismatch')
        if list(routes[:metadata[0]]) != expected_routes:
            raise AssertionError('route order, coverage or sentinel mismatch')
        if list(owners[:metadata[0] // tile]) != expected_owners:
            raise AssertionError('expert block ownership mismatch')
        seen.extend(row for row in routes[:metadata[0]] if row < len(local_ids))
    if sorted(seen) != [row for row, owner in enumerate(local_ids) if owner >= 0]:
        raise AssertionError('bucket outputs overlap or omit live routes')
    return True
