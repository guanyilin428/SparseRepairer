"""Optional intermediate capacities; ordinary powers of two remain the default."""


def mixed_capacity(rows):
    if isinstance(rows, bool) or not isinstance(rows, int):
        raise TypeError('mixed graph row count must be an integer')
    if rows <= 0:
        raise ValueError('mixed graph row count must be positive')
    capacity = 1 << (rows - 1).bit_length()
    if 32 <= capacity <= 512:
        midpoint = 3 * capacity // 4
        if rows <= midpoint:
            return midpoint
    return capacity
