"""Shared limits for native Reader inspection."""
MAX_ROWS = 2000
MAX_COLUMNS = 64
MAX_PLOT_ROWS = 20000
MAX_PLOT_COLUMNS = 8
MAX_SELECTIONS = 8
MAX_BYTES = 16 * 1024 * 1024


def preview_slices(shape, rows, columns=MAX_COLUMNS):
    if not shape:
        return ()
    result = [slice(0, min(shape[0], rows))]
    remaining = columns
    for size in shape[1:]:
        count = min(size, remaining)
        result.append(slice(0, count))
        remaining = max(1, remaining // max(1, count))
    return tuple(result)
