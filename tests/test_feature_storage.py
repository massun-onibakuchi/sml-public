"""Lossless storage boundaries shared by prepared-cache and evidence consumers."""

import numpy as np
import pytest

from splendor_ai.preparation._storage import PAGE_ROWS, TokenRows, dictionary_pages


@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_native_dictionary_gather_preserves_bits_at_page_and_prefix_boundaries(dtype):
    # Every row in the first page is distinct: exercise code 65535, not just
    # a frequently repeated small dictionary. Float rows include signed zero.
    bits = np.arange(PAGE_ROWS + 13, dtype=np.uint32)
    if dtype == np.uint8:
        values = bits.view(np.uint8).reshape(-1, 4).copy()
    else:
        values = np.column_stack((bits.astype(np.float32), np.full(len(bits), -0.0, np.float32)))
    pages = list(dictionary_pages(values))
    codes, entries, sizes = [np.concatenate([p[i] for p in pages]) for i in range(3)]
    full = TokenRows([(codes, entries, sizes, len(values))], (values.shape[1],))
    prefix = TokenRows([(codes, entries, sizes, PAGE_ROWS + 1)], (values.shape[1],))
    joined = TokenRows.concatenate([prefix, full])
    expected = np.concatenate([values[:PAGE_ROWS + 1], values])
    indices = np.array([len(expected) - 1, PAGE_ROWS, PAGE_ROWS - 1, PAGE_ROWS + 1, 0, PAGE_ROWS])
    np.testing.assert_array_equal(joined[indices].view(np.uint8), expected[indices].view(np.uint8))
    assert joined[np.array([], np.int64)].shape == (0, values.shape[1])
    with pytest.raises(IndexError):
        joined[np.array([len(expected)])]
    with pytest.raises(IndexError):
        joined[np.array([-1])]
    codes[-1] = 13  # second page has only 13 dictionary entries
    with pytest.raises(ValueError, match="code outside"):
        full[np.array([len(values) - 1])]
