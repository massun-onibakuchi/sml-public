# Tests

The CMake native build does not update the in-place Python extension. After C++ edits,
rebuild it from the repository root before running Python tests:

```sh
uv run --no-sync python setup.py build_ext --inplace
```
