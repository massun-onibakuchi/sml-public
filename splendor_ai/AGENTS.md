# AGENTS.md — splendor_ai

- Do not add Python fallbacks for native paths.
- Discover ONNX Runtime from the installed `onnxruntime` package using
  `bindings/onnx_runtime.py`; missing or ambiguous libraries are errors.
