"""Private native ONNX runtime discovery and execution-provider resolution."""

from pathlib import Path


def _runtime() -> tuple[Path, dict]:
    try:
        import onnxruntime as ort
    except ImportError as error:  # pragma: no cover - explicit dependency failure
        raise RuntimeError("native ONNX inference requires the onnxruntime extra") from error
    from splendor_ai.bindings._cppsml import _onnx_execution_info

    package = Path(ort.__file__).parent / "capi"
    candidates = {
        path
        for pattern in (
            "libonnxruntime.so*",
            "libonnxruntime.*.dylib",
            "onnxruntime.dll",
        )
        for path in package.glob(pattern)
        if "providers" not in path.name
    }
    if len(candidates) != 1:
        raise RuntimeError("could not identify one ONNX Runtime shared library")
    library = next(iter(candidates))
    info = _onnx_execution_info(str(library))
    if info["resolved_provider"] != "CPUExecutionProvider":
        ort.preload_dlls()
    if info["resolved_provider"] == "TensorrtExecutionProvider":
        try:
            # The wheel loads its native libraries before ORT opens the provider.
            import tensorrt  # noqa: F401
        except ImportError as error:
            raise RuntimeError(
                "TensorRT inference requires the tensorrt extra and its CUDA libraries"
            ) from error
    return library, info


def runtime_library() -> Path:
    return _runtime()[0]


def execution_info() -> dict:
    return _runtime()[1]


__all__: list[str] = []
