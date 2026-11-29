from cpython.pycapsule cimport PyCapsule_GetPointer, PyCapsule_New


cdef extern from "cppsml/arrow/stream.hpp" namespace "cppsml::arrow":
    cppclass ArrowStreamPair:
        void* episodes
        void* decisions
    void release_arrow_stream(void* stream) noexcept


cdef void _release_stream_capsule(object capsule) noexcept:
    cdef void* pointer = PyCapsule_GetPointer(capsule, "arrow_array_stream")
    if pointer != NULL:
        release_arrow_stream(pointer)


cdef void* _stream_pointer(object capsule, str reader_name) except NULL:
    cdef void* stream = PyCapsule_GetPointer(capsule, "arrow_array_stream")
    if stream == NULL:
        raise ValueError(f"{reader_name} did not export an ArrowArrayStream")
    return stream


cdef object _export_stream(void* stream):
    try:
        import pyarrow as pa
        capsule = PyCapsule_New(stream, "arrow_array_stream", _release_stream_capsule)
        stream = NULL
        return pa.RecordBatchReader._import_from_c_capsule(capsule)
    finally:
        release_arrow_stream(stream)


cdef tuple _export_stream_pair(void* first, void* second):
    # _export_stream consumes its argument even on failure. The second stream
    # remains ours until the first transfer succeeds.
    try:
        reader = _export_stream(first)
    except BaseException:
        release_arrow_stream(second)
        raise
    return reader, _export_stream(second)
