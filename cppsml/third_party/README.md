# cppsml third-party provenance

This directory contains the exact vendored sources used by native third-party
boundaries. The hashes below are SHA-256 hashes of the files bundled in
this checkout; update them with every vendor refresh.

## nanoarrow 0.8.0

Apache Arrow nanoarrow release `0.8.0`:

- Upstream repository: <https://github.com/apache/arrow-nanoarrow>
- Release page: <https://github.com/apache/arrow-nanoarrow/releases/tag/apache-arrow-nanoarrow-0.8.0>
- Release tag: `apache-arrow-nanoarrow-0.8.0`
- Dereferenced release revision: `a579fbf5d192e85b6249935e117de7d02a6dc4e9`
- Official source archive: <https://downloads.apache.org/arrow/apache-arrow-nanoarrow-0.8.0/apache-arrow-nanoarrow-0.8.0.tar.gz>
- Official source archive SHA-512:
  `98f9f4c8dada0175e39e02d2baa01d0f63ad94636925cd289cbffa423de26bf0ede437aaa1ec10ff91e7d375e72cfddd950d040602520ab7891ab4c6337ce4f7`

The bundled output of `ci/scripts/bundle.py` is core-only and excludes device,
IPC, testing, and flatcc extensions:

| Bundled file | SHA-256 |
| --- | --- |
| `nanoarrow/nanoarrow.c` | `647bcf7fe799815acf7263e9969a93c2f3a64bf3f49b8b5bfd3845c2e134fe01` |
| `nanoarrow/nanoarrow.h` | `5847a76508f592359d5922fcf01f653f98bc7f9527757a5de06a10414376e2e2` |
| `nanoarrow/nanoarrow.hpp` | `566c838064bf9535a9f1cb9654ad1a7f9e81e862ab5d82198d1b6d68682fc895` |
| `nanoarrow/LICENSE.txt` | `abdc436530c715318d843424f4f9b7b817f80f592678526942c2070ace3cba71` |
| `nanoarrow/NOTICE.txt` | `09026abb630fd06cb418815d48535cd46cb102fe6fc307debb586fa2ac49482e` |

## PicoSHA2

PicoSHA2 is the header-only SHA-256 provider behind the SML-owned wrapper.

- Upstream repository: <https://github.com/okdshin/PicoSHA2>
- Bundled revision: `161cb3fc4170fa7a3eca9e582cebd27cc4d1fe29`
- Source marker in the header: `picosha2:20140213`
- License: MIT
- `picosha2/picosha2.h` SHA-256:
  `b13c180161ffac8d0adc81e033e493c409457c4d1258ab9781ac80579ba3bdd8`
- `picosha2/LICENSE` SHA-256:
  `6c30eb1f37554ec4199cb82a8c86d9e7a852da78a757832bebb03ac9ddc44ff1`

## ONNX Runtime 1.22.0 C API

The native evaluator runtime-loads an operator library supplied by an ONNX Runtime
installation. It compiles against the stable C API at the project's declared minimum
runtime version; no runtime binary is vendored.

- Upstream repository: <https://github.com/microsoft/onnxruntime>
- Release tag: `v1.22.0`
- License: MIT
- `onnxruntime/onnxruntime_c_api.h` SHA-256:
  `d683537d0fdc29e977b5520f7f15d87a0ac212ae6d94fa9be8893a52655621ae`
- `onnxruntime/LICENSE` SHA-256:
  `2f07c72751aed99790b8a4869cf2311df85a860b22ded05fa22803587a48922c`

## Vendor updates

1. Record the nanoarrow release tag, dereferenced commit, archive URL, and
   published archive checksum.
2. Verify the archive against its published SHA-512 sidecar before unpacking;
   run `ci/scripts/bundle.py` for core-only output. Do not add device, IPC,
   testing, or flatcc output unless the native boundary changes.
3. Replace only the generated nanoarrow core files and verbatim license/notice
   files; copy PicoSHA2 and ONNX Runtime headers and MIT licenses from their
   recorded revisions.
4. Recompute every file hash with
   `shasum -a 256 cppsml/third_party/nanoarrow/* cppsml/third_party/picosha2/* cppsml/third_party/onnxruntime/*`
   and review unexpected file or byte changes before updating this document.
5. Build both native paths, run CTest and installed-extension protocol tests,
   and confirm the public-boundary guard proves nanoarrow is private.

The vendored nanoarrow C source is compiled as C11 in both build paths. The Python
extension is one mixed C/C++ extension; its C11 flags come from
`MixedLanguageBuildExt`.

## Public boundary and verification

Public headers under `cppsml/include/cppsml/arrow/` expose only the Arrow C
Data/Stream ABI and do not include nanoarrow headers. CMake links
`cppsml_nanoarrow` privately into `cppsml_arrow`; nanoarrow includes are implementation
details of the native Arrow adapter in `cppsml/src/arrow/` and its tests.

Verification covers Ubuntu CI and the Darwin development host.
When building with uv's Darwin Python, set `MACOSX_DEPLOYMENT_TARGET=11.0` so
clang accepts the filesystem APIs used by cppsml. Colab is not a verified
environment.
