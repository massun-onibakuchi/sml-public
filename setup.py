"""Generate the Python wrapper and let CMake link it to the native bindings."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig

from Cython.Build import cythonize
from setuptools import Extension, find_packages, setup
from setuptools.command.build_ext import build_ext

import cmake
import ninja
import numpy
import splendor_game

ROOT = Path(__file__).resolve().parent


class NativeBuildExt(build_ext):
    def build_extension(self, ext):
        source, = ext.sources  # Cython-generated C++
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        prefix = splendor_game.NATIVE_PREFIX
        toolchain = {name: os.environ.get(name, "") for name in (
            "CC", "CXX", "CPPFLAGS", "CFLAGS", "CXXFLAGS", "ARCHFLAGS", "MACOSX_DEPLOYMENT_TARGET",
        )}
        identity = json.dumps([str(prefix), sys.executable, toolchain], sort_keys=True).encode()
        build = ROOT / "build" / ("cppsml-python-ninja-" + hashlib.sha256(identity).hexdigest()[:12])
        args = [
            "-S", str(ROOT / "cppsml"), "-B", str(build), "-DCMAKE_BUILD_TYPE=Release",
            "-G", "Ninja", f"-DCMAKE_MAKE_PROGRAM={Path(ninja.BIN_DIR) / 'ninja'}",
            "-DCMAKE_POSITION_INDEPENDENT_CODE=ON", "-DCPPSML_BUILD_TESTS=OFF",
            "-DCPPSML_USE_INSTALLED_GAME=ON", f"-DCMAKE_PREFIX_PATH={prefix}",
            f"-DCPPSML_PYTHON_SOURCE={Path(source).resolve()}",
            f"-DPython3_EXECUTABLE={sys.executable}", f"-DCPPSML_NUMPY_INCLUDE={numpy.get_include()}",
            f"-DCMAKE_C_FLAGS={toolchain['CPPFLAGS']} {toolchain['CFLAGS']}",
            f"-DCMAKE_CXX_FLAGS={toolchain['CPPFLAGS']} {toolchain['CXXFLAGS']}",
        ]
        if sys.platform == "darwin":
            archs = re.findall(r"-arch\s+(\S+)", toolchain["ARCHFLAGS"])
            if not archs:
                arch = sysconfig.get_platform().rsplit("-", 1)[-1]
                archs = ["arm64", "x86_64"] if arch == "universal2" else [arch]
            target = toolchain["MACOSX_DEPLOYMENT_TARGET"] or sysconfig.get_config_var("MACOSX_DEPLOYMENT_TARGET")
            args += [f"-DCMAKE_OSX_ARCHITECTURES={';'.join(archs)}", f"-DCMAKE_OSX_DEPLOYMENT_TARGET={target}"]
        binary = str(Path(cmake.CMAKE_BIN_DIR) / "cmake")
        subprocess.run([binary, *args], check=True)
        jobs = [] if os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") else ["--parallel", str(os.cpu_count() or 1)]
        subprocess.run([binary, "--build", str(build), "--target", "_cppsml", *jobs], check=True)
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(build / output.name, output)


setup(
    packages=find_packages(include=("splendor_ai", "splendor_ai.*")),
    ext_modules=cythonize([Extension(
        "splendor_ai.bindings._cppsml", ["splendor_ai/bindings/_cppsml.pyx"], language="c++",
    )], include_path=[str(Path(splendor_game.__file__).resolve().parent.parent)],
        compiler_directives={"language_level": 3}),
    cmdclass={"build_ext": NativeBuildExt}, include_package_data=True,
)
