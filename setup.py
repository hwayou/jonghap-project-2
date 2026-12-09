"""Build the optional SIMD kernels on AArch64 Linux boards."""
import platform
import sys

from setuptools import Extension, setup

extensions = []
if sys.platform == "linux" and platform.machine() == "aarch64":
    extensions.append(Extension(
        "dilemma_zone._neon", ["src/dilemma_zone/_neon.c"],
        extra_compile_args=["-O3", "-std=c11", "-pthread"],
        extra_link_args=["-pthread"], libraries=["m"], optional=True,
    ))
setup(ext_modules=extensions)
