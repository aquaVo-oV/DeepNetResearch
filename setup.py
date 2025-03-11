from setuptools import setup, Extension
from setuptools import find_packages
import torch
from torch.utils.cpp_extension import BuildExtension, CppExtension

setup(
    name='myadd',
    ext_modules=[
        CppExtension(
            'myadd',
            ['csrc/functions/myadd.cpp'],
            include_dirs=['../../repos/Debug/libtorch/include']
        ),
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)