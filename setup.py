import os
import re
import sys
from skbuild import setup


with open('{}/CMakeLists.txt'.format(os.path.dirname(os.path.abspath(__file__))), 'r') as f:
    match = re.search(r'VERSION (\d+\.\d+\.\d+)', f.read())
    version = match.group(1) if match else '0.0.0'

setup(
    name='pyalgorithm',
    version=version,
    author='Jun Luan',
    author_email='mutate@aliyun.com',
    description='A python wrapper for algorithm',
    license='Apache-2.0',
    zip_safe=False,
    packages=['pyalgorithm'],
    cmake_install_dir='pyalgorithm',
    cmake_args=['-DCMAKE_BUILD_TYPE=Release',
                '-DUSE_CUDA=OFF',
                '-DBUILD_EXAMPLES=OFF',
                '-DBUILD_PYTHON=ON',
                '-DPYTHON_EXECUTABLE={}'.format(sys.executable)]
)
