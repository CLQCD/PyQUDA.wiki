## Prerequisites
- OpenMPI/MPICH2
- Python >= 3.7
  - `cython>=3`
  - `numpy`
  - `cupy>=12` (optional)
  - `torch` (optional)
  - `mpi4py`
- QUDA
  - CMake >= 3.18
  - Git
  - GCC/Clang (supports C++17)
  - CUDA Toolkit >= 11

## Build and install QUDA
```bash
git clone https://github.com/lattice/quda.git
mkdir -p quda/build
pushd quda/build
cmake .. -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_TYPE=RELEASE \
    -DQUDA_GPU_ARCH=sm_60 -DQUDA_MPI=ON \
    -DQUDA_COVDEV=ON -DQUDA_LAPLACE=ON -DQUDA_MULTIGRID=ON \
    -DQUDA_CLOVER_DYNAMIC=OFF -DQUDA_CLOVER_RECONSTRUCT=OFF \
    -DQUDA_DIRAC_CLOVER_HASENBUSCH=OFF -DQUDA_DIRAC_DOMAIN_WALL=OFF \
    -DQUDA_DIRAC_TWISTED_CLOVER=OFF -DQUDA_DIRAC_TWISTED_MASS=OFF \
    -DQUDA_DIRAC_NDEG_TWISTED_CLOVER=OFF -DQUDA_DIRAC_NDEG_TWISTED_MASS=OFF
cmake --build . -j32 && cmake --install .
popd
```
The `QUDA_GPU_ARCH` term should be set to the architecture of your device. The default installation path of QUDA will be `/path/to/quda/build/usqcd`. PyQUDA will use this path then.

## Install PyQUDA
```bash
git clone --recursive https://github.com/CLQCD/PyQUDA.git
pushd PyQUDA
export QUDA_PATH=/path/to/quda/build/usqcd
python3 -m pip install .
popd
```
Here we use an environment variable `QUDA_PATH` to tell PyQUDA where to find the `libquda.so`.

