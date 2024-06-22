Python wrapper for [QUDA](https://github.com/lattice/quda) written in Cython.

This project aims to benefit from the optimized linear algebra library [CuPy](https://github.com/cupy/cupy) in Python based on CUDA. CuPy and QUDA will allow us to perform most lattice QCD research operations with high performance. [PyTorch](https://github.com/pytorch/pytorch) is an alternative option.

This project is based on the latest QUDA [`develop`](https://github.com/lattice/quda/tree/develop) branch. PyQUDA should be compatible with any commit of QUDA after Oct 2023, but leave some features disabled.

