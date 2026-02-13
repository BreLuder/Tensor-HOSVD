A lightweight, pure-NumPy toolkit for computing the Higher-Order Singular Value Decomposition (HOSVD) on $N$-way tensors.Unlike many complex libraries, Tensor-HOSVD is built from scratch with an emphasis on mathematical transparency and modularity. It provides the tools to decompose a tensor into its core representation and factor matrices using the Tucker decomposition model.

Features Dimension: Works for 3D, 4D, and $N$-dimensional tensors.

Modular Design: Separate functions for tensor unfolding, mode-$i$ products, and singular value extraction.

Two Implementation Styles:
classic_HOSVD: A streamlined, iterative approach.
alternative_HOSVD: A sequential, step-by-step projection approach.
Rank-Based Truncation: Automatically extracts columns based on the mathematical rank of the unfolded modes.