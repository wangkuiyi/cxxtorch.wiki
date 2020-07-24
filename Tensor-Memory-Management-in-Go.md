Go doesn't provide type destructor, so there is no way to decrease the reference count as does with a smart pointer in C++.

Therefore, I am trying to figure out the memory management in Go using math properties of deep learning.

## Two Types Of Tensors

There are basically two types of tensors in a deep learning program.

1. Intermediate results, including the input data tensor.
   1. including those who require grad, and
   1. who don't.

1. Gradients
   Each intermediate result has a corresponding gradient.

1. Model parameters.

We cannot free/destroy the intermediate results after they get out of their scope, or as in destructors of C++, because they are going to be used in the backward pass to compute the gradients.  Instead, we can free them, together with the gradients, after the backward pass.

In C++, we delay the freeing using smart pointers and reference counts, this is because C++ provides destructors, which can decrease the reference count in time.  In Go, we don't have this possibility.  I am wondering if a global registry of intermediate results could work as an alternative.