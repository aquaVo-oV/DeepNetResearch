#include <torch/extension.h>

torch::Tensor madd(torch::Tensor x, torch::Tensor y) {
  return x + y;
}

PYBIND11_MODULE(myadd, m) {
  m.def("myadd", &madd, "madd");
}