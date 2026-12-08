#include <iostream>
#include <vector>

#include "paddle/cinn/hlir/framework/pir/trivial_op_impl.h"

namespace ir = cinn::ir;
namespace fusion = cinn::hlir::framework::pir::trivial_fusion_detail;

int main() {
  using ir::Expr;
  const std::vector<int> shape{2};
  auto total = cinn::lang::Placeholder<int>("total", shape).tensor();
  auto out = cinn::lang::Placeholder<int>("out", shape).tensor();
  ir::Var i(2, "i"), j(2, "j"), r(Expr(0), Expr(2), "r", true);

  // total[i] = sum_r(i + r). Both consumer indices are valid for every j.
  auto sum = ir::Add::Make(ir::Add::Make(total(std::vector<Expr>{i}), i), r);
  fusion::ReduceOp producer(
      fusion::CreateReduceExpr({i}, {r}, Expr(0), sum, total, total));
  auto choice = ir::Select::Make(
      ir::LT::Make(j, Expr(1)), total({Expr(0)}), total({Expr(1)}));
  fusion::FusibleOp consumer =
      fusion::TrivialOp(fusion::CreateTrivialExpr({j}, choice, out));

  std::cout << "producer before\n" << producer.GetFuncBody() << '\n';
  std::cout << "consumer before\n" << fusion::_GetRootExpr(consumer) << '\n';
  auto producers = fusion::TransformReduceLoopRange(producer, &consumer, {});
  for (const auto& result : producers) {
    std::cout << "producer after\n" << fusion::_GetRootExpr(result) << '\n';
  }
  std::cout << "consumer after\n" << fusion::_GetRootExpr(consumer) << '\n';
}
