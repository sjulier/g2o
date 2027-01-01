// g2o - General Graph Optimization
// Copyright (C) 2014 R. Kuemmerle, G. Grisetti, W. Burgard
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are
// met:
//
// * Redistributions of source code must retain the above copyright notice,
//   this list of conditions and the following disclaimer.
// * Redistributions in binary form must reproduce the above copyright
//   notice, this list of conditions and the following disclaimer in the
//   documentation and/or other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS
// IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED
// TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A
// PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
// HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
// SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED
// TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
// PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
// LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
// NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#include <cmath>

#include "g2o/config.h"
#include "g2o/core/jacobian_workspace.h"
#include "g2o/types/sba/edge_se3_expmap.h"
#include "g2o/types/sba/vertex_se3_expmap.h"
#include "gtest/gtest.h"
#include "unit_test/test_helper/evaluate_jacobian.h"
#include "unit_test/test_helper/random_state.h"

using namespace g2o;

namespace {
SE3Quat randomSE3() {
  const Isometry3 t = internal::randomIsometry3();
  return SE3Quat(t.rotation(), t.translation());
}
}  // namespace

// Zero error, where the adjoints alone are the exact Jacobian. Holds with and
// without G2O_SLOW_BUT_CORRECT_EDGE_SE3_EXPMAP.
TEST(Sba, EdgeSE3ExpmapJacobianZeroError) {
  VertexSE3Expmap v1;
  v1.setId(0);

  VertexSE3Expmap v2;
  v2.setId(1);

  EdgeSE3Expmap e;
  e.setVertex(0, &v1);
  e.setVertex(1, &v2);
  e.setInformation(EdgeSE3Expmap::InformationType::Identity());

  JacobianWorkspace jacobianWorkspace;
  JacobianWorkspace numericJacobianWorkspace;
  numericJacobianWorkspace.updateSize(&e);
  numericJacobianWorkspace.allocate();

  for (int k = 0; k < 1000; ++k) {
    v1.setEstimate(randomSE3());
    v2.setEstimate(randomSE3());
    e.setMeasurement(v2.estimate() * v1.estimate().inverse());

    evaluateJacobian(e, jacobianWorkspace, numericJacobianWorkspace, 1e-5);
  }
}

#ifdef G2O_SLOW_BUT_CORRECT_EDGE_SE3_EXPMAP
// Errors far from zero, which is where the derivative of the log map matters.
TEST(Sba, EdgeSE3ExpmapJacobian) {
  VertexSE3Expmap v1;
  v1.setId(0);

  VertexSE3Expmap v2;
  v2.setId(1);

  EdgeSE3Expmap e;
  e.setVertex(0, &v1);
  e.setVertex(1, &v2);
  e.setInformation(EdgeSE3Expmap::InformationType::Identity());

  JacobianWorkspace jacobianWorkspace;
  JacobianWorkspace numericJacobianWorkspace;
  numericJacobianWorkspace.updateSize(&e);
  numericJacobianWorkspace.allocate();

  for (int k = 0; k < 10000; ++k) {
    v1.setEstimate(randomSE3());
    v2.setEstimate(randomSE3());
    // error = log(v2^-1 C v1) = xi for C = v2 exp(xi) v1^-1; the rotation
    // angle stays below 2.6 rad, clear of the cut of the log at pi
    const Vector6 xi = Vector6::Random() * 1.5;
    e.setMeasurement(v2.estimate() * SE3Quat::exp(xi) *
                     v1.estimate().inverse());

    evaluateJacobian(e, jacobianWorkspace, numericJacobianWorkspace, 1e-5);
  }
}

// Small errors: the small-angle branch, and continuity with the adjoint-only
// Jacobian, which is exact at zero error.
TEST(Sba, EdgeSE3ExpmapJacobianSmallError) {
  VertexSE3Expmap v1;
  v1.setId(0);

  VertexSE3Expmap v2;
  v2.setId(1);

  EdgeSE3Expmap e;
  e.setVertex(0, &v1);
  e.setVertex(1, &v2);
  e.setInformation(EdgeSE3Expmap::InformationType::Identity());

  JacobianWorkspace jacobianWorkspace;
  JacobianWorkspace numericJacobianWorkspace;
  numericJacobianWorkspace.updateSize(&e);
  numericJacobianWorkspace.allocate();

  for (int k = 0; k < 1000; ++k) {
    v1.setEstimate(randomSE3());
    v2.setEstimate(randomSE3());
    const Vector6 xi = Vector6::Random() * std::pow(10., -(k % 5));
    e.setMeasurement(v2.estimate() * SE3Quat::exp(xi) *
                     v1.estimate().inverse());

    evaluateJacobian(e, jacobianWorkspace, numericJacobianWorkspace, 1e-5);
  }
}
#endif  // G2O_SLOW_BUT_CORRECT_EDGE_SE3_EXPMAP
