// g2o - General Graph Optimization
// Copyright (C) 2011 H. Strasdat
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

#include "edge_se3_expmap.h"

#include <cmath>

#include "g2o/config.h"
#include "g2o/types/slam3d/se3_ops.h"

namespace g2o {

EdgeSE3Expmap::EdgeSE3Expmap()
    : BaseBinaryEdge<6, SE3Quat, VertexSE3Expmap, VertexSE3Expmap>() {}

bool EdgeSE3Expmap::read(std::istream& is) {
  Vector7 meas;
  if (!internal::readVector(is, meas)) return false;
  setMeasurement(SE3Quat(meas).inverse());
  return readInformationMatrix(is);
}

bool EdgeSE3Expmap::write(std::ostream& os) const {
  if (!internal::writeVector(os, measurement().inverse().toVector()))
    return false;
  return writeInformationMatrix(os);
}

void EdgeSE3Expmap::computeError() {
  const VertexSE3Expmap* v1 = static_cast<const VertexSE3Expmap*>(_vertices[0]);
  const VertexSE3Expmap* v2 = static_cast<const VertexSE3Expmap*>(_vertices[1]);

  SE3Quat C(_measurement);
  SE3Quat error_ = v2->estimate().inverse() * C * v1->estimate();
  _error = error_.log();
}

#ifdef G2O_SLOW_BUT_CORRECT_EDGE_SE3_EXPMAP
namespace {

using Matrix6 = Eigen::Matrix<double, 6, 6, Eigen::ColMajor>;

/**
 * Inverse of the left Jacobian of the SE(3) exponential map,
 *   log(exp(d) exp(xi)) = xi + Jl^{-1}(xi) d + O(|d|^2),
 * for xi = (omega, upsilon), the ordering of SE3Quat::log().
 *
 * Jl^{-1}(xi) = f(ad(xi)) with f(x) = x / (exp(x) - 1). ad(xi) has the minimal
 * polynomial x (x^2 + theta^2)^2, theta = |omega|, so f(ad) is the polynomial
 *   I - ad/2 + (h + h' theta^2) ad^2 + h' ad^4,
 * where h(y) = ((x/2) coth(x/2) - 1) / x^2 at y = x^2 = -theta^2 and h' is its
 * derivative in y (the root +-i theta is double).
 */
Matrix6 leftJacobianInverse(const Vector6& xi) {
  const Vector3 omega = xi.head<3>();
  const Vector3 upsilon = xi.tail<3>();
  const Matrix3 Omega = skew(omega);

  Matrix6 ad = Matrix6::Zero();
  ad.block<3, 3>(0, 0) = Omega;
  ad.block<3, 3>(3, 0) = skew(upsilon);
  ad.block<3, 3>(3, 3) = Omega;

  const double theta2 = omega.squaredNorm();
  double h, dh;
  if (theta2 < 2.5e-3) {
    h = 1. / 12. +
        theta2 * (1. / 720. + theta2 * (1. / 30240. + theta2 / 1209600.));
    dh = -1. / 720. - theta2 * (1. / 15120. + theta2 / 403200.);
  } else {
    const double theta = std::sqrt(theta2);
    const double half = 0.5 * theta;
    const double c = half / std::tan(half);
    const double s = std::sin(half);
    h = (1. - c) / theta2;
    // dc/dtheta and dh/dtheta; dh/dy = -(dh/dtheta) / (2 theta)
    const double dc = 0.5 / std::tan(half) - theta / (4. * s * s);
    const double dhTheta = -dc / theta2 - 2. * (1. - c) / (theta2 * theta);
    dh = -dhTheta / (2. * theta);
  }

  const Matrix6 ad2 = ad * ad;
  return Matrix6::Identity() - 0.5 * ad + (h + dh * theta2) * ad2 +
         dh * (ad2 * ad2);
}

}  // namespace
#endif

void EdgeSE3Expmap::linearizeOplus() {
  VertexSE3Expmap* vi = static_cast<VertexSE3Expmap*>(_vertices[0]);
  SE3Quat Ti(vi->estimate());

  VertexSE3Expmap* vj = static_cast<VertexSE3Expmap*>(_vertices[1]);
  SE3Quat Tj(vj->estimate());

  const SE3Quat& Tij = _measurement;
  SE3Quat invTij = Tij.inverse();

  SE3Quat invTj_Tij = Tj.inverse() * Tij;
  SE3Quat infTi_invTij = Ti.inverse() * invTij;

  // The error is log(E), E = Tj^-1 Tij Ti. Perturbing Ti -> exp(d) Ti gives
  // E exp(Ad(Ti^-1) d) = exp(Ad(Tj^-1 Tij) d) E, and Tj -> exp(d) Tj gives
  // E exp(-Ad(Ti^-1 Tij^-1) d). The adjoints alone are the derivative of the
  // error only where it is zero; the derivative of the log supplies the rest:
  // Jl^-1(e) for a factor on the left of E, Jr^-1(e) = Jl^-1(-e) on the right.
  // G2O_SLOW_BUT_CORRECT_EDGE_SE3_EXPMAP selects the exact form; without it
  // the adjoints alone are returned, as before.
#ifdef G2O_SLOW_BUT_CORRECT_EDGE_SE3_EXPMAP
  const Vector6 err = (invTj_Tij * Ti).log();

  _jacobianOplusXi = leftJacobianInverse(err) * invTj_Tij.adj();
  _jacobianOplusXj = -leftJacobianInverse(-err) * infTi_invTij.adj();
#else
  _jacobianOplusXi = invTj_Tij.adj();
  _jacobianOplusXj = -infTi_invTij.adj();
#endif
}

}  // namespace g2o
