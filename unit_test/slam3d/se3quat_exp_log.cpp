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

#include "g2o/types/slam3d/se3quat.h"
#include "gtest/gtest.h"

using namespace g2o;

namespace {

using Matrix3l = Eigen::Matrix<long double, 3, 3>;
using Vector3l = Eigen::Matrix<long double, 3, 1>;

// The pose exp(xi), xi = (omega, upsilon), evaluated in long double.
void referenceExp(const Vector6& xi, Quaternion& q, Vector3& t) {
  const Vector3l w = xi.head<3>().cast<long double>();
  const Vector3l u = xi.tail<3>().cast<long double>();
  const long double th = w.norm();
  const long double th2 = th * th;
  long double a;  // sin(th / 2) / th
  long double c;  // (th - sin th) / th^3
  if (th < 0.1L) {
    a = 0.5L *
        (1 - th2 / 24 * (1 - th2 / 80 * (1 - th2 / 168 * (1 - th2 / 288))));
    c = 1.0L / 6 *
        (1 - th2 / 20 *
                 (1 - th2 / 42 *
                          (1 - th2 / 72 * (1 - th2 / 110 * (1 - th2 / 156)))));
  } else {
    a = sinl(th / 2) / th;
    c = (th - sinl(th)) / (th2 * th);
  }
  const long double b = 2 * a * a;
  Matrix3l W;
  W << 0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0;
  const Vector3l tl = u + b * (W * u) + c * (W * (W * u));
  const long double qw = th < 0.1L ? sqrtl(1 - a * a * th2) : cosl(th / 2);
  q = Quaternion(double(qw), double(a * w[0]), double(a * w[1]),
                 double(a * w[2]));
  t = tl.cast<double>();
}

// rotation angles from far below the series threshold to just short of pi
const double kAngles[] = {
    0.,    1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 4.4e-3, 4.6e-3, 1e-2,    0.049,
    0.051, 0.1,  1.,   2.,   3.,   3.1,  3.14,   3.1415, 3.14159, 3.1415926};

Vector6 tangent(double theta, int k) {
  // deterministic, well spread directions
  Vector3 axis(std::sin(1.3 * k + 0.2), std::cos(2.1 * k),
               std::sin(0.7 * k) + 0.3);
  axis.normalize();
  Vector6 xi;
  xi.head<3>() = theta * axis;
  xi.tail<3>() = Vector3(std::cos(0.9 * k), 2 * std::sin(1.7 * k + 1),
                         0.5 - std::cos(3.1 * k));
  return xi;
}

}  // namespace

TEST(SE3Quat, LogMatchesReference) {
  for (double theta : kAngles) {
    for (int k = 0; k < 200; ++k) {
      const Vector6 xi = tangent(theta, k);
      Quaternion q;
      Vector3 t;
      referenceExp(xi, q, t);
      SE3Quat T;
      T.setRotation(q);
      T.setTranslation(t);
      const Vector6 l = T.log();
      // relative to each part's own size: the rotation is the small one
      EXPECT_LE((l.head<3>() - xi.head<3>()).norm(), 1e-14 * theta)
          << "theta " << theta;
      EXPECT_LE((l.tail<3>() - xi.tail<3>()).norm(),
                1e-14 * xi.tail<3>().norm())
          << "theta " << theta;
    }
  }
}

TEST(SE3Quat, LogOfEitherQuaternionSign) {
  const Vector6 xi = tangent(2.5, 3);
  SE3Quat T = SE3Quat::exp(xi);
  Quaternion q = T.rotation();
  q.coeffs() *= -1;
  SE3Quat Tneg;
  Tneg.setRotation(q);
  Tneg.setTranslation(T.translation());
  EXPECT_LE((Tneg.log() - xi).norm(), 1e-14 * xi.norm());
}

TEST(SE3Quat, ExpMatchesReference) {
  for (double theta : kAngles) {
    for (int k = 0; k < 200; ++k) {
      const Vector6 xi = tangent(theta, k);
      Quaternion q;
      Vector3 t;
      referenceExp(xi, q, t);
      const SE3Quat T = SE3Quat::exp(xi);
      EXPECT_LE((T.rotation().coeffs() - q.coeffs()).norm(), 1e-14)
          << "theta " << theta;
      EXPECT_LE((T.translation() - t).norm(), 1e-14 * xi.tail<3>().norm())
          << "theta " << theta;
    }
  }
}
