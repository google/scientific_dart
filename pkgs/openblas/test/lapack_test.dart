// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

import 'dart:ffi';
import 'package:ffi/ffi.dart';
import 'package:openblas/openblas.dart';
import 'package:test/test.dart';

const int lapackRowMajor = 101;

void main() {
  test('LAPACKE_dgetrf and LAPACKE_dgetri', () {
    final a = calloc<Double>(4);
    final ipiv = calloc<lapack_int>(2);

    // Matrix A = [[1.0, 2.0], [3.0, 4.0]] in row major
    a[0] = 1.0;
    a[1] = 2.0;
    a[2] = 3.0;
    a[3] = 4.0;

    // LU factorization
    final info1 = LAPACKE_dgetrf(lapackRowMajor, 2, 2, a, 2, ipiv);
    expect(info1, 0);

    // Matrix inversion
    final info2 = LAPACKE_dgetri(lapackRowMajor, 2, a, 2, ipiv);
    expect(info2, 0);

    // Expected inverse: [[-2.0, 1.0], [1.5, -0.5]]
    expect(a[0], closeTo(-2.0, 1e-5));
    expect(a[1], closeTo(1.0, 1e-5));
    expect(a[2], closeTo(1.5, 1e-5));
    expect(a[3], closeTo(-0.5, 1e-5));

    calloc.free(a);
    calloc.free(ipiv);
  });

  group('LAPACKE solvers, factorizations, and info return codes', () {
    test('LAPACKE_dgesv linear solve and dgetrf/dgetri LU inversion', () {
      final a = calloc<Double>(4);
      final b = calloc<Double>(2);
      final ipiv = calloc<lapack_int>(2);
      try {
        // Solve [[3, 1], [1, 2]] * x = [9, 8] -> x = [2, 3]
        a[0] = 3.0;
        a[1] = 1.0;
        a[2] = 1.0;
        a[3] = 2.0;
        b[0] = 9.0;
        b[1] = 8.0;
        final info = LAPACKE_dgesv(lapackRowMajor, 2, 1, a, 2, ipiv, b, 1);
        expect(info, equals(0));
        expect(b[0], closeTo(2.0, 1e-12));
        expect(b[1], closeTo(3.0, 1e-12));

        // Reset A and invert via dgetrf + dgetri: inv([[3, 1], [1, 2]]) = 1/5 * [[2, -1], [-1, 3]]
        a[0] = 3.0;
        a[1] = 1.0;
        a[2] = 1.0;
        a[3] = 2.0;
        expect(LAPACKE_dgetrf(lapackRowMajor, 2, 2, a, 2, ipiv), equals(0));
        expect(LAPACKE_dgetri(lapackRowMajor, 2, a, 2, ipiv), equals(0));
        expect(a[0], closeTo(0.4, 1e-12));
        expect(a[1], closeTo(-0.2, 1e-12));
        expect(a[2], closeTo(-0.2, 1e-12));
        expect(a[3], closeTo(0.6, 1e-12));
      } finally {
        calloc.free(a);
        calloc.free(b);
        calloc.free(ipiv);
      }
    });

    test(
      'LAPACKE_dpotrf Cholesky, LAPACKE_dsyevd eigenvalues, and getrf pointers',
      () {
        // Cholesky of [[4, 2], [2, 5]] -> L = [[2, 0], [1, 2]]
        final a = calloc<Double>(4);
        final w = calloc<Double>(2);
        try {
          a[0] = 4.0;
          a[1] = 2.0;
          a[2] = 2.0;
          a[3] = 5.0;
          final infoChol = LAPACKE_dpotrf(
            lapackRowMajor,
            76 /* 'L' */,
            2,
            a,
            2,
          );
          expect(infoChol, equals(0));
          expect(a[0], closeTo(2.0, 1e-12));
          expect(a[2], closeTo(1.0, 1e-12));
          expect(a[3], closeTo(2.0, 1e-12));

          // Symmetric eigenvalues of [[2, 1], [1, 2]] -> [1.0, 3.0]
          a[0] = 2.0;
          a[1] = 1.0;
          a[2] = 1.0;
          a[3] = 2.0;
          final infoEig = LAPACKE_dsyevd(
            lapackRowMajor,
            86 /* 'V' */,
            85 /* 'U' */,
            2,
            a,
            2,
            w,
          );
          expect(infoEig, equals(0));
          expect(w[0], closeTo(1.0, 1e-12));
          expect(w[1], closeTo(3.0, 1e-12));

          // Extension function pointers are non-null
          expect(get_dgetrf_ptr().address, isNot(0));
          expect(get_sgetrf_ptr().address, isNot(0));
          expect(get_zgetrf_ptr().address, isNot(0));
          expect(get_cgetrf_ptr().address, isNot(0));
        } finally {
          calloc.free(a);
          calloc.free(w);
        }
      },
    );

    test('Singular matrix in LAPACKE_dgetrf returns info > 0', () {
      final singular = calloc<Double>(4);
      final ipiv = calloc<lapack_int>(2);
      try {
        // Row 1 is 2 * Row 0 -> U[1,1] == 0, so info == 2
        singular[0] = 1.0;
        singular[1] = 2.0;
        singular[2] = 2.0;
        singular[3] = 4.0;
        final info = LAPACKE_dgetrf(lapackRowMajor, 2, 2, singular, 2, ipiv);
        expect(info, greaterThan(0));
      } finally {
        calloc.free(singular);
        calloc.free(ipiv);
      }
    });

    test('Non-positive-definite matrix in LAPACKE_dpotrf returns info > 0', () {
      final nonSpd = calloc<Double>(4);
      try {
        nonSpd[0] = 1.0;
        nonSpd[1] = 5.0;
        nonSpd[2] = 5.0;
        nonSpd[3] = 1.0;
        final info = LAPACKE_dpotrf(lapackRowMajor, 76 /* 'L' */, 2, nonSpd, 2);
        expect(info, greaterThan(0));
      } finally {
        calloc.free(nonSpd);
      }
    });

    test('LAPACKE_dgesdd/sgesdd/zgesdd/cgesdd divide-and-conquer SVD', () {
      const lapackColMajor = 102;
      // Real f64 2x2: [[3, 0], [0, -4]] -> singular values [4.0, 3.0]
      final aD = calloc<Double>(4);
      final sD = calloc<Double>(2);
      final uD = calloc<Double>(4);
      final vtD = calloc<Double>(4);
      // Real f32 2x3 (row-major) via col-major 3x2 transpose trick
      final aF = calloc<Float>(6);
      final sF = calloc<Float>(2);
      final uF = calloc<Float>(4);
      final vtF = calloc<Float>(6);
      // Complex128 2x2 diagonal: [[3+4i, 0], [0, 5i]] -> singular values [5.0, 5.0]
      final aZ = calloc<Double>(8);
      final sZ = calloc<Double>(2);
      final uZ = calloc<Double>(8);
      final vtZ = calloc<Double>(8);
      // Complex64 2x2 diagonal: [[0, 6i], [8, 0]] -> singular values [8.0, 6.0]
      final aC = calloc<Float>(8);
      final sC = calloc<Float>(2);
      final uC = calloc<Float>(8);
      final vtC = calloc<Float>(8);
      try {
        aD[0] = 3.0;
        aD[1] = 0.0;
        aD[2] = 0.0;
        aD[3] = -4.0;
        expect(
          LAPACKE_dgesdd(
            lapackColMajor,
            83 /* 'S' */,
            2,
            2,
            aD,
            2,
            sD,
            vtD,
            2,
            uD,
            2,
          ),
          equals(0),
        );
        expect(sD[0], closeTo(4.0, 1e-12));
        expect(sD[1], closeTo(3.0, 1e-12));

        // 2x3 row-major [[3, 0, 0], [0, 4, 0]] -> col-major 3x2
        aF[0] = 3.0;
        aF[4] = 4.0;
        expect(
          LAPACKE_sgesdd(
            lapackColMajor,
            83 /* 'S' */,
            3,
            2,
            aF,
            3,
            sF,
            vtF,
            3,
            uF,
            2,
          ),
          equals(0),
        );
        expect(sF[0], closeTo(4.0, 1e-5));
        expect(sF[1], closeTo(3.0, 1e-5));

        aZ[0] = 3.0;
        aZ[1] = 4.0;
        aZ[6] = 0.0;
        aZ[7] = 5.0;
        expect(
          LAPACKE_zgesdd(
            lapackRowMajor,
            65 /* 'A' */,
            2,
            2,
            aZ,
            2,
            sZ,
            uZ,
            2,
            vtZ,
            2,
          ),
          equals(0),
        );
        expect(sZ[0], closeTo(5.0, 1e-12));
        expect(sZ[1], closeTo(5.0, 1e-12));

        aC[2] = 0.0;
        aC[3] = 6.0;
        aC[4] = 8.0;
        aC[5] = 0.0;
        expect(
          LAPACKE_cgesdd(
            lapackRowMajor,
            78 /* 'N' */,
            2,
            2,
            aC,
            2,
            sC,
            nullptr,
            1,
            nullptr,
            1,
          ),
          equals(0),
        );
        expect(sC[0], closeTo(8.0, 1e-5));
        expect(sC[1], closeTo(6.0, 1e-5));
      } finally {
        calloc.free(aD);
        calloc.free(sD);
        calloc.free(uD);
        calloc.free(vtD);
        calloc.free(aF);
        calloc.free(sF);
        calloc.free(uF);
        calloc.free(vtF);
        calloc.free(aZ);
        calloc.free(sZ);
        calloc.free(uZ);
        calloc.free(vtZ);
        calloc.free(aC);
        calloc.free(sC);
        calloc.free(uC);
        calloc.free(vtC);
      }
    });
  });
}
