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

import 'dart:math' as math;

import 'package:ndarray/ndarray.dart';
import 'package:test/test.dart';

void main() {
  group('gesdd SVD & svdValues full matrix coverage', () {
    void verifySvdReal<
      T extends DTypeSpec<
        DTypeTag,
        Object?,
        T,
        DTypeTag,
        T,
        DTypeTag,
        DTypeTag,
        DTypeTag
      >
    >(NDArray<T> a, {required bool fullMatrices, required double tol}) {
      final m = a.shape[a.rank - 2];
      final n = a.shape[a.rank - 1];
      final k = math.min(m, n);
      final res = svd(a, fullMatrices: fullMatrices);
      final sOnly = svdValues(a);
      expect(
        res.u.shape,
        equals([...a.shape.sublist(0, a.rank - 2), m, fullMatrices ? m : k]),
      );
      expect(res.s.shape, equals([...a.shape.sublist(0, a.rank - 2), k]));
      expect(
        res.vh.shape,
        equals([...a.shape.sublist(0, a.rank - 2), fullMatrices ? n : k, n]),
      );
      expect(sOnly.shape, equals(res.s.shape));

      final sList = res.s.toList();
      final sOnlyList = sOnly.toList();
      for (var i = 0; i < sList.length; i++) {
        expect(
          (sList[i] as num).toDouble(),
          closeTo((sOnlyList[i] as num).toDouble(), tol),
        );
      }

      if (a.rank == 2) {
        final uCols = res.u.shape[1];
        final vtRows = res.vh.shape[0];
        final sigma = NDArray<T>.zeros([uCols, vtRows], a.dtype);
        for (var i = 0; i < k; i++) {
          sigma.setCell([i, i], res.s.getCell([i]));
        }
        final recon = matmul(matmul(res.u, sigma), res.vh);
        final aList = a.toList();
        final rList = recon.toList();
        for (var i = 0; i < aList.length; i++) {
          expect(
            (rList[i] as num).toDouble(),
            closeTo((aList[i] as num).toDouble(), tol),
          );
        }
      }
    }

    void verifySvdComplex<
      T extends DTypeSpec<
        DTypeTag,
        Object?,
        R,
        DTypeTag,
        T,
        DTypeTag,
        DTypeTag,
        DTypeTag
      >,
      R extends DTypeTag
    >(NDArray<T> a, {required bool fullMatrices, required double tol}) {
      final m = a.shape[a.rank - 2];
      final n = a.shape[a.rank - 1];
      final k = math.min(m, n);
      final res = svd(a, fullMatrices: fullMatrices);
      final sOnly = svdValues(a);
      expect(
        res.u.shape,
        equals([...a.shape.sublist(0, a.rank - 2), m, fullMatrices ? m : k]),
      );
      expect(res.s.shape, equals([...a.shape.sublist(0, a.rank - 2), k]));
      expect(
        res.vh.shape,
        equals([...a.shape.sublist(0, a.rank - 2), fullMatrices ? n : k, n]),
      );

      final sList = res.s.toList();
      final sOnlyList = sOnly.toList();
      for (var i = 0; i < sList.length; i++) {
        expect(
          (sList[i] as num).toDouble(),
          closeTo((sOnlyList[i] as num).toDouble(), tol),
        );
      }

      if (a.rank == 2) {
        final uCols = res.u.shape[1];
        final vtRows = res.vh.shape[0];
        final sigma = NDArray<T>.zeros([uCols, vtRows], a.dtype);
        for (var i = 0; i < k; i++) {
          sigma.setCell([
            i,
            i,
          ], Complex((res.s.getCell([i]) as num).toDouble(), 0.0));
        }
        final recon = matmul(matmul(res.u, sigma), res.vh);
        final aList = a.toList();
        final rList = recon.toList();
        for (var i = 0; i < aList.length; i++) {
          final expected = aList[i] as Complex;
          final actual = rList[i] as Complex;
          expect(actual.real, closeTo(expected.real, tol));
          expect(actual.imag, closeTo(expected.imag, tol));
        }
      }
    }

    test(
      'tall, square, wide, and batched matrices across f64/f32/c128/c64',
      () {
        NDArray.scope(() {
          final shapes = [
            [5, 3],
            [4, 4],
            [3, 5],
            [2, 3, 5],
            [2, 5, 3],
          ];
          for (final shape in shapes) {
            final total = shape.reduce((a, b) => a * b);
            final vals = List<double>.generate(
              total,
              (i) => ((i * 7 + 3) % 13 - 6) / 3.0,
            );
            final f64 = NDArray.fromList(vals, shape, DType.float64);
            final f32 = NDArray.fromList(vals, shape, DType.float32);
            final cVals = List<Complex>.generate(
              total,
              (i) => Complex(
                ((i * 5 + 1) % 11 - 5) / 2.0,
                ((i * 3 + 2) % 7 - 3) / 2.0,
              ),
            );
            final c128 = NDArray.fromList(cVals, shape, DType.complex128);
            final c64 = NDArray.fromList(cVals, shape, DType.complex64);

            for (final full in [true, false]) {
              verifySvdReal(f64, fullMatrices: full, tol: 1e-10);
              verifySvdReal(f32, fullMatrices: full, tol: 1e-4);
              verifySvdComplex(c128, fullMatrices: full, tol: 1e-10);
              verifySvdComplex(c64, fullMatrices: full, tol: 1e-4);
            }
          }
        });
      },
    );

    test('svd direct contiguous out slice view with non-zero offset', () {
      NDArray.scope(() {
        final a = NDArray.fromList(
          [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
          [2, 3],
          DType.float64,
        );
        final uBacking = NDArray<Float64>.zeros([2, 2, 2], DType.float64);
        final sBacking = NDArray<Float64>.zeros([2, 2], DType.float64);
        final vhBacking = NDArray<Float64>.zeros([2, 2, 3], DType.float64);
        final outU = uBacking[1];
        final outS = sBacking[1];
        final outVh = vhBacking[1];

        svd(a, fullMatrices: false, out: (u: outU, s: outS, vh: outVh));

        // First slice in backing buffers must remain untouched zeros.
        expect(uBacking[0].toList(), everyElement(0.0));
        expect(sBacking[0].toList(), everyElement(0.0));
        expect(vhBacking[0].toList(), everyElement(0.0));

        final sigma = NDArray<Float64>.zeros([2, 2], DType.float64);
        sigma.setCell([0, 0], outS.getCell([0]));
        sigma.setCell([1, 1], outS.getCell([1]));
        final recon = matmul(matmul(outU, sigma), outVh);
        for (var i = 0; i < 6; i++) {
          expect(recon.toList()[i], closeTo(a.toList()[i], 1e-10));
        }
      });
    });
  });
}
