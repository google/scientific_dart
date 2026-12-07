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

import 'package:ndarray/ndarray.dart';
import 'package:test/test.dart';

void main() {
  group('Highway SIMD contiguous binary arithmetic edge cases', () {
    test(
      'sizes across SIMD lane/unroll tails, in-place, and partial overlap',
      () {
        NDArray.scope(() {
          for (final size in [
            0,
            1,
            2,
            3,
            4,
            7,
            8,
            15,
            16,
            17,
            31,
            32,
            33,
            129,
          ]) {
            final aVals = List<double>.generate(size, (i) => (i + 1) * 1.5);
            final bVals = List<double>.generate(size, (i) => (i + 2) * 0.5);
            final a = NDArray.fromList(aVals, [size], DType.float64);
            final b = NDArray.fromList(bVals, [size], DType.float64);

            final added = add(a, b);
            final subbed = subtract(a, b);
            final mulled = multiply(a, b);
            final divved = divide(a, b);

            for (var i = 0; i < size; i++) {
              expect(added.getCell([i]), closeTo(aVals[i] + bVals[i], 1e-12));
              expect(subbed.getCell([i]), closeTo(aVals[i] - bVals[i], 1e-12));
              expect(mulled.getCell([i]), closeTo(aVals[i] * bVals[i], 1e-12));
              expect(divved.getCell([i]), closeTo(aVals[i] / bVals[i], 1e-12));
            }

            // In-place out == a
            final aCopy = a.copy();
            add(aCopy, b, out: aCopy);
            for (var i = 0; i < size; i++) {
              expect(aCopy.getCell([i]), closeTo(aVals[i] + bVals[i], 1e-12));
            }

            // Float32
            final af = NDArray.fromList(aVals, [size], DType.float32);
            final bf = NDArray.fromList(bVals, [size], DType.float32);
            final addf = add(af, bf);
            final mulf = multiply(af, bf);
            for (var i = 0; i < size; i++) {
              expect(addf.getCell([i]), closeTo(aVals[i] + bVals[i], 1e-5));
              expect(mulf.getCell([i]), closeTo(aVals[i] * bVals[i], 1e-4));
            }

            // Integer wraparound across int64, int32, int16, uint8
            if (size > 0) {
              final i64a = NDArray.fromList(
                List<int>.generate(
                  size,
                  (i) => i == 0 ? 0x7FFFFFFFFFFFFFFF : i,
                ),
                [size],
                DType.int64,
              );
              final i64b = NDArray.fromList(List<int>.filled(size, 1), [
                size,
              ], DType.int64);
              final i64Sum = add(i64a, i64b);
              expect(i64Sum.getCell([0]), equals(-0x8000000000000000));
              for (var i = 1; i < size; i++) {
                expect(i64Sum.getCell([i]), equals(i + 1));
              }

              final i32a = NDArray.fromList(
                List<int>.generate(size, (i) => i == 0 ? 0x7FFFFFFF : i),
                [size],
                DType.int32,
              );
              final i32b = NDArray.fromList(List<int>.filled(size, 1), [
                size,
              ], DType.int32);
              final i32Sum = add(i32a, i32b);
              final i32Diff = subtract(i32a, i32b);
              final i32Prod = multiply(i32a, i32b);
              expect(i32Sum.getCell([0]), equals(-0x80000000));
              expect(i32Diff.getCell([0]), equals(0x7FFFFFFE));
              expect(i32Prod.getCell([0]), equals(0x7FFFFFFF));
              for (var i = 1; i < size; i++) {
                expect(i32Sum.getCell([i]), equals(i + 1));
                expect(i32Diff.getCell([i]), equals(i - 1));
                expect(i32Prod.getCell([i]), equals(i));
              }

              final i16a = NDArray.fromList(
                List<int>.generate(size, (i) => i == 0 ? 32767 : i % 100),
                [size],
                DType.int16,
              );
              final i16b = NDArray.fromList(List<int>.filled(size, 1), [
                size,
              ], DType.int16);
              final i16Sum = add(i16a, i16b);
              expect(i16Sum.getCell([0]), equals(-32768));

              final u8a = NDArray.fromList(
                List<int>.generate(size, (i) => i == 0 ? 255 : i % 200),
                [size],
                DType.uint8,
              );
              final u8b = NDArray.fromList(List<int>.filled(size, 1), [
                size,
              ], DType.uint8);
              final u8Sum = add(u8a, u8b);
              expect(u8Sum.getCell([0]), equals(0));
            }
          }

          // Alignment peeling across all starting offsets mod 32 bytes
          final aBack = NDArray.fromList(
            List<double>.generate(80, (i) => i * 1.25 + 0.5),
            [80],
            DType.float64,
          );
          final bBack = NDArray.fromList(
            List<double>.generate(80, (i) => i * 0.75 + 2.0),
            [80],
            DType.float64,
          );
          final outBack = NDArray<Float64>.zeros([80], DType.float64);
          for (var offset = 0; offset < 8; offset++) {
            const length = 67;
            final aView = aBack.slice([
              Slice(start: offset, stop: offset + length),
            ]);
            final bView = bBack.slice([
              Slice(start: offset, stop: offset + length),
            ]);
            final outView = outBack.slice([
              Slice(start: offset, stop: offset + length),
            ]);
            add(aView, bView, out: outView);
            for (var i = 0; i < length; i++) {
              final sourceIndex = offset + i;
              expect(
                outView.getCell([i]),
                closeTo(
                  (sourceIndex * 1.25 + 0.5) + (sourceIndex * 0.75 + 2.0),
                  1e-12,
                ),
              );
            }
          }

          // Partial overlap via contiguous slice views
          final buf = NDArray.fromList(
            List<double>.generate(40, (i) => i.toDouble()),
            [40],
            DType.float64,
          );
          final srcA = buf.slice([const Slice(start: 0, stop: 35)]);
          final srcB = NDArray<Float64>.ones([35], DType.float64);
          final dstOverlap = buf.slice([const Slice(start: 5, stop: 40)]);
          add(srcA, srcB, out: dstOverlap);
          for (var i = 0; i < 35; i++) {
            expect(dstOverlap.getCell([i]), closeTo(i + 1.0, 1e-12));
          }
        });
      },
    );
  });
}
