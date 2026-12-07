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

import 'dart:io';

import 'package:test/test.dart';

void main() {
  // Run in an isolated child process so we test a genuinely fresh process
  // before any NDArray is allocated and avoid racing OpenBLAS's process-wide
  // thread count with other test files running in parallel isolates.
  test(
    'setNumThreads before first NDArray allocation is not overwritten back to 1',
    () async {
      final inRoot = Directory('pkgs/ndarray').existsSync();
      final workingDir = inRoot ? 'pkgs/ndarray' : '.';
      var dir = Directory.current.absolute;
      String? packageConfigPath;
      while (true) {
        final candidate = File('${dir.path}/.dart_tool/package_config.json');
        if (candidate.existsSync()) {
          packageConfigPath = candidate.path;
          break;
        }
        final parent = dir.parent;
        if (parent.path == dir.path) {
          throw StateError('Could not locate .dart_tool/package_config.json');
        }
        dir = parent;
      }

      final tempDir = Directory.systemTemp.createTempSync(
        'ndarray_openblas_threads_',
      );
      try {
        final script = File('${tempDir.path}/check_threads.dart');
        script.writeAsStringSync('''
import 'dart:io';
import 'dart:math' as math;

import 'package:ndarray/ndarray.dart';
import 'package:openblas/openblas.dart' show openblas_get_num_threads;

void main() {
  final target = math.min(4, math.max(1, Platform.numberOfProcessors));
  setNumThreads(target);
  final beforeAlloc = openblas_get_num_threads();
  NDArray.scope(() {
    final a = NDArray<Float64>.ones([4, 4], DType.float64);
    final b = matmul(a, a);
    final afterAlloc = openblas_get_num_threads();
    print('target=\$target');
    print('before=\$beforeAlloc');
    print('after=\$afterAlloc');
    print('cell=\${b.getCell([0, 0])}');
  });
}
''');
        final result = await Process.run(Platform.resolvedExecutable, [
          '--packages=$packageConfigPath',
          script.absolute.path,
        ], workingDirectory: workingDir);
        expect(result.exitCode, equals(0), reason: '${result.stderr}');
        final lines = (result.stdout as String)
            .split('\n')
            .map((l) => l.trim())
            .where((l) => l.contains('='))
            .fold<Map<String, String>>({}, (map, line) {
              final equalsIndex = line.indexOf('=');
              map[line.substring(0, equalsIndex)] = line.substring(
                equalsIndex + 1,
              );
              return map;
            });
        final before = int.parse(lines['before']!);
        final after = int.parse(lines['after']!);
        expect(
          after,
          equals(before),
          reason:
              'First NDArray allocation must not overwrite an explicit '
              'setNumThreads() call back to 1 (stdout=${result.stdout}).',
        );
        if (Platform.numberOfProcessors >= 2) {
          expect(after, greaterThanOrEqualTo(2));
        }
        expect(double.parse(lines['cell']!), closeTo(4.0, 1e-12));
      } finally {
        if (tempDir.existsSync()) {
          tempDir.deleteSync(recursive: true);
        }
      }
    },
    skip: const bool.fromEnvironment('dart.tool.dart2wasm')
        ? 'Process.run and OpenBLAS threading are not supported on Wasm'
        : false,
  );
}
