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

// Scaffolds a standalone Flutter smoke-test application outside the pure-Dart
// workspace (`pubspec.yaml`), builds Android APK / iOS app bundles, verifies
// packaged native binary hygiene (Android 16 KB ELF alignment, static C++ STL,
// SONAME/DT_NEEDED; iOS Mach-O LC_BUILD_VERSION, @rpath, no Accelerate
// re-export), and runs end-to-end runtime integration tests on an Android
// emulator or iOS Simulator.

import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:args/args.dart';
import 'package:code_assets/code_assets.dart';

import 'check_native_symbols.dart' as symbol_checker;

const _platforms = ['android', 'ios'];
const _actions = ['scaffold', 'host-test', 'build', 'integration', 'all'];
const _expectedLibraries = [
  'ndarray',
  'openblas',
  'openblas_extensions',
  'pocketfft',
];

Future<void> main(List<String> args) async {
  final parser = ArgParser()
    ..addOption(
      'platform',
      abbr: 'p',
      allowed: _platforms,
      help: 'Target mobile platform (`android` or `ios`, required).',
    )
    ..addOption(
      'action',
      abbr: 'a',
      allowed: _actions,
      defaultsTo: 'all',
      help:
          'Verification stage to run (`scaffold`, `host-test`, `build`, `integration`, or `all`).',
    )
    ..addOption(
      'app-dir',
      defaultsTo: '.dart_tool/mobile_smoke',
      help: 'Directory where the temporary Flutter smoke app is scaffolded.',
    )
    ..addOption(
      'target-platform',
      defaultsTo: 'android-arm64,android-x64',
      help:
          'Comma-separated Flutter `--target-platform` values for Android APK builds.',
    )
    ..addOption(
      'device-id',
      abbr: 'd',
      help:
          'Optional Flutter device ID for `integration` (auto-detected if omitted).',
    )
    ..addOption(
      'local-artifacts-dir',
      help:
          'Optional directory of prebuilt native libraries (`buildMode: local`); defaults to `buildMode: source`.',
    )
    ..addOption(
      'flutter-bin',
      defaultsTo: 'flutter',
      help: 'Path or command name for the `flutter` CLI executable.',
    )
    ..addFlag(
      'expect-16kb-pages',
      defaultsTo: false,
      help:
          'Assert inside the Android integration test that the OS kernel page size is 16384 B.',
    )
    ..addFlag(
      'help',
      abbr: 'h',
      negatable: false,
      help: 'Show usage information.',
    );

  final ArgResults parsed;
  try {
    parsed = parser.parse(args);
  } on FormatException catch (e) {
    stderr.writeln('Error: ${e.message}\n\n${parser.usage}');
    exitCode = 2;
    return;
  }

  if (parsed.flag('help')) {
    stdout.writeln('Usage: dart tool/verify_mobile_flutter.dart [options]\n');
    stdout.writeln(parser.usage);
    return;
  }

  final platform = parsed.option('platform');
  if (platform == null) {
    stderr.writeln('Error: `--platform` (`android` or `ios`) is required.\n');
    stderr.writeln(parser.usage);
    exitCode = 2;
    return;
  }

  final action = parsed.option('action')!;
  final workspaceRoot = Directory.current.absolute;
  if (!File('${workspaceRoot.path}/pkgs/ndarray/pubspec.yaml').existsSync()) {
    stderr.writeln(
      'Error: Must be run from the scientific_dart repository root '
      '(missing pkgs/ndarray/pubspec.yaml in ${workspaceRoot.path}).',
    );
    exitCode = 2;
    return;
  }

  final appDir = Directory.fromUri(
    workspaceRoot.uri.resolve('${parsed.option('app-dir')!}/'),
  );
  final rawLocalDir = parsed.option('local-artifacts-dir');
  final Directory? localArtifactsDir = rawLocalDir == null
      ? null
      : Directory.fromUri(workspaceRoot.uri.resolve('$rawLocalDir/')).absolute;
  final flutterBin = parsed.option('flutter-bin')!;
  final targetPlatforms = parsed
      .option('target-platform')!
      .split(',')
      .map((s) => s.trim())
      .where((s) => s.isNotEmpty)
      .toList();
  final deviceId = parsed.option('device-id');
  final expect16KbPages = parsed.flag('expect-16kb-pages');

  try {
    await _scaffoldSmokeApp(
      workspaceRoot: workspaceRoot,
      appDir: appDir,
      flutterBin: flutterBin,
      localArtifactsDir: localArtifactsDir,
    );

    if (action == 'scaffold') {
      return;
    }

    if (action == 'host-test') {
      await _runHostSmokeTest(appDir: appDir, flutterBin: flutterBin);
      return;
    }

    if (action == 'build' || action == 'all') {
      if (platform == 'android') {
        await _buildAndVerifyAndroidApk(
          appDir: appDir,
          flutterBin: flutterBin,
          targetPlatforms: targetPlatforms,
        );
      } else {
        await _buildAndVerifyIosBundles(appDir: appDir, flutterBin: flutterBin);
      }
    }

    if (action == 'integration' || action == 'all') {
      if (platform == 'android') {
        await _runAndroidIntegrationTest(
          appDir: appDir,
          flutterBin: flutterBin,
          explicitDeviceId: deviceId,
          expect16KbPages: expect16KbPages,
        );
      } else {
        await _runIosIntegrationTest(
          appDir: appDir,
          flutterBin: flutterBin,
          explicitDeviceId: deviceId,
        );
      }
    }
  } catch (e, st) {
    stderr.writeln('[FAIL] Mobile Flutter verification failed: $e\n$st');
    exitCode = 1;
  }
}

Future<void> _scaffoldSmokeApp({
  required Directory workspaceRoot,
  required Directory appDir,
  required String flutterBin,
  required Directory? localArtifactsDir,
}) async {
  final androidGradleKts = File('${appDir.path}/android/app/build.gradle.kts');
  final androidGradleGroovy = File('${appDir.path}/android/app/build.gradle');
  final iosPbxproj = File(
    '${appDir.path}/ios/Runner.xcodeproj/project.pbxproj',
  );

  if (!androidGradleKts.existsSync() &&
      !androidGradleGroovy.existsSync() &&
      !iosPbxproj.existsSync()) {
    stdout.writeln(
      '=== Scaffolding Flutter mobile smoke app in ${appDir.path} ===',
    );
    await appDir.parent.create(recursive: true);
    await _runStreaming(flutterBin, [
      'create',
      '--platforms=android,ios',
      '--org',
      'com.google.scientificdart',
      '--project-name',
      'ndarray_mobile_smoke',
      appDir.path,
    ], workingDirectory: workspaceRoot.path);
  }

  _patchAndroidMinSdk(appDir);
  _patchIosDeploymentTarget(appDir);
  await _writeSmokeAppSources(
    workspaceRoot: workspaceRoot,
    appDir: appDir,
    localArtifactsDir: localArtifactsDir,
  );

  stdout.writeln('=== Resolving dependencies & running flutter analyze ===');
  await _runStreaming(flutterBin, [
    'pub',
    'get',
  ], workingDirectory: appDir.path);
  await _runStreaming(flutterBin, ['analyze'], workingDirectory: appDir.path);
}

void _patchAndroidMinSdk(Directory appDir) {
  final ktsFile = File('${appDir.path}/android/app/build.gradle.kts');
  if (ktsFile.existsSync()) {
    var content = ktsFile.readAsStringSync();
    if (!content.contains('maxOf(flutter.minSdkVersion, 24)')) {
      content = content.replaceAll(
        RegExp(r'minSdk\s*=\s*flutter\.minSdkVersion'),
        'minSdk = maxOf(flutter.minSdkVersion, 24)',
      );
      ktsFile.writeAsStringSync(content);
    }
  }
  final groovyFile = File('${appDir.path}/android/app/build.gradle');
  if (groovyFile.existsSync()) {
    var content = groovyFile.readAsStringSync();
    if (!content.contains('Math.max(flutter.minSdkVersion, 24)')) {
      content = content.replaceAll(
        RegExp(r'minSdk\s*=?\s*flutter\.minSdkVersion'),
        'minSdk = Math.max(flutter.minSdkVersion, 24)',
      );
      groovyFile.writeAsStringSync(content);
    }
  }
}

Architecture get _hostIosSimulatorArch =>
    Architecture.current == Architecture.arm64
    ? Architecture.arm64
    : Architecture.x64;

void _patchIosDeploymentTarget(Directory appDir) {
  final pbxproj = File('${appDir.path}/ios/Runner.xcodeproj/project.pbxproj');
  if (pbxproj.existsSync()) {
    var content = pbxproj.readAsStringSync();
    content = content.replaceAllMapped(
      RegExp(r'IPHONEOS_DEPLOYMENT_TARGET\s*=\s*(\d+)\.(\d+);'),
      (match) {
        final major = int.tryParse(match.group(1)!) ?? 13;
        return major < 13
            ? 'IPHONEOS_DEPLOYMENT_TARGET = 13.0;'
            : match.group(0)!;
      },
    );
    pbxproj.writeAsStringSync(content);
  }

  // Restrict generic simulator builds (`flutter build ios --simulator --debug`)
  // to the host's native simulator slice (`arm64` on Apple Silicon, `x86_64` on
  // Intel) rather than cross-compiling a universal `arm64 + x86_64` fat bundle
  // (compiling Highway's multi-target x86_64 `hwy_contrib` under Apple Clang
  // takes ~36 minutes cold, and `artifacts.yml` already verifies both slices).
  final debugXcconfig = File('${appDir.path}/ios/Flutter/Debug.xcconfig');
  if (debugXcconfig.existsSync()) {
    final hostSimArch = _hostIosSimulatorArch == Architecture.arm64
        ? 'arm64'
        : 'x86_64';
    const desiredLine = 'ARCHS[sdk=iphonesimulator*]';
    final linePattern = RegExp(
      r'^ARCHS\[sdk=iphonesimulator\*\]\s*=.*$',
      multiLine: true,
    );
    final existing = debugXcconfig.readAsStringSync();
    final updated = linePattern.hasMatch(existing)
        ? existing.replaceAll(linePattern, '$desiredLine = $hostSimArch')
        : '$existing${existing.endsWith('\n') ? '' : '\n'}'
              '$desiredLine = $hostSimArch\n';
    if (updated != existing) {
      debugXcconfig.writeAsStringSync(updated);
    }
  }
}

String _yamlPath(String path) => path.replaceAll(r'\', '/');

Future<void> _writeSmokeAppSources({
  required Directory workspaceRoot,
  required Directory appDir,
  required Directory? localArtifactsDir,
}) async {
  final wsPath = _yamlPath(workspaceRoot.path);
  final String hooksSection;
  if (localArtifactsDir != null) {
    final localPath = _yamlPath(localArtifactsDir.path);
    hooksSection =
        '''
hooks:
  user_defines:
    ndarray:
      buildMode: local
      localPath: "$localPath"
    openblas:
      buildMode: local
      localPath: "$localPath"
    pocketfft:
      buildMode: local
      localPath: "$localPath"
''';
  } else {
    hooksSection = '''
hooks:
  user_defines:
    ndarray:
      buildMode: source
    openblas:
      buildMode: source
    pocketfft:
      buildMode: source
''';
  }

  final pubspecFile = File('${appDir.path}/pubspec.yaml');
  await pubspecFile.writeAsString('''
name: ndarray_mobile_smoke
description: End-to-end Android and iOS native verification app for package:ndarray.
publish_to: "none"
version: 0.1.0+1

environment:
  sdk: ^3.10.0

dependencies:
  flutter:
    sdk: flutter
  ndarray: ^0.4.0-wip
  openblas: ^0.1.1-wip
  pocketfft: ^0.2.1-wip

dev_dependencies:
  flutter_test:
    sdk: flutter
  integration_test:
    sdk: flutter

dependency_overrides:
  ndarray:
    path: "$wsPath/pkgs/ndarray"
  openblas:
    path: "$wsPath/pkgs/openblas"
  pocketfft:
    path: "$wsPath/pkgs/pocketfft"
  resource_scope:
    path: "$wsPath/pkgs/resource_scope"

$hooksSection''');

  final analysisOptionsFile = File('${appDir.path}/analysis_options.yaml');
  await analysisOptionsFile.writeAsString('''
analyzer:
  language:
    strict-casts: true
    strict-raw-types: true
''');

  final widgetTestFile = File('${appDir.path}/test/widget_test.dart');
  if (widgetTestFile.existsSync()) {
    widgetTestFile.deleteSync();
  }

  final mainDartFile = File('${appDir.path}/lib/main.dart');
  await mainDartFile.parent.create(recursive: true);
  await mainDartFile.writeAsString('''
import 'package:flutter/widgets.dart';

void main() {
  runApp(
    const Directionality(
      textDirection: TextDirection.ltr,
      child: Center(child: Text('scientific_dart mobile smoke app')),
    ),
  );
}
''');

  final smokeSuiteFile = File('${appDir.path}/lib/smoke_suite.dart');
  await smokeSuiteFile.writeAsString(r'''
import 'dart:io';
import 'dart:math' as math;

import 'package:flutter_test/flutter_test.dart';
import 'package:ndarray/ndarray.dart' as nd;

/// Runs end-to-end native verification across `ndarray` (Highway SIMD ufuncs,
/// sorting, indexing, miniz NPZ I/O, `arc4random_buf` CSPRNG), `openblas`
/// (CBLAS + LAPACK + `openblas_extensions`), and `pocketfft` (1D/2D real &
/// complex FFTs).
Future<void> runMobileNativeSmokeSuite({required bool expect16KbPages}) async {
  // 1. Highway SIMD ufuncs, reductions, sorting, and half-precision dtypes.
  nd.NDArray.scope(() {
    final f64 = nd.NDArray.arange(
      0.0,
      math.pi,
      step: math.pi / 64.0,
      dtype: nd.DType.float64,
    );
    final s = nd.sin(f64);
    final c = nd.cos(f64);
    final pythag = nd.add(nd.multiply(s, s), nd.multiply(c, c));
    expect(nd.mean(pythag).scalar, closeTo(1.0, 1e-11));

    final f16 = nd.NDArray.fromList(
      [1.5, -2.25, 3.0, 4.5],
      [4],
      nd.DType.float16,
    );
    expect(nd.sum(f16).scalar, closeTo(6.75, 1e-2));

    final bf16 = nd.NDArray.fromList(
      [2.0, 4.0, -1.0, 3.0],
      [4],
      nd.DType.bfloat16,
    );
    expect(nd.sum(bf16).scalar, closeTo(8.0, 1e-2));

    final unsorted = nd.NDArray.fromList(
      [9, 1, 7, 3, 5, 2, 8, 4, 6, 0],
      [10],
      nd.DType.int64,
    );
    final sorted = nd.sort(unsorted);
    final order = nd.argsort(unsorted);
    expect(sorted.getCell([0]), equals(0));
    expect(sorted.getCell([9]), equals(9));
    expect(order.getCell([0]), equals(9));
    expect(order.getCell([9]), equals(0));
  });

  // 2. Cryptographically secure RNG (`fill_secure_bytes` / `arc4random_buf`).
  nd.NDArray.scope(() {
    final u = nd.uniform([128], dtype: nd.DType.float64, secure: true);
    final n = nd.normal([128], dtype: nd.DType.float64, secure: true);
    final r = nd.randint(
      [128],
      low: 0,
      high: 1 << 30,
      dtype: nd.DType.int64,
      secure: true,
    );
    expect(u.shape, equals([128]));
    expect(n.shape, equals([128]));
    expect(r.shape, equals([128]));
    expect(nd.min(u).scalar, greaterThanOrEqualTo(0.0));
    expect(nd.max(u).scalar, lessThan(1.0));
    expect(nd.all(nd.isFinite(n)).scalar, isTrue);
    final distinct = <int>{for (var i = 0; i < 16; i++) r.getCell([i])};
    expect(distinct.length, greaterThan(8));
  });

  // 3. CBLAS + LAPACK (`openblas` / Apple `Accelerate` 18 C forwarders).
  nd.NDArray.scope(() {
    final a = nd.NDArray.fromList(
      [4.0, 1.0, 2.0, 1.0, 5.0, 1.0, 2.0, 1.0, 6.0],
      [3, 3],
      nd.DType.float64,
    );
    final invA = nd.inv(a);
    final eye = nd.matmul(a, invA);
    for (var i = 0; i < 3; i++) {
      for (var j = 0; j < 3; j++) {
        expect(eye.getCell([i, j]), closeTo(i == j ? 1.0 : 0.0, 1e-10));
      }
    }

    final b = nd.NDArray.fromList([9.0, 14.0, 22.0], [3], nd.DType.float64);
    final x = nd.solve(a, b);
    final ax = nd.matmul(a, x);
    expect(nd.allClose(ax, b, atol: 1e-10), isTrue);

    expect(nd.det(a).scalar, closeTo(94.0, 1e-9));

    final l = nd.cholesky(a);
    final reconChol = nd.matmul(l, l.transposed);
    expect(nd.allClose(reconChol, a, atol: 1e-10), isTrue);

    final (:q, :r) = nd.qr(a);
    final reconQr = nd.matmul(q, r);
    expect(nd.allClose(reconQr, a, atol: 1e-10), isTrue);

    final (:u, :s, :vh) = nd.svd(a);
    expect(u.shape, equals([3, 3]));
    expect(s.shape, equals([3]));
    expect(vh.shape, equals([3, 3]));
    expect(s.getCell([0]), greaterThan(s.getCell([2])));

    final (:eigenvalues, :eigenvectors) = nd.eigh(a);
    expect(eigenvalues.shape, equals([3]));
    expect(eigenvectors.shape, equals([3, 3]));

    // float32 & complex128 matmul (exercises sgemm + zgemm forwarders)
    final f32A = nd.NDArray.fromList(
      [1.0, 2.0, 3.0, 4.0],
      [2, 2],
      nd.DType.float32,
    );
    final f32Prod = nd.matmul(f32A, f32A);
    expect(f32Prod.getCell([0, 0]), closeTo(7.0, 1e-5));
    expect(f32Prod.getCell([1, 1]), closeTo(22.0, 1e-5));

    final zA = nd.NDArray.fromList(
      [
        const nd.Complex(1.0, 1.0),
        const nd.Complex(0.0, 2.0),
        const nd.Complex(3.0, 0.0),
        const nd.Complex(1.0, -1.0),
      ],
      [2, 2],
      nd.DType.complex128,
    );
    final zInv = nd.inv(zA);
    final zEye = nd.matmul(zA, zInv);
    expect(zEye.getCell([0, 0]).real, closeTo(1.0, 1e-10));
    expect(zEye.getCell([0, 0]).imag, closeTo(0.0, 1e-10));
    expect(zEye.getCell([0, 1]).real, closeTo(0.0, 1e-10));
  });

  // 4. PocketFFT 1D (including prime Bluestein n = 97), real FFT, and 2D FFT.
  nd.NDArray.scope(() {
    final primeSignal = nd.NDArray.arange(
      0.0,
      97.0,
      step: 1.0,
      dtype: nd.DType.float64,
    );
    final spec = nd.fft(primeSignal);
    final roundTrip = nd.ifft(spec);
    for (var i = 0; i < 97; i += 16) {
      expect(
        roundTrip.getCell([i]).real,
        closeTo(primeSignal.getCell([i]), 1e-10),
      );
      expect(roundTrip.getCell([i]).imag, closeTo(0.0, 1e-10));
    }

    final realSig = nd.NDArray.arange(
      0.0,
      16.0,
      step: 1.0,
      dtype: nd.DType.float64,
    );
    final rSpec = nd.rfft(realSig);
    expect(rSpec.shape, equals([9]));
    final rBack = nd.irfft(rSpec, n: 16);
    expect(nd.allClose(rBack, realSig, atol: 1e-10), isTrue);

    final img = nd.NDArray.arange(
      0.0,
      12.0,
      step: 1.0,
      dtype: nd.DType.float64,
    ).reshape([3, 4]);
    final imgBack = nd.ifft2(nd.fft2(img));
    expect(imgBack.getCell([2, 3]).real, closeTo(11.0, 1e-10));
  });

  // 5. Compressed NPZ archive round-trip (`miniz` + 64-bit `npz_io.cpp`).
  final tempDir = Directory.systemTemp.createTempSync('ndarray_mobile_npz_');
  try {
    final npzPath = '${tempDir.path}/roundtrip.npz';
    nd.NDArray.scope(() {
      final weights = nd.NDArray.arange(
        0.0,
        32.0,
        step: 1.0,
        dtype: nd.DType.float64,
      ).reshape([4, 8]);
      final labels = nd.NDArray.fromList(
        [10, 20, 30, 40],
        [4],
        nd.DType.int64,
      );
      nd.savez(
        npzPath,
        {'weights': weights, 'labels': labels},
        compressed: true,
      );
    });
    expect(File(npzPath).existsSync(), isTrue);
    nd.NDArray.scope(() {
      final loaded = nd.loadz(npzPath);
      try {
        final w = loaded['weights']! as nd.NDArray<nd.Float64>;
        final l = loaded['labels']! as nd.NDArray<nd.Int64>;
        expect(w.shape, equals([4, 8]));
        expect(l.shape, equals([4]));
        expect(l.getCell([2]), equals(30));
      } finally {
        for (final arr in loaded.values) {
          arr.dispose();
        }
      }
    });
  } finally {
    try {
      tempDir.deleteSync(recursive: true);
    } catch (_) {}
  }

  // 6. Android 16 KB kernel page-size runtime verification.
  if (Platform.isAndroid) {
    final pageSize = await _detectAndroidPageSizeBytes();
    // ignore: avoid_print
    print('Detected Android kernel page size: $pageSize B');
    expect(pageSize, isNotNull);
    if (expect16KbPages) {
      expect(
        pageSize,
        equals(16384),
        reason:
            'Expected Android 16 KB page-size system image (google_apis_ps16k).',
      );
    }
  }
}

Future<int?> _detectAndroidPageSizeBytes() async {
  try {
    final res = await Process.run('getconf', ['PAGESIZE']);
    if (res.exitCode == 0) {
      final parsed = int.tryParse((res.stdout as String).trim());
      if (parsed != null && parsed > 0) return parsed;
    }
  } catch (_) {}
  final smaps = File('/proc/self/smaps');
  if (smaps.existsSync()) {
    for (final line in smaps.readAsLinesSync()) {
      final m = RegExp(r'^KernelPageSize:\s+(\d+)\s+kB').firstMatch(line);
      if (m != null) {
        final kb = int.tryParse(m.group(1)!);
        if (kb != null) return kb * 1024;
      }
    }
  }
  return null;
}
''');

  final integrationFile = File(
    '${appDir.path}/integration_test/ndarray_mobile_test.dart',
  );
  await integrationFile.parent.create(recursive: true);
  await integrationFile.writeAsString('''
import 'package:flutter_test/flutter_test.dart';
import 'package:integration_test/integration_test.dart';
import 'package:ndarray_mobile_smoke/smoke_suite.dart';

void main() {
  IntegrationTestWidgetsFlutterBinding.ensureInitialized();

  testWidgets('ndarray + openblas + pocketfft mobile runtime smoke suite', (
    tester,
  ) async {
    const expect16Kb = bool.fromEnvironment('EXPECT_16KB_PAGES');
    await runMobileNativeSmokeSuite(expect16KbPages: expect16Kb);
  });
}
''');

  final hostTestFile = File('${appDir.path}/test/host_smoke_test.dart');
  await hostTestFile.parent.create(recursive: true);
  await hostTestFile.writeAsString('''
import 'package:flutter_test/flutter_test.dart';
import 'package:ndarray_mobile_smoke/smoke_suite.dart';

void main() {
  test('ndarray + openblas + pocketfft host Flutter smoke suite', () async {
    await runMobileNativeSmokeSuite(expect16KbPages: false);
  });
}
''');
}

Future<void> _runHostSmokeTest({
  required Directory appDir,
  required String flutterBin,
}) async {
  stdout.writeln('=== Running host Flutter smoke test ===');
  await _runStreaming(flutterBin, [
    'test',
    'test/host_smoke_test.dart',
  ], workingDirectory: appDir.path);
}

Future<void> _buildAndVerifyAndroidApk({
  required Directory appDir,
  required String flutterBin,
  required List<String> targetPlatforms,
}) async {
  final targetArg = targetPlatforms.join(',');
  stdout.writeln(
    '=== Building Android debug APK (`--target-platform $targetArg`) ===',
  );
  await _runStreaming(flutterBin, [
    'build',
    'apk',
    '--debug',
    '--target-platform',
    targetArg,
  ], workingDirectory: appDir.path);

  final apkFile = File(
    '${appDir.path}/build/app/outputs/flutter-apk/app-debug.apk',
  );
  if (!apkFile.existsSync()) {
    throw StateError('Expected built APK not found at ${apkFile.path}.');
  }

  stdout.writeln(
    '=== Inspecting packaged native `.so` libraries inside ${apkFile.path} ===',
  );
  final apkBytes = await apkFile.readAsBytes();
  final zipEntries = parseApkCentralDirectory(apkBytes);

  final extractDir = Directory.systemTemp.createTempSync('ndarray_apk_verify_');
  try {
    for (final target in targetPlatforms) {
      final (abi, arch) = switch (target) {
        'android-arm64' => ('arm64-v8a', Architecture.arm64),
        'android-x64' => ('x86_64', Architecture.x64),
        _ => throw UnsupportedError(
          'Unsupported Android `--target-platform` entry: "$target".',
        ),
      };

      for (final libStem in _expectedLibraries) {
        final entryPath = 'lib/$abi/lib$libStem.so';
        final meta = zipEntries[entryPath];
        if (meta == null) {
          throw StateError(
            'Built APK ${apkFile.path} is missing expected native asset '
            '"$entryPath" (available lib/ entries: '
            '${zipEntries.keys.where((k) => k.startsWith('lib/')).toList()}).',
          );
        }
        if (meta.compressionMethod == 0 && meta.dataOffset % 0x4000 != 0) {
          throw StateError(
            'APK entry "$entryPath" is stored uncompressed at non-16KB-aligned '
            'ZIP offset 0x${meta.dataOffset.toRadixString(16)} '
            '(must be a multiple of 0x4000 for direct mmap on 16 KB Android devices).',
          );
        }
        final extractedBytes = extractApkEntryBytes(apkBytes, meta);
        final extractedFile = File('${extractDir.path}/${abi}_lib$libStem.so');
        await extractedFile.parent.create(recursive: true);
        await extractedFile.writeAsBytes(extractedBytes, flush: true);

        await symbol_checker.verifyPlatformBinaryHygiene(
          libraryFile: extractedFile,
          targetOS: OS.android,
          targetArch: arch,
          expectedAndroidSoname: libStem == 'openblas'
              ? 'libopenblas.so'
              : null,
          expectedAndroidNeeded: libStem == 'openblas_extensions'
              ? 'libopenblas.so'
              : null,
        );
        final zipStatus = meta.compressionMethod == 0
            ? ', ZIP STORED @ 0x${meta.dataOffset.toRadixString(16)} (16 KB aligned)'
            : ', ZIP DEFLATE';
        stdout.writeln(
          '[OK]   APK $entryPath (${extractedFile.lengthSync()} B): '
          '16 KB ELF alignment & DT_NEEDED/SONAME verified$zipStatus.',
        );
      }
    }
  } finally {
    try {
      extractDir.deleteSync(recursive: true);
    } catch (_) {}
  }
}

/// Metadata for a single file entry parsed from an APK's ZIP Central Directory.
typedef ApkZipEntry = ({
  String name,
  int compressionMethod,
  int dataOffset,
  int compressedSize,
  int uncompressedSize,
});

/// Extracts the uncompressed bytes of [entry] from [apkBytes].
Uint8List extractApkEntryBytes(Uint8List apkBytes, ApkZipEntry entry) {
  final end = entry.dataOffset + entry.compressedSize;
  if (entry.dataOffset < 0 || end > apkBytes.length) {
    throw FormatException(
      'APK entry "${entry.name}" payload [${entry.dataOffset}, $end) exceeds '
      'archive length (${apkBytes.length}).',
    );
  }
  final rawSlice = Uint8List.sublistView(apkBytes, entry.dataOffset, end);
  final decoded = switch (entry.compressionMethod) {
    0 => rawSlice,
    8 => Uint8List.fromList(ZLibCodec(raw: true).decode(rawSlice)),
    final m => throw UnsupportedError(
      'Unsupported ZIP compression method $m for "${entry.name}".',
    ),
  };
  if (decoded.length != entry.uncompressedSize) {
    throw FormatException(
      'APK entry "${entry.name}" uncompressed size mismatch: expected '
      '${entry.uncompressedSize} B, got ${decoded.length} B.',
    );
  }
  return decoded;
}

/// Parses the ZIP Central Directory and Local File Headers of [apkBytes] to
/// determine each entry's compression method, raw payload byte offset, and
/// compressed byte size.
Map<String, ApkZipEntry> parseApkCentralDirectory(Uint8List apkBytes) {
  if (apkBytes.length < 22) {
    throw const FormatException('Invalid APK/ZIP archive: shorter than EOCD.');
  }
  final view = ByteData.sublistView(apkBytes);

  var eocdPos = -1;
  final minSearch = apkBytes.length > 65557 ? apkBytes.length - 65557 : 0;
  for (var i = apkBytes.length - 22; i >= minSearch; i--) {
    if (view.getUint32(i, Endian.little) == 0x06054b50) {
      final commentLen = view.getUint16(i + 20, Endian.little);
      if (i + 22 + commentLen == apkBytes.length) {
        eocdPos = i;
        break;
      }
    }
  }
  if (eocdPos < 0) {
    throw const FormatException(
      'Invalid APK/ZIP archive: End of Central Directory signature not found.',
    );
  }

  final result = <String, ApkZipEntry>{};
  final totalEntries = view.getUint16(eocdPos + 10, Endian.little);
  var pos = view.getUint32(eocdPos + 16, Endian.little);
  for (var entryIdx = 0; entryIdx < totalEntries; entryIdx++) {
    if (pos + 46 > apkBytes.length ||
        view.getUint32(pos, Endian.little) != 0x02014b50) {
      throw FormatException(
        'Invalid Central Directory header at offset $pos (entry $entryIdx).',
      );
    }
    final compressionMethod = view.getUint16(pos + 10, Endian.little);
    final compressedSize = view.getUint32(pos + 20, Endian.little);
    final uncompressedSize = view.getUint32(pos + 24, Endian.little);
    final nameLen = view.getUint16(pos + 28, Endian.little);
    final extraLen = view.getUint16(pos + 30, Endian.little);
    final commentLen = view.getUint16(pos + 32, Endian.little);
    final localHeaderOffset = view.getUint32(pos + 42, Endian.little);
    if (pos + 46 + nameLen > apkBytes.length) {
      throw FormatException(
        'Truncated Central Directory entry name at offset $pos.',
      );
    }
    final name = utf8.decode(
      apkBytes.sublist(pos + 46, pos + 46 + nameLen),
      allowMalformed: true,
    );
    if (localHeaderOffset + 30 > apkBytes.length ||
        view.getUint32(localHeaderOffset, Endian.little) != 0x04034b50) {
      throw FormatException(
        'Invalid Local File Header for "$name" at offset $localHeaderOffset.',
      );
    }
    final lfhNameLen = view.getUint16(localHeaderOffset + 26, Endian.little);
    final lfhExtraLen = view.getUint16(localHeaderOffset + 28, Endian.little);
    final dataOffset = localHeaderOffset + 30 + lfhNameLen + lfhExtraLen;
    result[name] = (
      name: name,
      compressionMethod: compressionMethod,
      dataOffset: dataOffset,
      compressedSize: compressedSize,
      uncompressedSize: uncompressedSize,
    );
    pos += 46 + nameLen + extraLen + commentLen;
  }
  return result;
}

Future<void> _buildAndVerifyIosBundles({
  required Directory appDir,
  required String flutterBin,
}) async {
  stdout.writeln(
    '=== Building iOS device bundle (`flutter build ios --release --no-codesign`) ===',
  );
  await _runStreaming(flutterBin, [
    'build',
    'ios',
    '--release',
    '--no-codesign',
  ], workingDirectory: appDir.path);
  final deviceFrameworksDir = Directory(
    '${appDir.path}/build/ios/iphoneos/Runner.app/Frameworks',
  );
  await _verifyIosFrameworksDir(
    frameworksDir: deviceFrameworksDir,
    targetArch: Architecture.arm64,
    targetIosSdk: IOSSdk.iPhoneOS,
  );

  stdout.writeln(
    '=== Building iOS Simulator bundle (`flutter build ios --simulator --debug --no-codesign`) ===',
  );
  await _runStreaming(flutterBin, [
    'build',
    'ios',
    '--simulator',
    '--debug',
    '--no-codesign',
  ], workingDirectory: appDir.path);
  final simFrameworksDir = Directory(
    '${appDir.path}/build/ios/iphonesimulator/Runner.app/Frameworks',
  );
  await _verifyIosFrameworksDir(
    frameworksDir: simFrameworksDir,
    targetArch: _hostIosSimulatorArch,
    targetIosSdk: IOSSdk.iPhoneSimulator,
  );
}

Future<void> _verifyIosFrameworksDir({
  required Directory frameworksDir,
  required Architecture targetArch,
  required IOSSdk targetIosSdk,
}) async {
  if (!frameworksDir.existsSync()) {
    throw StateError(
      'Expected iOS Frameworks directory not found at ${frameworksDir.path}.',
    );
  }
  for (final libStem in _expectedLibraries) {
    final fwBinary = File('${frameworksDir.path}/$libStem.framework/$libStem');
    if (!fwBinary.existsSync()) {
      final available = frameworksDir
          .listSync()
          .map((e) => e.uri.pathSegments.where((s) => s.isNotEmpty).last)
          .toList();
      throw StateError(
        'Missing $libStem.framework/$libStem in ${frameworksDir.path} '
        '(found: $available).',
      );
    }
    await symbol_checker.verifyPlatformBinaryHygiene(
      libraryFile: fwBinary,
      targetOS: OS.iOS,
      targetArch: targetArch,
      targetIosSdk: targetIosSdk,
    );
    stdout.writeln(
      '[OK]   iOS ${targetIosSdk.type} $libStem.framework/$libStem '
      '(${fwBinary.lengthSync()} B): Mach-O arch, LC_BUILD_VERSION, & @rpath verified.',
    );
  }
}

Future<void> _runAndroidIntegrationTest({
  required Directory appDir,
  required String flutterBin,
  required String? explicitDeviceId,
  required bool expect16KbPages,
}) async {
  final deviceId =
      explicitDeviceId ?? await _detectAndroidDeviceId(flutterBin: flutterBin);
  stdout.writeln(
    '=== Running Android integration test on device "$deviceId" '
    '(expect16KbPages: $expect16KbPages) ===',
  );
  await _runStreaming(flutterBin, [
    'test',
    'integration_test/ndarray_mobile_test.dart',
    '-d',
    deviceId,
    if (expect16KbPages) '--dart-define=EXPECT_16KB_PAGES=true',
  ], workingDirectory: appDir.path);
}

Future<String> _detectAndroidDeviceId({required String flutterBin}) async {
  final flutterDevices = await _queryFlutterDevices(flutterBin);
  for (final dev in flutterDevices) {
    final targetPlatform = (dev['targetPlatform'] as String?) ?? '';
    final id = dev['id'] as String?;
    if (id != null && targetPlatform.startsWith('android-')) {
      return id;
    }
  }

  final adbRes = await Process.run('adb', ['devices']);
  if (adbRes.exitCode == 0) {
    for (final rawLine in (adbRes.stdout as String).split('\n').skip(1)) {
      final line = rawLine.trim();
      if (line.isEmpty) continue;
      final parts = line.split(RegExp(r'\s+'));
      if (parts.length >= 2 && parts[1] == 'device') {
        return parts[0];
      }
    }
  }
  throw StateError(
    'No connected Android device or emulator found via `$flutterBin devices` or `adb devices`.',
  );
}

Future<void> _runIosIntegrationTest({
  required Directory appDir,
  required String flutterBin,
  required String? explicitDeviceId,
}) async {
  final deviceId =
      explicitDeviceId ??
      await _ensureBootedIosSimulator(flutterBin: flutterBin);
  stdout.writeln(
    '=== Running iOS Simulator integration test on device "$deviceId" ===',
  );
  await _runStreaming(flutterBin, [
    'test',
    'integration_test/ndarray_mobile_test.dart',
    '-d',
    deviceId,
  ], workingDirectory: appDir.path);
  final simFrameworksDir = Directory(
    '${appDir.path}/build/ios/iphonesimulator/Runner.app/Frameworks',
  );
  await _verifyIosFrameworksDir(
    frameworksDir: simFrameworksDir,
    targetArch: _hostIosSimulatorArch,
    targetIosSdk: IOSSdk.iPhoneSimulator,
  );
}

Future<String> _ensureBootedIosSimulator({required String flutterBin}) async {
  final simRes = await Process.run('xcrun', [
    'simctl',
    'list',
    'devices',
    'available',
    '-j',
  ]);
  if (simRes.exitCode != 0) {
    throw StateError(
      '`xcrun simctl list devices available -j` failed: ${simRes.stderr}',
    );
  }

  final decoded = jsonDecode(simRes.stdout as String) as Map<String, Object?>;
  final devicesMap = (decoded['devices'] as Map<String, Object?>?) ?? const {};
  final runtimeKeys =
      devicesMap.keys.where((k) => k.contains('SimRuntime.iOS-')).toList()
        ..sort((a, b) => b.compareTo(a));

  String? candidateUdid;
  String? candidateName;
  for (final runtime in runtimeKeys) {
    final list = (devicesMap[runtime] as List<Object?>?) ?? const [];
    for (final rawDev in list) {
      final dev = rawDev as Map<String, Object?>;
      if (dev['isAvailable'] != true) continue;
      final name = (dev['name'] as String?) ?? '';
      final udid = dev['udid'] as String?;
      final state = dev['state'] as String?;
      if (udid == null || !name.startsWith('iPhone')) continue;
      if (state == 'Booted') {
        stdout.writeln('Found already-booted iOS Simulator: $name ($udid)');
        return udid;
      }
      candidateUdid ??= udid;
      candidateName ??= name;
    }
  }

  if (candidateUdid == null) {
    throw StateError('No available iPhone Simulator found via `xcrun simctl`.');
  }

  stdout.writeln('Booting iOS Simulator $candidateName ($candidateUdid)...');
  final bootRes = await Process.run('xcrun', ['simctl', 'boot', candidateUdid]);
  if (bootRes.exitCode != 0 &&
      !(bootRes.stderr as String).contains(
        'Unable to boot device in current state: Booted',
      )) {
    throw StateError(
      'Failed to boot iOS Simulator $candidateUdid: ${bootRes.stderr}',
    );
  }
  await _runStreaming('xcrun', ['simctl', 'bootstatus', candidateUdid, '-b']);

  // Wait briefly for Flutter's device discovery to register the booted simulator.
  for (var attempt = 0; attempt < 10; attempt++) {
    final flutterDevices = await _queryFlutterDevices(flutterBin);
    if (flutterDevices.any((d) => d['id'] == candidateUdid)) {
      return candidateUdid;
    }
    await Future<void>.delayed(const Duration(seconds: 2));
  }
  return candidateUdid;
}

Future<List<Map<String, Object?>>> _queryFlutterDevices(
  String flutterBin,
) async {
  final res = await Process.run(flutterBin, ['devices', '--machine']);
  if (res.exitCode != 0) return const [];
  try {
    final decoded = jsonDecode(res.stdout as String);
    if (decoded is List) {
      return decoded.whereType<Map<String, Object?>>().toList();
    }
  } catch (_) {}
  return const [];
}

Future<void> _runStreaming(
  String executable,
  List<String> arguments, {
  String? workingDirectory,
}) async {
  stdout.writeln('  \$ $executable ${arguments.join(' ')}');
  final proc = await Process.start(
    executable,
    arguments,
    workingDirectory: workingDirectory,
    mode: ProcessStartMode.inheritStdio,
  );
  final code = await proc.exitCode;
  if (code != 0) {
    throw StateError(
      'Command `$executable ${arguments.join(' ')}` exited with code $code.',
    );
  }
}
