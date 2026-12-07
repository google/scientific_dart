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

/// Builds the Flutter Web + WebAssembly Web Worker bundle for
/// `examples/flutter_semantic_search`.
///
/// Steps:
/// 1. Ensures `.dart_tool/wasm_build/native_math.wasm` and
///    `wasm_package_config.json` exist (via `tool/build_wasm.dart --build-only`,
///    or reuses `--wasm-build-dir`).
/// 2. Compiles `web_worker/semantic_worker.dart` with
///    `dart compile wasm --extra-compiler-option=--enable-experimental-ffi -O2`
///    into `web/wasm/semantic_worker.{wasm,mjs}` and stages
///    `web/wasm/native_math.wasm` alongside the shared
///    `pkgs/ndarray/web/ndarray_wasm_loader.mjs`.
/// 3. Runs `flutter build web --wasm` (falling back to JS compilation if
///    `--js-only` is passed).
/// 4. Optionally serves `build/web` over local HTTP with `--serve`.
library;

import 'dart:convert';
import 'dart:io';

Future<void> main(List<String> args) async {
  String? wasmBuildDir;
  String? wasiSdkDir;
  String? flutterBin;
  String? baseHref;
  String? modelCacheDir;
  var serve = false;
  var port = 8090;
  var skipFlutterBuild = false;
  var jsOnly = false;

  for (var i = 0; i < args.length; i++) {
    final arg = args[i];
    if (arg == '--help' || arg == '-h') {
      _printUsage();
      return;
    } else if (arg == '--serve') {
      serve = true;
    } else if (arg == '--skip-flutter-build') {
      skipFlutterBuild = true;
    } else if (arg == '--js-only') {
      jsOnly = true;
    } else if (arg == '--wasm-build-dir' && i + 1 < args.length) {
      wasmBuildDir = args[++i];
    } else if (arg.startsWith('--wasm-build-dir=')) {
      wasmBuildDir = arg.substring('--wasm-build-dir='.length);
    } else if (arg == '--wasi-sdk-dir' && i + 1 < args.length) {
      wasiSdkDir = args[++i];
    } else if (arg.startsWith('--wasi-sdk-dir=')) {
      wasiSdkDir = arg.substring('--wasi-sdk-dir='.length);
    } else if (arg == '--flutter' && i + 1 < args.length) {
      flutterBin = args[++i];
    } else if (arg.startsWith('--flutter=')) {
      flutterBin = arg.substring('--flutter='.length);
    } else if (arg == '--base-href' && i + 1 < args.length) {
      baseHref = args[++i];
    } else if (arg.startsWith('--base-href=')) {
      baseHref = arg.substring('--base-href='.length);
    } else if (arg == '--model-cache-dir' && i + 1 < args.length) {
      modelCacheDir = args[++i];
    } else if (arg.startsWith('--model-cache-dir=')) {
      modelCacheDir = arg.substring('--model-cache-dir='.length);
    } else if ((arg == '--port' || arg == '-p') && i + 1 < args.length) {
      final parsed = int.tryParse(args[++i]);
      if (parsed == null || parsed < 0 || parsed > 65535) {
        stderr.writeln('Invalid --port value.');
        exitCode = 2;
        return;
      }
      port = parsed;
    } else if (arg.startsWith('--port=')) {
      final parsed = int.tryParse(arg.substring('--port='.length));
      if (parsed == null || parsed < 0 || parsed > 65535) {
        stderr.writeln('Invalid --port value.');
        exitCode = 2;
        return;
      }
      port = parsed;
    } else {
      stderr.writeln('Unknown option: $arg');
      _printUsage();
      exitCode = 2;
      return;
    }
  }

  final scriptFile = File.fromUri(Platform.script).absolute;
  final appDir = scriptFile.parent.parent;
  final repoRoot = appDir.parent.parent;
  final resolvedWasmDir = Directory(
    wasmBuildDir ?? '${repoRoot.path}/.dart_tool/wasm_build',
  );
  final nativeWasm = File('${resolvedWasmDir.path}/native_math.wasm');
  final wasmPkgConfig = File(
    '${resolvedWasmDir.path}/wasm_package_config.json',
  );

  // 1. Ensure native_math.wasm is up to date (build_wasm.dart --build-only is
  // incremental); only skip it when the caller opts into --wasm-build-dir.
  if (wasmBuildDir != null) {
    if (!nativeWasm.existsSync() || !wasmPkgConfig.existsSync()) {
      stderr.writeln(
        'Missing native_math.wasm or wasm_package_config.json in '
        '${resolvedWasmDir.path}.',
      );
      exitCode = 1;
      return;
    }
    stdout.writeln(
      '=== Step 1: Reusing native_math.wasm from ${resolvedWasmDir.path} ===',
    );
  } else {
    stdout.writeln(
      '=== Step 1: Ensuring native_math.wasm via tool/build_wasm.dart ===',
    );
    final buildArgs = <String>[
      'run',
      'tool/build_wasm.dart',
      '--build-only',
      if (wasiSdkDir != null) '--wasi-sdk-dir=$wasiSdkDir',
    ];
    await _runChecked(
      Platform.resolvedExecutable,
      buildArgs,
      workingDirectory: repoRoot.path,
    );
  }

  // 2. Compile dart2wasm Web Worker & stage native_math.wasm into web/wasm/.
  final stagedDir = Directory('${appDir.path}/web/wasm')
    ..createSync(recursive: true);
  final workerSrc = '${appDir.path}/web_worker/semantic_worker.dart';
  final workerOut = '${stagedDir.path}/semantic_worker.wasm';
  final workerPkgConfig = _writeWorkerPackageConfig(
    basePackageConfig: wasmPkgConfig,
    appDir: appDir,
  );

  stdout.writeln(
    '=== Step 2: Compiling semantic_worker.dart (dart2wasm + FFI) ===',
  );
  await _runChecked(Platform.resolvedExecutable, <String>[
    'compile',
    'wasm',
    '--packages=${workerPkgConfig.path}',
    '--extra-compiler-option=--enable-experimental-ffi',
    '-O2',
    workerSrc,
    '-o',
    workerOut,
  ], workingDirectory: repoRoot.path);

  final sharedLoader = File(
    '${repoRoot.path}/pkgs/ndarray/web/ndarray_wasm_loader.mjs',
  );
  if (!sharedLoader.existsSync()) {
    stderr.writeln('Missing shared Wasm loader at ${sharedLoader.path}.');
    exitCode = 1;
    return;
  }
  sharedLoader.copySync('${stagedDir.path}/ndarray_wasm_loader.mjs');

  final stagedNative = File('${stagedDir.path}/native_math.wasm');
  nativeWasm.copySync(stagedNative.path);
  stdout.writeln(
    'Staged web/wasm/: '
    'native_math.wasm (${_formatMiB(stagedNative.lengthSync())}), '
    'semantic_worker.wasm (${_formatKiB(File(workerOut).lengthSync())}), '
    'ndarray_wasm_loader.mjs',
  );

  // 3. Build Flutter Web app.
  if (!skipFlutterBuild) {
    final flutterExe = flutterBin ?? 'flutter';
    stdout.writeln(
      '=== Step 3: Building Flutter Web (${jsOnly ? 'JS' : 'Wasm'}) ===',
    );
    await _runChecked(flutterExe, <String>[
      'build',
      'web',
      if (!jsOnly) '--wasm',
      if (baseHref != null) '--base-href=$baseHref',
    ], workingDirectory: appDir.path);
  }

  final webOutDir = Directory('${appDir.path}/build/web');
  stdout.writeln(
    '\nBuilt Flutter Web + Wasm showcase bundle: ${webOutDir.path}',
  );

  if (serve) {
    await _serveDirectory(
      webOutDir,
      port: port,
      modelCacheDir: modelCacheDir == null ? null : Directory(modelCacheDir),
    );
  }
}

Future<void> _runChecked(
  String executable,
  List<String> args, {
  required String workingDirectory,
}) async {
  final proc = await Process.start(
    executable,
    args,
    workingDirectory: workingDirectory,
    mode: ProcessStartMode.inheritStdio,
  );
  final code = await proc.exitCode;
  if (code != 0) {
    stderr.writeln(
      'Command failed (exit $code): $executable ${args.join(' ')}',
    );
    exit(code);
  }
}

Future<void> _serveDirectory(
  Directory root, {
  required int port,
  Directory? modelCacheDir,
}) async {
  final server = await HttpServer.bind(InternetAddress.loopbackIPv4, port);
  final url = 'http://127.0.0.1:${server.port}/';
  stdout.writeln('\nServing Flutter Web Wasm showcase at $url');
  if (modelCacheDir != null && modelCacheDir.existsSync()) {
    stdout.writeln(
      'Local model cache mounted at ${url}local-model/ '
      '(try $url?model-base-url=/local-model)',
    );
  }
  stdout.writeln('Press Ctrl+C to stop.');

  await for (final req in server) {
    try {
      final path = req.uri.path;
      File? target;
      if (modelCacheDir != null && path.startsWith('/local-model/')) {
        final rel = path.substring('/local-model/'.length);
        if (!rel.contains('..') && rel.isNotEmpty) {
          target = File('${modelCacheDir.path}/$rel');
        }
      } else {
        final rel = path == '/' ? 'index.html' : path.substring(1);
        if (!rel.contains('..')) {
          target = File('${root.path}/$rel');
        }
      }

      if (target == null || !target.existsSync()) {
        req.response
          ..statusCode = HttpStatus.notFound
          ..write('Not found: $path');
        await req.response.close();
        continue;
      }

      req.response.headers.set('content-type', _contentType(target.path));
      req.response.headers.set('cache-control', 'no-cache');
      await target.openRead().pipe(req.response);
    } catch (e) {
      stderr.writeln('Request error for ${req.uri}: $e');
      try {
        await req.response.close();
      } catch (_) {}
    }
  }
}

String _contentType(String path) {
  if (path.endsWith('.html')) return 'text/html; charset=utf-8';
  if (path.endsWith('.js') || path.endsWith('.mjs')) {
    return 'application/javascript; charset=utf-8';
  }
  if (path.endsWith('.wasm')) return 'application/wasm';
  if (path.endsWith('.css')) return 'text/css; charset=utf-8';
  if (path.endsWith('.json')) return 'application/json; charset=utf-8';
  if (path.endsWith('.png')) return 'image/png';
  if (path.endsWith('.svg')) return 'image/svg+xml';
  if (path.endsWith('.ico')) return 'image/x-icon';
  if (path.endsWith('.ttf')) return 'font/ttf';
  if (path.endsWith('.woff2')) return 'font/woff2';
  return 'application/octet-stream';
}

String _formatMiB(int bytes) =>
    '${(bytes / (1024 * 1024)).toStringAsFixed(2)} MiB';

String _formatKiB(int bytes) => '${(bytes / 1024).toStringAsFixed(1)} KiB';

/// Creates a derived Wasm package_config.json inside `examples/flutter_semantic_search/.dart_tool/`
/// extending [basePackageConfig] (which overlays `package:ffi` for Wasm) with
/// `package:flutter_semantic_search` so `web_worker/semantic_worker.dart` uses
/// standard `package:` imports.
File _writeWorkerPackageConfig({
  required File basePackageConfig,
  required Directory appDir,
}) {
  final raw =
      jsonDecode(basePackageConfig.readAsStringSync()) as Map<String, Object?>;
  final baseDirUri = basePackageConfig.parent.uri;
  final packages = <Map<String, Object?>>[];
  final existing = raw['packages']! as List<Object?>;
  for (final item in existing) {
    final pkg = Map<String, Object?>.of(item! as Map<String, Object?>);
    if (pkg['name'] == 'flutter_semantic_search') continue;
    final rootUri = pkg['rootUri'] as String?;
    if (rootUri != null && !rootUri.startsWith('file://')) {
      pkg['rootUri'] = baseDirUri.resolve(rootUri).toString();
    }
    packages.add(pkg);
  }
  packages.add(<String, Object?>{
    'name': 'flutter_semantic_search',
    'rootUri': appDir.uri.toString(),
    'packageUri': 'lib/',
    'languageVersion': '3.10',
  });

  final outDir = Directory('${appDir.path}/.dart_tool')
    ..createSync(recursive: true);
  final outFile = File('${outDir.path}/wasm_worker_package_config.json');
  outFile.writeAsStringSync(
    const JsonEncoder.withIndent(
      '  ',
    ).convert(<String, Object?>{...raw, 'packages': packages}),
  );
  return outFile;
}

void _printUsage() {
  stdout.writeln(
    'Usage: dart tool/build_web.dart [options]\n'
    '\n'
    'Options:\n'
    '  --wasm-build-dir <dir>   Reuse an existing .dart_tool/wasm_build directory\n'
    '  --wasi-sdk-dir <dir>     Pass through to tool/build_wasm.dart\n'
    '  --flutter <path>         Path to flutter executable (default: flutter)\n'
    '  --base-href <href>       Pass --base-href to flutter build web\n'
    '  --js-only                Compile Flutter UI with dart2js instead of --wasm\n'
    '  --skip-flutter-build     Only compile & stage web/wasm/* worker artifacts\n'
    '  --serve                  Serve build/web locally after building\n'
    '  -p, --port <port>        Local server port (default: 8090)\n'
    '  --model-cache-dir <dir>  Mount a local MiniLM cache at /local-model/\n'
    '  -h, --help               Show this help message',
  );
}
