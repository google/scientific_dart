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

import 'package:analyzer/dart/analysis/analysis_context_collection.dart';
import 'package:analyzer/dart/analysis/features.dart';
import 'package:analyzer/dart/analysis/results.dart';
import 'package:analyzer/dart/analysis/utilities.dart';
import 'package:analyzer/dart/ast/ast.dart';
import 'package:analyzer/dart/ast/visitor.dart';
import 'package:analyzer/dart/element/element.dart';
import 'package:analyzer/dart/element/type.dart';
import 'package:ndarray/ndarray.dart';
import 'package:ndarray/src/hook_helpers/hashes.dart';
import 'package:test/test.dart';

Directory _findPackageRoot() {
  var dir = Directory.current;
  while (true) {
    if (File('${dir.path}/pubspec.yaml').existsSync() &&
        Directory('${dir.path}/hook').existsSync()) {
      return dir;
    }
    final sub = Directory('${dir.path}/pkgs/ndarray');
    if (sub.existsSync()) {
      return sub;
    }
    final parent = dir.parent;
    if (parent.path == dir.path) {
      throw StateError('Could not locate pkgs/ndarray root directory.');
    }
    dir = parent;
  }
}

/// Converts [path] to a normalized native path, as required by the analyzer
/// (on Windows, paths built with `'${dir.path}/x'` mix separators).
String _native(String path) => Uri.file(path).toFilePath();

/// Converts [path] to use `/` separators, for platform-independent substring
/// checks such as `contains('/src/operations/')`.
String _posix(String path) => path.replaceAll(r'\', '/');

List<File> _dartFilesIn(Directory dir) {
  if (!dir.existsSync()) return const [];
  return dir
      .listSync(recursive: true)
      .whereType<File>()
      .where((f) => f.path.endsWith('.dart'))
      .toList()
    ..sort((a, b) => a.path.compareTo(b.path));
}

String _stripCppComments(String source) {
  final withoutBlock = source.replaceAll(
    RegExp(r'/\*[\s\S]*?\*/', multiLine: true),
    '',
  );
  return withoutBlock
      .split('\n')
      .map((line) {
        final idx = line.indexOf('//');
        return idx >= 0 ? line.substring(0, idx) : line;
      })
      .join('\n');
}

void main() {
  final pkgRoot = _findPackageRoot();
  final monorepoRoot = pkgRoot.parent.parent;
  final pkgsDir = Directory('${monorepoRoot.path}/pkgs');
  final libDir = Directory('${pkgRoot.path}/lib');
  final hookDir = Directory('${pkgRoot.path}/hook');
  final libFiles = _dartFilesIn(libDir);
  final featureSet = FeatureSet.latestLanguageVersion();

  group('Codebase & FFI Invariants', () {
    test(
      'Every ScratchArena.marker in lib/ is paired with try / finally ScratchArena.reset',
      () {
        final violations = <String>[];

        for (final file in libFiles) {
          if (file.path.endsWith('scratch_arena.dart')) continue;
          final result = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          final visitor = _ScratchArenaVisitor(file.path, result.lineInfo);
          result.unit.accept(visitor);
          violations.addAll(visitor.violations);
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Every `final marker = ScratchArena.marker;` must be followed by '
              'a `try { ... } finally { ScratchArena.reset(marker); }` block:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'Every int-returning @ffi.Native call in lib/ (including extensions) checks its return code',
      () {
        final bindingFiles = [
          File('${libDir.path}/src/ndarray_bindings.dart'),
          File('${libDir.path}/src/ndarray_extensions_bindings.dart'),
        ];

        final intReturningNativeFunctions = <String>{};
        for (final bindingsFile in bindingFiles) {
          if (!bindingsFile.existsSync()) continue;
          final bindingsUnit = parseFile(
            path: _native(bindingsFile.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          ).unit;

          for (final decl in bindingsUnit.declarations) {
            if (decl is FunctionDeclaration) {
              final name = decl.name.lexeme;
              final returnType = decl.returnType?.toSource();
              if (name.startsWith('native_') && returnType == 'int') {
                intReturningNativeFunctions.add(name);
              }
            }
          }
        }

        expect(
          intReturningNativeFunctions,
          isNotEmpty,
          reason: 'Expected to discover int-returning native_* FFI bindings.',
        );

        final uncheckedCalls = <String>[];
        for (final file in libFiles) {
          if (file.path.endsWith('ndarray_bindings.dart') ||
              file.path.endsWith('ndarray_extensions_bindings.dart')) {
            continue;
          }
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          final visitor = _UncheckedNativeCallVisitor(
            file.path,
            parsed.lineInfo,
            intReturningNativeFunctions,
          );
          parsed.unit.accept(visitor);
          uncheckedCalls.addAll(visitor.violations);
        }

        expect(
          uncheckedCalls,
          isEmpty,
          reason:
              'All int-returning native_* FFI functions can fail (e.g. OOM -4 '
              'or bounds errors) and must have their return code checked:\n'
              '${uncheckedCalls.join('\n')}',
        );
      },
    );

    test(
      'NativeFinalizer.attach never passes externalSize across all workspace packages',
      () {
        final violations = <String>[];
        final allPkgLibFiles = pkgsDir.existsSync()
            ? pkgsDir
                  .listSync()
                  .whereType<Directory>()
                  .expand((d) => _dartFilesIn(Directory('${d.path}/lib')))
                  .toList()
            : libFiles;

        for (final file in allPkgLibFiles) {
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          final visitor = _FinalizerExternalSizeVisitor(
            file.path,
            parsed.lineInfo,
          );
          parsed.unit.accept(visitor);
          violations.addAll(visitor.violations);
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Per Dart VM team guidance, do not pass externalSize to '
              'NativeFinalizer.attach; rely on NDArray.scope / dispose() instead:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'C++ hook sources are exception-free (-fno-exceptions safe), include guards exist, and exported functions match headers',
      () {
        final cppFiles = hookDir
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.cpp'))
            .toList();
        final headerFiles = hookDir
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.h'))
            .toList();
        expect(cppFiles, isNotEmpty);
        expect(headerFiles, isNotEmpty);

        final violations = <String>[];

        for (final hFile in headerFiles) {
          final raw = hFile.readAsStringSync();
          final baseName = hFile.uri.pathSegments.last;
          if (!raw.contains('#pragma once') && !raw.contains('#ifndef')) {
            violations.add(
              '$baseName: missing `#pragma once` or `#ifndef` include guard.',
            );
          }
        }

        for (final cppFile in cppFiles) {
          final raw = cppFile.readAsStringSync();
          final stripped = _stripCppComments(raw);
          final baseName = cppFile.uri.pathSegments.last;

          if (RegExp(r'\bstd::vector\b').hasMatch(stripped)) {
            violations.add(
              '$baseName: contains `std::vector` (use `NoThrowBuffer` with `std::nothrow` under `-fno-exceptions`).',
            );
          }
          if (RegExp(r'\bstd::string\b').hasMatch(stripped)) {
            violations.add(
              '$baseName: contains `std::string` (use `NoThrowBuffer<char>` under `-fno-exceptions`).',
            );
          }
          if (RegExp(r'\bstd::call_once\b').hasMatch(stripped)) {
            violations.add(
              '$baseName: contains `std::call_once` (can throw `std::system_error`; use `std::atomic` instead).',
            );
          }
          if (RegExp(r'\bthrow\b').hasMatch(stripped)) {
            violations.add(
              '$baseName: contains `throw` statement under `-fno-exceptions`.',
            );
          }
          if (stripped.contains('std::memcpy') &&
              !raw.contains('<cstring>') &&
              !raw.contains('<string.h>')) {
            violations.add(
              '$baseName: uses `std::memcpy` without `#include <cstring>`.',
            );
          }

          // Check that every NDARRAY_EXPORT / FFI_PLUGIN_EXPORT function in foo.cpp is declared in foo.h
          final headerPath = cppFile.path.replaceFirst(RegExp(r'\.cpp$'), '.h');
          final headerFile = File(headerPath);
          if (headerFile.existsSync()) {
            final headerSource = _stripCppComments(
              headerFile.readAsStringSync(),
            );
            final exportRegex = RegExp(
              r'(?:NDARRAY_EXPORT|FFI_PLUGIN_EXPORT)\s+[A-Za-z0-9_*\s]+\s+([A-Za-z0-9_]+)\s*\(',
            );
            for (final match in exportRegex.allMatches(stripped)) {
              final fnName = match.group(1)!;
              if (!RegExp('\\b$fnName\\b').hasMatch(headerSource)) {
                violations.add(
                  '$baseName: exported function `$fnName` is missing from ${headerFile.uri.pathSegments.last}.',
                );
              }
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'C++ hook files must be strictly `-fno-exceptions` clean and '
              'declare all exported symbols in their header:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'All public top-level API declarations transitively exported by lib/ndarray.dart have Dartdoc comments',
      () {
        final entrypoint = File('${libDir.path}/ndarray.dart');
        final visited = <String>{};
        final exportedFiles = <(File, Set<String>?, Set<String>?)>[];

        void collectExports(
          File file, {
          Set<String>? showNames,
          Set<String>? hideNames,
        }) {
          final canonical = file.resolveSymbolicLinksSync();
          if (!visited.add('$canonical|$showNames|$hideNames')) return;
          exportedFiles.add((file, showNames, hideNames));

          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          for (final directive in parsed.unit.directives) {
            if (directive is ExportDirective) {
              final uriStr = directive.uri.stringValue;
              if (uriStr == null || uriStr.startsWith('package:')) continue;
              final resolved = File('${file.parent.path}/$uriStr');
              if (!resolved.existsSync()) continue;

              Set<String>? childShow = showNames;
              final childHide = <String>{...?hideNames};
              for (final combinator in directive.combinators) {
                if (combinator is ShowCombinator) {
                  final names = combinator.shownNames
                      .map((n) => n.name)
                      .toSet();
                  childShow = childShow == null
                      ? names
                      : childShow.intersection(names);
                } else if (combinator is HideCombinator) {
                  childHide.addAll(combinator.hiddenNames.map((n) => n.name));
                }
              }
              collectExports(
                resolved,
                showNames: childShow,
                hideNames: childHide,
              );
            }
          }
        }

        collectExports(entrypoint);
        expect(exportedFiles.length, greaterThan(20));

        final missingDocs = <String>[];

        for (final (file, showNames, hideNames) in exportedFiles) {
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          for (final decl in parsed.unit.declarations) {
            final name = switch (decl) {
              FunctionDeclaration(:final name) => name.lexeme,
              ClassDeclaration(:final namePart) => namePart.typeName.lexeme,
              EnumDeclaration(:final namePart) => namePart.typeName.lexeme,
              MixinDeclaration(:final name) => name.lexeme,
              GenericTypeAlias(:final name) => name.lexeme,
              TopLevelVariableDeclaration(:final variables) =>
                variables.variables.first.name.lexeme,
              _ => null,
            };
            if (name == null || name.startsWith('_')) continue;
            if (showNames != null && !showNames.contains(name)) continue;
            if (hideNames != null && hideNames.contains(name)) continue;

            final isInternalAnnotated = decl.metadata.any(
              (m) => m.name.name == 'internal',
            );
            if (isInternalAnnotated) continue;

            if (decl.documentationComment == null) {
              final line = parsed.lineInfo.getLocation(decl.offset).lineNumber;
              missingDocs.add(
                '${file.path}:$line — `$name` is missing /// dartdoc',
              );
            }
          }
        }

        expect(
          missingDocs,
          isEmpty,
          reason:
              'Every public top-level symbol transitively exported by lib/ndarray.dart must have a `///` dartdoc comment:\n'
              '${missingDocs.join('\n')}',
        );
      },
    );

    test(
      'Architecture & memory invariants: no cross-package src/ imports, no external .dataRaw, no pointer+offsetElements double-offset, no CellFlat+getIndex',
      () {
        final violations = <String>[];

        // 1. No cross-package package:<other>/src/ imports across workspace packages in pkgs/*/lib/
        if (pkgsDir.existsSync()) {
          final workspacePackages = pkgsDir
              .listSync()
              .whereType<Directory>()
              .map((d) => d.uri.pathSegments.where((s) => s.isNotEmpty).last)
              .toSet();
          for (final pkg in pkgsDir.listSync().whereType<Directory>()) {
            final pkgName = pkg.uri.pathSegments
                .where((s) => s.isNotEmpty)
                .last;
            for (final dartFile in _dartFilesIn(Directory('${pkg.path}/lib'))) {
              final lines = dartFile.readAsLinesSync();
              for (var i = 0; i < lines.length; i++) {
                final m = RegExp(
                  r'''^\s*(?:import|export)\s+['"]package:([^/]+)/src/''',
                ).firstMatch(lines[i]);
                if (m != null) {
                  final importedPkg = m.group(1)!;
                  if (importedPkg != pkgName &&
                      workspacePackages.contains(importedPkg)) {
                    violations.add(
                      '${dartFile.path}:${i + 1} — cross-package src/ import: `${lines[i].trim()}`',
                    );
                  }
                }
              }
            }
          }
        }

        // 2. Check ndarray/lib/ files
        for (final file in libFiles) {
          final isNdarrayCore = _posix(file.path).endsWith('/src/ndarray.dart');
          final isOperations = _posix(file.path).contains('/src/operations/');
          final lines = file.readAsLinesSync();

          for (var i = 0; i < lines.length; i++) {
            final line = lines[i];
            if (!isNdarrayCore && RegExp(r'\bdataRaw\b').hasMatch(line)) {
              violations.add(
                '${file.path}:${i + 1} — `.dataRaw` accessed outside ndarray.dart',
              );
            }
            if (isOperations &&
                line.contains('.pointer') &&
                line.contains('.offsetElements')) {
              violations.add(
                '${file.path}:${i + 1} — `.pointer` and `.offsetElements` on the same line (risk of double-offsetting)',
              );
            }
            if ((line.contains('getCellFlat') ||
                    line.contains('setCellFlat')) &&
                line.contains('getIndex')) {
              violations.add(
                '${file.path}:${i + 1} — `getCellFlat`/`setCellFlat` used with `iter.getIndex` (must use `getCellRaw`/`setCellRaw`)',
              );
            }
            if (isOperations && line.contains('.setRange(')) {
              violations.add(
                '${file.path}:${i + 1} — `.setRange(` used in operations/ (use NDArray views and `.copy()` instead)',
              );
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Architectural and memory access invariants violated:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'DType enum indices and native package release versions / recursive source hooks stay in sync',
      () {
        final indexingH = File(
          '${hookDir.path}/custom_indexing.h',
        ).readAsStringSync();
        final sortingH = File(
          '${hookDir.path}/custom_sorting.h',
        ).readAsStringSync();
        final expectedMacros = <DType, String>{
          DType.float64: 'DTYPE_FLOAT64',
          DType.float32: 'DTYPE_FLOAT32',
          DType.float16: 'DTYPE_FLOAT16',
          DType.bfloat16: 'DTYPE_BFLOAT16',
          DType.int64: 'DTYPE_INT64',
          DType.int32: 'DTYPE_INT32',
          DType.int16: 'DTYPE_INT16',
          DType.int8: 'DTYPE_INT8',
          DType.uint64: 'DTYPE_UINT64',
          DType.uint32: 'DTYPE_UINT32',
          DType.uint16: 'DTYPE_UINT16',
          DType.uint8: 'DTYPE_UINT8',
          DType.complex128: 'DTYPE_COMPLEX128',
          DType.complex64: 'DTYPE_COMPLEX64',
          DType.boolean: 'DTYPE_BOOLEAN',
        };

        expect(expectedMacros.length, equals(DType.values.length));
        for (final entry in expectedMacros.entries) {
          final idx = entry.key.index;
          final macro = entry.value;
          final pattern = RegExp('#define\\s+$macro\\s+$idx\\b');
          expect(
            pattern.hasMatch(indexingH) && pattern.hasMatch(sortingH),
            isTrue,
            reason:
                'Expected `#define $macro $idx` in custom_indexing.h and custom_sorting.h',
          );
        }

        // Check native packages (ndarray, openblas, pocketfft, symengine)
        if (pkgsDir.existsSync()) {
          for (final pkgName in [
            'ndarray',
            'openblas',
            'pocketfft',
            'symengine',
          ]) {
            final dir = Directory('${pkgsDir.path}/$pkgName');
            final hashesFile = File(
              '${dir.path}/lib/src/hook_helpers/hashes.dart',
            );
            if (!hashesFile.existsSync()) continue;

            final pubspec = File('${dir.path}/pubspec.yaml').readAsStringSync();
            final pubVersion = RegExp(
              r'^version:\s*(\S+)',
              multiLine: true,
            ).firstMatch(pubspec)?.group(1);
            expect(
              pubVersion,
              isNotNull,
              reason: '$pkgName: pubspec.yaml must define `version:`.',
            );
            final changelogFile = File('${dir.path}/CHANGELOG.md');
            if (changelogFile.existsSync()) {
              final changelog = changelogFile.readAsStringSync();
              final topChangelogVersion = RegExp(
                r'^##\s+(\S+)',
                multiLine: true,
              ).firstMatch(changelog)?.group(1);
              expect(
                topChangelogVersion,
                equals(pubVersion),
                reason:
                    '$pkgName: top CHANGELOG.md version (`$topChangelogVersion`) must match pubspec.yaml version (`$pubVersion`).',
              );
            }
            final hashesTxt = hashesFile.readAsStringSync();
            final tagVersion = RegExp(
              r"const\s+version\s*=\s*'artifacts-v([^']+)';",
            ).firstMatch(hashesTxt)?.group(1);
            expect(
              tagVersion,
              isNotNull,
              reason:
                  '$pkgName: hashes.dart must define `const version = \'artifacts-v<version>\';`.',
            );
            final pinnedSourceHash = RegExp(
              r"const\s+nativeSourceHash\s*=\s*'([0-9a-f]{64})';",
            ).firstMatch(hashesTxt)?.group(1);
            expect(
              pinnedSourceHash,
              isNotNull,
              reason:
                  '$pkgName: hashes.dart must define `const nativeSourceHash = \'<sha256>\';`.',
            );

            // Hash inputs in hook/ must only be top-level tracked files (never recursive).
            expect(
              hashesTxt.contains('listSync(recursive: true)'),
              isFalse,
              reason:
                  '$pkgName: nativeSourceFiles in hashes.dart must not use `listSync(recursive: true)` '
                  'so downloaded or untracked subdirectories under hook/ cannot pollute nativeSourceHash.',
            );
            final subDirs = Directory(
              '${dir.path}/hook',
            ).listSync().whereType<Directory>().toList();
            expect(
              subDirs,
              isEmpty,
              reason:
                  '$pkgName: hook/ must not contain subdirectories (${subDirs.map((d) => d.path).toList()}); '
                  'store downloaded third-party sources in outputDirectoryShared.',
            );
          }
        }
      },
    );

    test(
      'Zero duplicate @ffi.Native external declarations across binding files (S1)',
      () {
        final bindingFiles = [
          File('${libDir.path}/src/ndarray_bindings.dart'),
          File('${libDir.path}/src/ndarray_extensions_bindings.dart'),
        ];
        final seen = <String, String>{};
        final duplicates = <String>[];
        final structByValueViolations = <String>[];

        for (final file in bindingFiles) {
          if (!file.existsSync()) continue;
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          final baseName = file.uri.pathSegments.last;
          for (final decl in parsed.unit.declarations) {
            if (decl is FunctionDeclaration && decl.externalKeyword != null) {
              final name = decl.name.lexeme;
              final line = parsed.lineInfo.getLocation(decl.offset).lineNumber;
              final loc = '$baseName:$line';
              if (seen.containsKey(name)) {
                duplicates.add(
                  '`$name` declared at both ${seen[name]} and $loc',
                );
              } else {
                seen[name] = loc;
              }
              final retType = decl.returnType?.toSource() ?? '';
              if (retType == 'cpx_t' || retType == 'cpx_f_t') {
                structByValueViolations.add(
                  '$loc: `$name` returns Struct `$retType` by value (unsupported by dart2wasm FFI; use `void` with an `ffi.Pointer<$retType> out` parameter)',
                );
              }
              final params =
                  decl.functionExpression.parameters?.parameters ?? const [];
              for (final param in params) {
                final paramSrc = param.toSource();
                if (RegExp(r'\bcpx_(?:f_)?t\b').hasMatch(paramSrc) &&
                    !paramSrc.contains('Pointer<')) {
                  structByValueViolations.add(
                    '$loc: `$name` accepts Struct parameter `$paramSrc` by value (unsupported by dart2wasm FFI; pass via `ffi.Pointer<...>`)',
                  );
                }
              }
            }
          }
        }

        expect(
          duplicates,
          isEmpty,
          reason:
              'Duplicate external @ffi.Native declarations risk signature drift:\n'
              '${duplicates.join('\n')}',
        );
        expect(
          structByValueViolations,
          isEmpty,
          reason:
              '@ffi.Native functions must not pass or return Structs by value (dart2wasm WasmFfiNativeTransformer crashes on Struct-by-value):\n'
              '${structByValueViolations.join('\n')}',
        );
      },
    );

    test(
      'ScratchArena.getStridedBuffer segment bounds and integer floordiv error checks (S6)',
      () {
        final violations = <String>[];

        for (final file in libFiles) {
          final content = file.readAsStringSync();
          final lines = content.split('\n');

          // 1. Check getStridedBuffer(ndim, [segments]) vs cBuffer + ndim * k
          final stridedDeclRegex = RegExp(
            r'final\s+(\w+)\s*=\s*ScratchArena\.getStridedBuffer\(\s*(\w+)(?:\s*,\s*(\d+))?\s*\)',
          );
          for (var i = 0; i < lines.length; i++) {
            final m = stridedDeclRegex.firstMatch(lines[i]);
            if (m != null) {
              final bufVar = m.group(1)!;
              final ndimVar = m.group(2)!;
              final segments = int.parse(m.group(3) ?? '3');
              final endLine = (i + 60 < lines.length) ? i + 60 : lines.length;
              final window = lines.sublist(i, endLine).join('\n');
              final offsetRegex = RegExp(
                '$bufVar\\s*\\+\\s*$ndimVar\\s*\\*\\s*(\\d+)',
              );
              for (final om in offsetRegex.allMatches(window)) {
                final k = int.parse(om.group(1)!);
                if (k >= segments) {
                  violations.add(
                    '${file.path}:${i + 1} — `$bufVar + $ndimVar * $k` exceeds allocated segments ($segments) in `getStridedBuffer`.',
                  );
                }
              }
            }
          }

          // 2. Every file invoking v_floordiv_int* or s_floordiv_int* must check get_and_reset_division_error()
          if (!file.path.endsWith('ndarray_bindings.dart') &&
              RegExp(r'\b[vs]_floordiv_int').hasMatch(content)) {
            if (!content.contains('get_and_reset_division_error()')) {
              violations.add(
                '${file.path} — calls `v_floordiv_int*` / `s_floordiv_int*` without checking `get_and_reset_division_error()`.',
              );
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Strided scratch buffer segment or integer division error check violation:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'C++ hook sources use std::nothrow on all heap allocations and avoid std::stable_sort/std::map/iostream/printf (S7)',
      () {
        final cppAndHeaderFiles = hookDir
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.cpp') || f.path.endsWith('.h'))
            .toList();
        final violations = <String>[];

        for (final file in cppAndHeaderFiles) {
          final raw = file.readAsStringSync();
          final stripped = _stripCppComments(raw);
          final baseName = file.uri.pathSegments.last;

          // Check raw `new` without `(std::nothrow)`
          for (final m in RegExp(r'\bnew\b([^\n;]*)').allMatches(stripped)) {
            final tail = m.group(1)!;
            if (!tail.contains('nothrow')) {
              violations.add(
                '$baseName — raw `new` without `(std::nothrow)`: `new$tail`',
              );
            }
          }

          if (RegExp(
            r'\bstd::(?:unordered_)?(?:map|set)\b',
          ).hasMatch(stripped)) {
            violations.add(
              '$baseName — contains `std::map`/`std::set` (throws `std::bad_alloc` under `-fno-exceptions`).',
            );
          }
          if (raw.contains('#include <iostream>')) {
            violations.add(
              '$baseName — includes `<iostream>` (adds static constructors and I/O bloat).',
            );
          }
          if (RegExp(
            r'\b(?:printf|std::cout|std::cerr)\b',
          ).hasMatch(stripped)) {
            violations.add(
              '$baseName — contains `printf`/`std::cout`/`std::cerr` in FFI library.',
            );
          }
          for (final m in RegExp(
            r'\bstd::(?:fmodf|floorf|ceilf|fabsf|sqrtf|sinf|cosf|tanf|asinf|acosf|atanf|atan2f|sinhf|coshf|tanhf|expf|logf|log10f|powf|ldexpf|frexpf|modff|rintf|hypotf|copysignf)\b',
          ).allMatches(stripped)) {
            violations.add(
              '$baseName — contains non-portable `${m.group(0)}` (not in `namespace std` on all libstdc++ versions); use the overloaded `std::` name without the `f` suffix.',
            );
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'C++ `-fno-exceptions` / heap / std:: math portability discipline violations:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'C++ hook sources use 64-bit file offsets and avoid 32-bit long declarations (LLP64 safe)',
      () {
        final cppAndHeaderFiles = hookDir
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.cpp') || f.path.endsWith('.h'))
            .toList();
        final violations = <String>[];

        for (final file in cppAndHeaderFiles) {
          final raw = file.readAsStringSync();
          final stripped = _stripCppComments(raw);
          final codeOnly = stripped.replaceAll(
            RegExp(r'"(?:\\.|[^"\\])*"'),
            '""',
          );
          final baseName = file.uri.pathSegments.last;

          // Check for ftell( and fseek(
          for (final m in RegExp(
            r'\b(fseek|ftell)\s*\(',
          ).allMatches(codeOnly)) {
            violations.add(
              '$baseName — contains 32-bit `${m.group(1)}(`, require 64-bit npz_fseek64/npz_ftell64 or _fseeki64/ftello.',
            );
          }

          // Check for bare `long` (allow `long long` and `unsigned long long`)
          final bareLongRegex = RegExp(r'(?<!\blong\s+)\blong\b(?!\s+long\b)');
          final lines = codeOnly.split('\n');
          for (var i = 0; i < lines.length; i++) {
            final line = lines[i];
            if (bareLongRegex.hasMatch(line)) {
              violations.add(
                '$baseName:${i + 1} — contains bare `long` declaration/cast (32-bit on Windows LLP64): `${line.trim()}`',
              );
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'C++ 64-bit file offset / LLP64 integer width violations:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'nativeSourceHash matches the current hook/ sources only if they are unchanged since the release tag',
      () {
        // The pin records the hook/ sources that the prebuilt [version]
        // binaries were built from. The build hook falls back to building from
        // source when the current sources hash differently, so editing the pin
        // to match unreleased sources makes consumers download stale binaries.
        // The pin must only be written by
        // `dart tool/regenerate_hashes.dart <release-tag>`.
        final tagCheck = Process.runSync('git', [
          'rev-parse',
          '--verify',
          '--quiet',
          'refs/tags/$version',
        ], workingDirectory: pkgRoot.path);
        if (tagCheck.exitCode != 0) {
          markTestSkipped(
            'Release tag $version is not available locally; run `git fetch --tags`.',
          );
          return;
        }
        final diff = Process.runSync('git', [
          'diff',
          '--quiet',
          version,
          '--',
          for (final extension in ['dart', 'c', 'cpp', 'h', 'def'])
            ':(glob)hook/*.$extension',
        ], workingDirectory: pkgRoot.path);
        expect(
          diff.exitCode,
          anyOf(0, 1),
          reason: 'git diff failed: ${diff.stderr}',
        );
        final sourcesChangedSinceRelease = diff.exitCode == 1;
        final pinMatchesCurrentSources =
            nativeSourceHash == computeNativeSourceHash(pkgRoot.uri);
        expect(
          pinMatchesCurrentSources,
          !sourcesChangedSinceRelease,
          reason: sourcesChangedSinceRelease
              ? 'hook/ sources changed since release $version, but '
                    'nativeSourceHash claims they match the prebuilt binaries. '
                    'That disables the build-from-source fallback and ships '
                    'stale binaries. Keep the pin, or cut a new release and run '
                    '`dart tool/regenerate_hashes.dart <tag>`.'
              : 'hook/ sources are unchanged since release $version, but '
                    'nativeSourceHash does not match them. Regenerate it with '
                    '`dart tool/regenerate_hashes.dart $version`.',
        );
      },
    );

    test(
      'Public functions with an `out` parameter use a named parameter `{NDArray? out}` and BinaryOp/UnaryOp enums are exhaustively dispatched (S2 & S9)',
      () {
        final violations = <String>[];

        // 1. All public functions in lib/src/operations/ with a parameter named `out` must declare it as a named parameter, and the file must validate `out` via `validateOutBuffer` (or delegate to unaryUfunc/binaryUfunc)
        for (final file in libFiles) {
          if (!_posix(file.path).contains('/src/operations/')) continue;
          final rawContent = file.readAsStringSync();
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          var hasPublicOutParam = false;
          for (final decl in parsed.unit.declarations) {
            if (decl is FunctionDeclaration) {
              final fnName = decl.name.lexeme;
              if (fnName.startsWith('_') || fnName == 'where') continue;
              final params = decl.functionExpression.parameters?.parameters;
              if (params == null) continue;
              for (final p in params) {
                if (p.name?.lexeme == 'out') {
                  hasPublicOutParam = true;
                  if (!p.isNamed) {
                    final line = parsed.lineInfo
                        .getLocation(p.offset)
                        .lineNumber;
                    violations.add(
                      '${file.path}:$line — `$fnName` declares `out` as a positional parameter instead of a named parameter.',
                    );
                  }
                }
              }
            }
          }
          if (hasPublicOutParam &&
              !rawContent.contains('validateOutBuffer') &&
              !rawContent.contains('unaryUfunc') &&
              !rawContent.contains('binaryUfunc')) {
            violations.add(
              '${file.path} — declares public function(s) with `out` parameter without calling `validateOutBuffer(out)`.',
            );
          }
        }

        // 2. Every reducible BinaryOp and every UnaryOp in binary_op.dart is dispatched in ufunc_methods.dart
        final binOpFile = File(
          '${libDir.path}/src/operations/math/binary_op.dart',
        );
        final ufuncMethodsTxt = File(
          '${libDir.path}/src/operations/math/ufunc_methods.dart',
        ).readAsStringSync();
        for (final op in BinaryOp.values.where((o) => o.isReducible)) {
          if (!ufuncMethodsTxt.contains('BinaryOp.${op.name}')) {
            violations.add(
              'BinaryOp.${op.name} (isReducible: true) is not dispatched in ufunc_methods.dart',
            );
          }
        }
        final binParsed = parseFile(
          path: _native(binOpFile.path),
          featureSet: featureSet,
          throwIfDiagnostics: false,
        );
        for (final decl in binParsed.unit.declarations) {
          if (decl is EnumDeclaration &&
              decl.namePart.typeName.lexeme == 'UnaryOp') {
            for (final c in decl.body.constants) {
              final cName = c.name.lexeme;
              if (!ufuncMethodsTxt.contains('UnaryOp.$cName')) {
                violations.add(
                  'UnaryOp.$cName is declared in binary_op.dart but not dispatched in ufunc_methods.dart',
                );
              }
            }
          }
        }

        // 3. Zero-violation ratchets: no NDArray<double|int|num|bool|Object|dynamic>, no print( in lib/, no solo_test in test/
        final badTypeGeneric = RegExp(
          r'\bNDArray<\s*(?:double|int|num|bool|Object|dynamic)\s*>',
        );
        for (final file in libFiles) {
          final lines = file.readAsLinesSync();
          for (var i = 0; i < lines.length; i++) {
            final line = lines[i];
            if (line.trimLeft().startsWith('//')) continue;
            if (badTypeGeneric.hasMatch(line)) {
              violations.add(
                '${file.path}:${i + 1} — uses Dart primitive type parameter on NDArray instead of DataType marker (`Float64`, `Int64`, etc.): `${line.trim()}`',
              );
            }
            if (RegExp(r'\bprint\s*\(').hasMatch(line)) {
              violations.add(
                '${file.path}:${i + 1} — `print(...)` statement in library code.',
              );
            }
          }
        }

        final testFiles = _dartFilesIn(Directory('${pkgRoot.path}/test'));
        for (final file in testFiles) {
          if (file.path.endsWith('codebase_invariants_test.dart')) continue;
          final content = file.readAsStringSync();
          if (RegExp(r'\bsolo_test\s*\(').hasMatch(content) ||
              RegExp(r'\bsolo_group\s*\(').hasMatch(content)) {
            violations.add(
              '${file.path} — contains `solo_test` or `solo_group`.',
            );
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'API signature, BinaryOp enum parity, or code hygiene ratchet violated:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'Resolved Semantic AST (DartType & Element) Invariants: exportNamespace type-closure, class modifiers/member dartdocs, receiver-type-aware NDArray.toList()/NDArray.data bans, ScratchArena.allocate<T> vs sizeOf<U> DartType equality, and zero dead extension bindings',
      () async {
        final resolvedLibPath = _native(libDir.resolveSymbolicLinksSync());
        final collection = AnalysisContextCollection(
          includedPaths: [resolvedLibPath],
        );
        final session = collection.contextFor(resolvedLibPath).currentSession;

        final libResult = await session.getResolvedLibrary(
          _native('$resolvedLibPath/ndarray.dart'),
        );
        expect(libResult, isA<ResolvedLibraryResult>());
        final exportNames = (libResult as ResolvedLibraryResult)
            .element
            .exportNamespace
            .definedNames2;
        expect(exportNames.length, greaterThan(350));

        final violations = <String>[];

        void checkNoRawNdarray(DartType type, String context) {
          if (type is InterfaceType) {
            if (type.element.name == 'NDArray' &&
                type.typeArguments.first is DynamicType) {
              violations.add(
                '$context — uses raw `NDArray<dynamic>` (`${type.getDisplayString()}`); specify `<T extends DTypeTag>` or a concrete `DTypeTag`.',
              );
            }
            for (final arg in type.typeArguments) {
              checkNoRawNdarray(arg, context);
            }
          } else if (type is RecordType) {
            for (final f in type.positionalFields) {
              checkNoRawNdarray(f.type, context);
            }
            for (final f in type.namedFields) {
              checkNoRawNdarray(f.type, context);
            }
          } else if (type is FunctionType) {
            checkNoRawNdarray(type.returnType, context);
            for (final p in type.formalParameters) {
              checkNoRawNdarray(p.type, context);
            }
          }
        }

        void checkNoPositionalRecordReturn(DartType type, String context) {
          if (type is RecordType) {
            if (type.positionalFields.isNotEmpty) {
              violations.add(
                '$context — returns a record with positional fields (`${type.getDisplayString()}`); use named record fields instead.',
              );
            }
            for (final f in type.namedFields) {
              checkNoPositionalRecordReturn(f.type, context);
            }
          } else if (type is InterfaceType &&
              (type.isDartAsyncFuture || type.isDartAsyncFutureOr)) {
            for (final arg in type.typeArguments) {
              checkNoPositionalRecordReturn(arg, context);
            }
          }
        }

        // 1. Inspect resolved exportNamespace of package:ndarray/ndarray.dart
        for (final entry in exportNames.entries) {
          final name = entry.key;
          final el = entry.value;

          if (el.metadata.annotations.any((a) => a.isInternal)) {
            violations.add(
              'Exported symbol `$name` (${el.kind.displayName}) is annotated `@internal`.',
            );
          }

          if (el is ExecutableElement) {
            if (el.returnType is DynamicType && name != 'where') {
              violations.add(
                'Exported function `$name` returns untyped `dynamic`.',
              );
            }
            checkNoRawNdarray(el.returnType, 'Exported `$name` return type');
            checkNoPositionalRecordReturn(
              el.returnType,
              'Exported `$name` return type',
            );
            for (final p in el.formalParameters) {
              if (p.type is DynamicType && name != 'where') {
                violations.add(
                  'Exported `$name` parameter `${p.name}` uses untyped `dynamic`; use a generic type parameter or `Object`/`Object?`.',
                );
              }
              checkNoRawNdarray(
                p.type,
                'Exported `$name` parameter `${p.name}`',
              );
            }
          } else if (el is ClassElement) {
            if (!el.isFinal && !el.isSealed && !el.isAbstract && !el.isBase) {
              violations.add(
                'Exported class `${el.name}` must be marked `final`, `sealed`, `abstract`, or `base`.',
              );
            }
            for (final m in [...el.methods, ...el.getters]) {
              if (m.isPrivate || m.firstFragment.nameOffset == null) continue;
              if (m.metadata.annotations.any(
                (a) => a.isInternal || a.isOverride,
              )) {
                continue;
              }
              if (m.documentationComment == null) {
                violations.add(
                  'Public member `${el.name}.${m.name}` is missing `///` dartdoc.',
                );
              }
              checkNoRawNdarray(
                m.returnType,
                'Member `${el.name}.${m.name}` return type',
              );
              checkNoPositionalRecordReturn(
                m.returnType,
                'Member `${el.name}.${m.name}` return type',
              );
              for (final p in m.formalParameters) {
                if (p.type is DynamicType) {
                  violations.add(
                    'Member `${el.name}.${m.name}` parameter `${p.name}` uses untyped `dynamic`; use a generic type parameter or `Object`/`Object?`.',
                  );
                }
                checkNoRawNdarray(
                  p.type,
                  'Member `${el.name}.${m.name}` parameter `${p.name}`',
                );
              }
            }
            if (!el.isSealed && !el.isAbstract) {
              for (final c in el.constructors) {
                if (c.isPrivate || c.isOriginImplicitDefault) continue;
                if (c.metadata.annotations.any((a) => a.isInternal)) continue;
                if (c.documentationComment == null) {
                  final cName =
                      (c.name == null || c.name == 'new' || c.name!.isEmpty)
                      ? el.name
                      : '${el.name}.${c.name}';
                  violations.add(
                    'Public constructor `$cName` is missing `///` dartdoc.',
                  );
                }
              }
            }
          }
        }

        // 2. Collect all @ffi.Native external functions in ndarray_extensions_bindings.dart
        final extBindingsRes = await session.getResolvedUnit(
          _native('$resolvedLibPath/src/ndarray_extensions_bindings.dart'),
        );
        final extFunctions = <ExecutableElement>{};
        if (extBindingsRes is ResolvedUnitResult) {
          for (final d in extBindingsRes.unit.declarations) {
            if (d is FunctionDeclaration && d.externalKeyword != null) {
              final el = d.declaredFragment?.element;
              if (el != null) extFunctions.add(el);
            }
          }
        }
        final usedExtFunctions = <ExecutableElement>{};

        // 3. Walk resolved AST of every implementation file in lib/
        for (final file in libFiles) {
          if (file.path.endsWith('ndarray_bindings.dart')) continue;
          final resolvedFile = _native(file.resolveSymbolicLinksSync());
          final unitRes = await session.getResolvedUnit(resolvedFile);
          if (unitRes is! ResolvedUnitResult) continue;

          final visitor = _ResolvedSemanticVisitor(
            file.path,
            unitRes.lineInfo,
            usedExtFunctions,
          );
          unitRes.unit.accept(visitor);
          violations.addAll(visitor.violations);
        }

        final unusedExt = extFunctions.difference(usedExtFunctions);
        for (final u in unusedExt) {
          violations.add(
            'ndarray_extensions_bindings.dart — unused `@ffi.Native` binding `${u.name}`.',
          );
        }

        // 4. Verify operation_contracts_test.dart covers all BinaryOp & UnaryOp operations and branch coverage tool exists
        final contractsFile = File(
          '${pkgRoot.path}/test/meta/operation_contracts_test.dart',
        );
        final contractsSrc = contractsFile.readAsStringSync();
        const opAliasMap = <String, String>{
          'positive': 'add',
          'exp2': 'exp',
          'cbrt': 'sqrt',
          'signbit': 'sign',
          'spacing': 'abs',
        };
        for (final op in BinaryOp.values) {
          final fnName = opAliasMap[op.name] ?? op.name;
          if (!RegExp('\\b$fnName\\b').hasMatch(contractsSrc)) {
            violations.add(
              'BinaryOp.${op.name} (`$fnName`) is not exercised in test/meta/operation_contracts_test.dart',
            );
          }
        }
        for (final op in UnaryOp.values) {
          final fnName = opAliasMap[op.name] ?? op.name;
          if (!RegExp('\\b$fnName\\b').hasMatch(contractsSrc)) {
            violations.add(
              'UnaryOp.${op.name} (`$fnName`) is not exercised in test/meta/operation_contracts_test.dart',
            );
          }
        }
        if (!File(
          '${pkgRoot.path}/tool/check_branch_coverage.dart',
        ).existsSync()) {
          violations.add('Missing tool/check_branch_coverage.dart');
        }

        // 5. Single-slot projection interfaces (*Of<R>), non-generic capability markers,
        // and DTypeSpec table invariants (Rule 2).
        const kProjectionInterfaceNames = <String>{
          'RealOf',
          'ElementOf',
          'RealFloatOf',
          'ComplexOf',
          'InexactOf',
          'AccumulatorOf',
          'DoublePrecisionOf',
          'DivideOf',
        };
        const allowListedTwoProjectionFunctions = <String>{
          'slogdet',
          'svd',
          'eigh',
        };
        const runtimeDispatchedUfuncOrMultiInputOps = <String>{
          'lstsq',
          'average',
          'binaryUfunc',
          'outerUfunc',
          'unaryUfunc',
        };

        final bitwiseEl = exportNames['BitwiseDType'];
        final integerEl = exportNames['IntegerDType'];
        final dtypeSpecEl = exportNames['DTypeSpec'];
        expect(bitwiseEl, isA<ClassElement>());
        expect(integerEl, isA<ClassElement>());
        expect(dtypeSpecEl, isA<ClassElement>());
        expect(
          (bitwiseEl as ClassElement).typeParameters,
          isEmpty,
          reason: 'BitwiseDType must have zero type parameters.',
        );
        expect(
          (integerEl as ClassElement).typeParameters,
          isEmpty,
          reason: 'IntegerDType must have zero type parameters.',
        );

        final dtypeSpecInterfaces = (dtypeSpecEl as ClassElement).interfaces
            .map((i) => i.element.name)
            .toSet();
        expect(
          dtypeSpecInterfaces,
          containsAll(kProjectionInterfaceNames),
          reason: 'DTypeSpec must implement all 8 *Of projection interfaces.',
        );

        for (final projName in kProjectionInterfaceNames) {
          final projEl = exportNames[projName];
          expect(
            projEl,
            isA<ClassElement>(),
            reason: 'Expected exported projection interface `$projName`.',
          );
          final cls = projEl as ClassElement;
          expect(
            cls.isAbstract && cls.isInterface,
            isTrue,
            reason: '`$projName` must be an `abstract interface class`.',
          );
          expect(
            cls.typeParameters.length,
            equals(1),
            reason: '`$projName` must declare exactly 1 type parameter.',
          );
          expect(
            cls.interfaces.any((i) => i.element.name == 'DTypeTag'),
            isTrue,
            reason: '`$projName` must implement `DTypeTag`.',
          );
          if (projName != 'ElementOf') {
            expect(
              cls.typeParameters.single.bound?.element?.name,
              equals('DTypeTag'),
              reason:
                  '`$projName` type parameter must be bounded by `DTypeTag`.',
            );
          }
        }

        const expectedBitwiseSupertypes = <String>{
          'DTypeTag',
          'RealFloatOf<Float64>',
          'ComplexOf<Complex128>',
          'InexactOf<Float64>',
          'DoublePrecisionOf<Float64>',
          'DivideOf<Float64>',
        };
        final bitwiseSupertypes = bitwiseEl.allSupertypes
            .map((t) => t.getDisplayString())
            .toSet();
        expect(
          bitwiseSupertypes,
          containsAll(expectedBitwiseSupertypes),
          reason: 'BitwiseDType.allSupertypes must include pinned projections.',
        );
        final integerSupertypes = integerEl.allSupertypes
            .map((t) => t.getDisplayString())
            .toSet();
        expect(
          integerSupertypes,
          containsAll({
            ...expectedBitwiseSupertypes,
            'BitwiseDType',
            'ElementOf<int>',
          }),
          reason:
              'IntegerDType.allSupertypes must include BitwiseDType projections and ElementOf<int>.',
        );

        void collectTypeParams(
          DartType? type,
          Set<TypeParameterElement> target,
        ) {
          if (type == null) return;
          if (type is TypeParameterType) {
            target.add(type.element);
          } else if (type is InterfaceType) {
            for (final arg in type.typeArguments) {
              collectTypeParams(arg, target);
            }
          } else if (type is RecordType) {
            for (final f in type.positionalFields) {
              collectTypeParams(f.type, target);
            }
            for (final f in type.namedFields) {
              collectTypeParams(f.type, target);
            }
          } else if (type is FunctionType) {
            collectTypeParams(type.returnType, target);
            for (final p in type.formalParameters) {
              collectTypeParams(p.type, target);
            }
          }
        }

        bool isOutParameter(FormalParameterElement p) {
          final pName = p.name ?? '';
          return p.isNamed &&
              (pName == 'out' ||
                  (pName.startsWith('out') &&
                      pName.length > 3 &&
                      pName[3].toUpperCase() == pName[3]));
        }

        bool isDirectlyDeterminedByInput(
          DartType type,
          TypeParameterElement tp,
        ) {
          if (type is InterfaceType) {
            final elName = type.element.name;
            if ((elName == 'NDArray' ||
                    elName == 'DType' ||
                    elName == 'NDIter' ||
                    elName == 'NDEnumerate' ||
                    elName == 'LstsqResult') &&
                type.typeArguments.length == 1) {
              final arg = type.typeArguments.single;
              if (arg is TypeParameterType && arg.element == tp) {
                return true;
              }
            }
            if ((elName == 'List' || elName == 'Iterable') &&
                type.typeArguments.length == 1) {
              return isDirectlyDeterminedByInput(type.typeArguments.single, tp);
            }
          } else if (type is RecordType) {
            return type.positionalFields.any(
                  (f) => isDirectlyDeterminedByInput(f.type, tp),
                ) ||
                type.namedFields.any(
                  (f) => isDirectlyDeterminedByInput(f.type, tp),
                );
          } else if (type is FunctionType) {
            final ret = type.returnType;
            if (ret is TypeParameterType && ret.element == tp) {
              return true;
            }
          }
          return false;
        }

        bool isBoundThroughProjection(
          TypeParameterElement targetTp,
          List<TypeParameterElement> allTypeParams,
          List<DartType> nonOutInputTypes, {
          Set<TypeParameterElement>? visited,
        }) {
          final seen = visited ?? <TypeParameterElement>{};
          if (!seen.add(targetTp)) return false;

          // Form B: input parameter is NDArray<XOf<R>>
          for (final inputType in nonOutInputTypes) {
            if (inputType is InterfaceType &&
                inputType.element.name == 'NDArray' &&
                inputType.typeArguments.length == 1) {
              final inner = inputType.typeArguments.single;
              if (inner is InterfaceType &&
                  kProjectionInterfaceNames.contains(inner.element.name) &&
                  inner.typeArguments.length == 1) {
                final projArg = inner.typeArguments.single;
                if (projArg is TypeParameterType &&
                    projArg.element == targetTp) {
                  return true;
                }
              }
            }
          }

          // Form A: another type parameter T has bound XOf<R> or SelfOf<XOf<R>> (and T is determined by input or chained projection)
          for (final tp in allTypeParams) {
            var bound = tp.bound;
            while (bound is InterfaceType &&
                bound.element.name == 'SelfOf' &&
                bound.typeArguments.length == 1) {
              bound = bound.typeArguments.single;
            }
            if (bound is InterfaceType &&
                kProjectionInterfaceNames.contains(bound.element.name) &&
                bound.typeArguments.length == 1) {
              final projArg = bound.typeArguments.single;
              if (projArg is TypeParameterType && projArg.element == targetTp) {
                final tpFromInput = nonOutInputTypes.any(
                  (t) => isDirectlyDeterminedByInput(t, tp),
                );
                if (tpFromInput ||
                    isBoundThroughProjection(
                      tp,
                      allTypeParams,
                      nonOutInputTypes,
                      visited: seen,
                    )) {
                  return true;
                }
              }
            }
          }
          return false;
        }

        final verifiedProjectingFunctions = <String>{};
        final verifiedProjectingExtensions = <String>{};

        bool isAnySpecBound(TypeParameterElement tp) {
          final bound = tp.bound;
          if (bound is! InterfaceType) return false;
          return bound.alias?.element.name == 'AnySpec' ||
              bound.getDisplayString() ==
                  'DTypeSpec<DTypeTag, dynamic, DTypeTag, DTypeTag, DTypeTag, DTypeTag, DTypeTag, DTypeTag>';
        }

        final runtimeDTypedResultFunctions = <String>{};
        for (final entry in exportNames.entries) {
          final name = entry.key;
          final el = entry.value;
          if (el is ExecutableElement && el.typeParameters.isNotEmpty) {
            if (allowListedTwoProjectionFunctions.contains(name)) {
              continue;
            }
            final resultTypeParams = <TypeParameterElement>{};
            collectTypeParams(el.returnType, resultTypeParams);
            final nonOutInputTypes = <DartType>[];
            for (final p in el.formalParameters) {
              if (isOutParameter(p)) {
                collectTypeParams(p.type, resultTypeParams);
              } else {
                nonOutInputTypes.add(p.type);
              }
            }
            for (final tp in el.typeParameters) {
              if (!resultTypeParams.contains(tp)) continue;
              // Dependent `Out extends T` parameters are validated by 6c.
              if (tp.bound is TypeParameterType) continue;
              final direct = nonOutInputTypes.any(
                (t) => isDirectlyDeterminedByInput(t, tp),
              );
              if (direct) continue;
              if (!runtimeDispatchedUfuncOrMultiInputOps.contains(name) &&
                  isBoundThroughProjection(
                    tp,
                    el.typeParameters,
                    nonOutInputTypes,
                  )) {
                verifiedProjectingFunctions.add(name);
              } else if (isAnySpecBound(tp)) {
                // The result dtype is only known at run time (choose,
                // multiDot, lstsq, average, the generic ufunc entry points):
                // defaulting `R` to `AnySpec` keeps the result usable by every
                // other operation while still inferring a concrete `R` from
                // `out:`.
                runtimeDTypedResultFunctions.add(name);
              } else {
                violations.add(
                  'Exported function `$name`: result/out type parameter `${tp.name}` is not directly determined by an input parameter (`NDArray<${tp.name}>`, `List<NDArray<${tp.name}>>`, `DType<${tp.name}>`), is not bound through a `*Of<${tp.name}>` projection interface, and is not bounded by `AnySpec` for a run-time-determined result dtype.',
                );
              }
            }
          } else if (el is ExtensionElement && el.typeParameters.isNotEmpty) {
            final extName = el.name ?? name;
            for (final m in [...el.methods, ...el.getters]) {
              if (m.isPrivate) continue;
              if (extName == 'UfuncNDArrayExtension' && m.name == 'outer') {
                // `outer<R>` dispatches on `op` at run time; its result
                // parameter must default to `AnySpec` like `outerUfunc`.
                if (!m.typeParameters.every(isAnySpecBound)) {
                  violations.add(
                    'Extension method `$extName.outer` must bound its result type parameter by `AnySpec`.',
                  );
                }
                continue;
              }
              final allTypeParams = [...el.typeParameters, ...m.typeParameters];
              final resultTypeParams = <TypeParameterElement>{};
              collectTypeParams(m.returnType, resultTypeParams);
              final nonOutInputTypes = <DartType>[el.extendedType];
              for (final p in m.formalParameters) {
                if (isOutParameter(p)) {
                  collectTypeParams(p.type, resultTypeParams);
                } else {
                  nonOutInputTypes.add(p.type);
                }
              }
              for (final tp in allTypeParams) {
                if (!resultTypeParams.contains(tp)) continue;
                final direct = nonOutInputTypes.any(
                  (t) => isDirectlyDeterminedByInput(t, tp),
                );
                if (direct) continue;
                if (isBoundThroughProjection(
                  tp,
                  allTypeParams,
                  nonOutInputTypes,
                )) {
                  verifiedProjectingExtensions.add(extName);
                } else {
                  violations.add(
                    'Exported extension `$extName.${m.name}`: result/out type parameter `${tp.name}` is not directly determined by the receiver/input and is not bound through a `*Of<${tp.name}>` projection interface.',
                  );
                }
              }
            }
          }
        }

        // 6. Same-dtype binary operations must tie both inputs to a shared type parameter
        // bounded by `SelfOf<...>`, while binary `*As` functions must accept independent `<Ta, Tb, R>` type parameters.
        const sameDTypeBinaryOps = <String>{
          'add',
          'subtract',
          'multiply',
          'divide',
          'floorDivide',
          'remainder',
          'fmod',
          'divmod',
          'power',
          'floatPower',
          'minimum',
          'maximum',
          'fmin',
          'fmax',
          'heaviside',
          'copySign',
          'atan2',
          'hypot',
          'logaddexp',
          'logaddexp2',
          'gcd',
          'lcm',
          'logicalAnd',
          'logicalOr',
          'logicalXor',
          'bitwiseAnd',
          'bitwiseOr',
          'bitwiseXor',
          'leftShift',
          'rightShift',
          'matmul',
          'dot',
          'tensordot',
          'inner',
          'vdot',
          'kron',
          'outer',
          'cross',
          'polyval',
          'polyfit',
          'chebval',
          'legval',
          'hermval',
          'lagval',
          'cov',
          'corrcoef',
        };
        for (final fnName in sameDTypeBinaryOps) {
          final el = exportNames[fnName];
          if (el is! ExecutableElement) {
            violations.add('Expected exported binary operation `$fnName`.');
            continue;
          }
          final typeParams = el.typeParameters;
          if (typeParams.any((tp) => tp.name == 'Ta' || tp.name == 'Tb')) {
            violations.add(
              'Same-dtype binary operation `$fnName` must not declare separate `Ta`/`Tb` type parameters.',
            );
          }
          final firstBound = typeParams.firstOrNull?.bound;
          if (firstBound is! InterfaceType ||
              firstBound.element.name != 'SelfOf') {
            violations.add(
              'Same-dtype binary operation `$fnName` must bound its shared input type parameter by `SelfOf<...>` (got `${firstBound?.getDisplayString()}`).',
            );
          }
          final p0Type = el.formalParameters[0].type.getDisplayString();
          final p1Type = el.formalParameters[1].type
              .getDisplayString()
              .replaceFirst(RegExp(r'\?$'), '');
          if (p0Type != p1Type) {
            violations.add(
              'Same-dtype binary operation `$fnName` must give its first two parameters identical static types (got `$p0Type` vs `$p1Type`).',
            );
          }
        }

        // 6b. Shape-derived SelfOf rule for every exported top-level function:
        // a type parameter that binds two or more non-`out` input positions
        // (`NDArray<T>`, `DType<T>`, or `List<NDArray<T>>` which counts as two
        // because a list literal LUBs its elements) can be inferred as the LUB
        // of distinct concrete tags, so it must be bounded by `SelfOf<...>`.
        // Conversely, `SelfOf` on a parameter that binds fewer than two input
        // positions is over-constraining (it would only leak `SelfOf<DTypeTag>`
        // as an inferred result type).
        //
        // Functions that deliberately accept mixed dtypes and promote or cast at
        // run time keep `T extends DTypeTag` so `T` is the LUB of the operands.
        const mixedDTypePromotingOps = <String>{
          'intersect1d',
          'setdiff1d',
          'setxor1d',
          'union1d',
          'isIn',
          'where',
          'clipArray',
        };
        int inputBindingCount(DartType type, TypeParameterElement tp) {
          if (type is InterfaceType) {
            final elName = type.element.name;
            if ((elName == 'NDArray' || elName == 'DType') &&
                type.typeArguments.length == 1) {
              final arg = type.typeArguments.single;
              return (arg is TypeParameterType && arg.element == tp) ? 1 : 0;
            }
            if ((elName == 'List' || elName == 'Iterable') &&
                type.typeArguments.length == 1) {
              return 2 * inputBindingCount(type.typeArguments.single, tp);
            }
          } else if (type is RecordType) {
            var n = 0;
            for (final f in type.positionalFields) {
              n += inputBindingCount(f.type, tp);
            }
            for (final f in type.namedFields) {
              n += inputBindingCount(f.type, tp);
            }
            return n;
          }
          return 0;
        }

        var selfOfBoundedFunctions = 0;
        for (final entry in exportNames.entries) {
          final name = entry.key;
          final el = entry.value;
          if (el is! ExecutableElement || el.typeParameters.isEmpty) continue;
          for (final tp in el.typeParameters) {
            var bindings = 0;
            for (final p in el.formalParameters) {
              if (isOutParameter(p)) continue;
              bindings += inputBindingCount(p.type, tp);
            }
            final bound = tp.bound;
            final isSelfOf =
                bound is InterfaceType && bound.element.name == 'SelfOf';
            if (isSelfOf) selfOfBoundedFunctions++;
            // An `AnySpec` row bound is at least as strict as `SelfOf` (a LUB of
            // distinct tags is never a row), so it also satisfies this rule.
            if (bindings >= 2 &&
                !isSelfOf &&
                !isAnySpecBound(tp) &&
                !mixedDTypePromotingOps.contains(name)) {
              violations.add(
                'Exported function `$name`: type parameter `${tp.name}` binds $bindings input positions but is bounded by `${bound?.getDisplayString()}`; bound it by `SelfOf<...>` so mixed-dtype calls are rejected at compile time (or add it to `mixedDTypePromotingOps` if it promotes dtypes at run time).',
              );
            }
            if (bindings < 2 && isSelfOf) {
              violations.add(
                'Exported function `$name`: type parameter `${tp.name}` is bounded by `${bound.getDisplayString()}` but binds only $bindings input position(s); `SelfOf` is only warranted for same-dtype multi-input parameters.',
              );
            }
            if (isSelfOf && mixedDTypePromotingOps.contains(name)) {
              violations.add(
                'Exported function `$name` is listed in `mixedDTypePromotingOps` but bounds `${tp.name}` by `SelfOf<...>`; remove it from the allow-list.',
              );
            }
          }
        }

        // 6c. `out:` buffers must not widen inference. If a type parameter `T`
        // binds exactly one input position (or is a projection result `R`)
        // and also types an `out` parameter, `f(f64, out: f32)` infers the LUB
        // `DTypeTag` and only fails at run time. Such an `out` must instead be
        // typed by a dependent parameter `Out extends T` (named `Out` for a
        // parameter called `out`, `OutXyz` for `outXyz`, `OutField` for a
        // field of a record-typed `out`), which binds nothing but that `out`
        // position. The acceptable alternatives are a `SelfOf`-bounded `T`
        // that binds two or more inputs (rule 6b already covers `out`) and an
        // `AnySpec`-bounded result parameter. The latter is *required* when `T`
        // is bound only by an optional `DType<T>?` (creation-style functions
        // such as `uniform`, `hanning`): with `T extends AnySpec` and
        // `out: NDArray<T>`, either `dtype:` or `out:` alone infers `T`, a
        // disagreement between them is rejected (their LUB is never a row),
        // and the default result composes; a dependent `Out` would instead
        // make `hanning(5, out: f32)` infer `T = DTypeTag`.
        //
        // Method-level type parameters (declared on a method of an exported
        // class or extension, not on the class) are subject to the same rule;
        // class-level parameters are fixed by the receiver and are safe.
        String dependentNameFor(FormalParameterElement p, String? field) {
          final pName = p.name ?? '';
          final base = pName == 'out' ? 'Out' : 'Out${pName.substring(3)}';
          if (field == null) return base;
          return '$base${field[0].toUpperCase()}${field.substring(1)}';
        }

        int arrayBindingCount(DartType type, TypeParameterElement tp) {
          if (type is InterfaceType) {
            final elName = type.element.name;
            if (elName == 'NDArray' && type.typeArguments.length == 1) {
              final arg = type.typeArguments.single;
              return (arg is TypeParameterType && arg.element == tp) ? 1 : 0;
            }
            if ((elName == 'List' || elName == 'Iterable') &&
                type.typeArguments.length == 1) {
              return 2 * arrayBindingCount(type.typeArguments.single, tp);
            }
          } else if (type is RecordType) {
            var n = 0;
            for (final f in type.positionalFields) {
              n += arrayBindingCount(f.type, tp);
            }
            for (final f in type.namedFields) {
              n += arrayBindingCount(f.type, tp);
            }
            return n;
          }
          return 0;
        }

        var dependentOutParameters = 0;
        var optionalDTypeAnySpecParameters = 0;
        void checkOutParameters(String owner, ExecutableElement el) {
          if (el.typeParameters.isEmpty) return;
          final typeParams = el.typeParameters.toSet();
          final nonOutParams = [
            for (final p in el.formalParameters)
              if (!isOutParameter(p)) p,
          ];
          for (final tp in el.typeParameters) {
            var inputs = 0;
            var arrayInputs = 0;
            var boundOnlyByOptionalDType = true;
            for (final p in nonOutParams) {
              final n = inputBindingCount(p.type, tp);
              inputs += n;
              arrayInputs += arrayBindingCount(p.type, tp);
              if (n > 0 &&
                  (p.isRequired || arrayBindingCount(p.type, tp) > 0)) {
                boundOnlyByOptionalDType = false;
              }
            }
            final outSites = <String>[];
            for (final p in el.formalParameters) {
              if (!isOutParameter(p)) continue;
              final t = p.type;
              if (t is RecordType) {
                for (final f in t.namedFields) {
                  if (inputBindingCount(f.type, tp) > 0) {
                    outSites.add(dependentNameFor(p, f.name));
                  }
                }
                for (final f in t.positionalFields) {
                  if (inputBindingCount(f.type, tp) > 0) {
                    outSites.add(dependentNameFor(p, null));
                  }
                }
              } else if (inputBindingCount(t, tp) > 0) {
                outSites.add(dependentNameFor(p, null));
              }
            }
            final bound = tp.bound;
            final dependsOn = bound is TypeParameterType ? bound.element : null;
            if (dependsOn != null) {
              if (!typeParams.contains(dependsOn)) {
                violations.add(
                  '$owner: `${tp.name} extends ${dependsOn.name}` must depend on a type parameter of the same declaration.',
                );
              } else if (inputs != 0 || outSites.length != 1) {
                violations.add(
                  '$owner: dependent type parameter `${tp.name}` must bind exactly one `out` position and no input position (binds $inputs input(s) and ${outSites.length} out site(s)).',
                );
              } else if (outSites.single != tp.name) {
                violations.add(
                  '$owner: dependent out type parameter must be named `${outSites.single}` (got `${tp.name}`).',
                );
              } else {
                final baseInputs = nonOutParams.fold<int>(
                  0,
                  (n, p) => n + inputBindingCount(p.type, dependsOn),
                );
                final baseArrayInputs = nonOutParams.fold<int>(
                  0,
                  (n, p) => n + arrayBindingCount(p.type, dependsOn),
                );
                final baseOptionalOnly =
                    baseArrayInputs == 0 &&
                    baseInputs > 0 &&
                    nonOutParams.every(
                      (p) =>
                          inputBindingCount(p.type, dependsOn) == 0 ||
                          !p.isRequired,
                    );
                if (baseOptionalOnly) {
                  violations.add(
                    '$owner: `${dependsOn.name}` is bound only by an optional `DType<${dependsOn.name}>?`; bound it by `AnySpec` and type `out` as `NDArray<${dependsOn.name}>` instead of the dependent `${tp.name}` so `out:` alone still infers the dtype.',
                  );
                } else {
                  dependentOutParameters++;
                }
              }
              continue;
            }
            if (outSites.isEmpty) continue;
            final isSelfOf =
                bound is InterfaceType && bound.element.name == 'SelfOf';
            if (inputs >= 2 && isSelfOf) continue;
            // A row bound (`AnySpec`) rejects LUBs by itself, whether the
            // parameter is determined only by `out` or also by a `DType<T>`.
            if (isAnySpecBound(tp)) {
              if (arrayInputs == 0 && inputs > 0 && boundOnlyByOptionalDType) {
                optionalDTypeAnySpecParameters++;
              }
              continue;
            }
            violations.add(
              '$owner: `out` parameter(s) ${outSites.map((s) => '`$s`').join(', ')} are typed by `${tp.name}` which binds $inputs input position(s); a mismatched `out:` dtype would widen inference to the LUB instead of failing. Type each such `out` by a dependent parameter (`${outSites.first} extends ${tp.name}`), or bound `${tp.name}` by `AnySpec` if it is only determined by an optional `dtype:`/`out:`.',
            );
          }
        }

        for (final entry in exportNames.entries) {
          final name = entry.key;
          final el = entry.value;
          if (el is ExecutableElement) {
            checkOutParameters('Exported function `$name`', el);
          } else if (el is InterfaceElement) {
            for (final m in el.methods) {
              if (m.isPrivate) continue;
              checkOutParameters('Exported method `$name.${m.name}`', m);
            }
          } else if (el is ExtensionElement) {
            for (final m in el.methods) {
              if (m.isPrivate) continue;
              checkOutParameters(
                'Exported extension method `$name.${m.name}`',
                m,
              );
            }
          }
        }
        const binaryAsOps = <String>{
          'addAs',
          'subtractAs',
          'multiplyAs',
          'divideAs',
          'floorDivideAs',
          'remainderAs',
          'fmodAs',
          'divmodAs',
          'powerAs',
          'floatPowerAs',
          'minimumAs',
          'maximumAs',
          'fminAs',
          'fmaxAs',
          'heavisideAs',
          'copySignAs',
          'atan2As',
          'hypotAs',
          'logaddexpAs',
          'logaddexp2As',
          'gcdAs',
          'lcmAs',
          'bitwiseAndAs',
          'bitwiseOrAs',
          'bitwiseXorAs',
          'leftShiftAs',
          'rightShiftAs',
          'matmulAs',
          'dotAs',
          'tensordotAs',
          'innerAs',
          'vdotAs',
          'kronAs',
          'outerAs',
          'crossAs',
        };
        for (final fnName in binaryAsOps) {
          final el = exportNames[fnName];
          if (el is! ExecutableElement) {
            violations.add(
              'Expected exported `*As` binary operation `$fnName`.',
            );
            continue;
          }
          final tps = el.typeParameters;
          final hasOut = el.formalParameters.any(isOutParameter);
          final outBound = tps.length == 4 ? tps[3].bound : null;
          final ok = hasOut
              ? tps.length == 4 &&
                    tps[3].name == 'Out' &&
                    outBound is TypeParameterType &&
                    outBound.element == tps[2]
              : tps.length == 3;
          if (!ok) {
            violations.add(
              'Binary `*As` operation `$fnName` must declare `<Ta, Tb, R>` plus `Out extends R` when it has an `out:` parameter (got `<${tps.map((t) => '${t.name} extends ${t.bound?.getDisplayString()}').join(', ')}>`).',
            );
          }
        }

        // 7. Idiomatic Dart camelCase public API naming invariant:
        // zero `_` in exported top-level names, public members, constructors,
        // parameters (other than private initializing formals), or record fields;
        // zero uppercase parameters; zero removed legacy aliases; and zero
        // `non_constant_identifier_names` file ignores outside FFI binding files.
        const removedLegacyAliases = <String>{
          'diag_indices',
          'diag_indices_from',
          'mask_indices',
          'ravel_multi_index',
          'sparse_indices',
          'tril_indices',
          'tril_indices_from',
          'triu_indices',
          'triu_indices_from',
          'unravel_index',
          'take_along_axis',
          'put_along_axis',
          'matrix_rank',
          'matrix_power',
          'multi_dot',
          'expand_dims',
          'nan_to_num',
          'nelder_mead',
          'root_scalar',
          'count_nonzero',
          'array_split',
          'array_split_at',
          'split_at',
          'hsplit_at',
          'vsplit_at',
          'dsplit_at',
          'var_',
          'r_median_helper',
          'svdvals',
          'eigvals',
          'eigvalsh',
          'astype',
          'swapaxes',
          'moveaxis',
          'isnan',
          'isinf',
          'isfinite',
          'isin',
          'copysign',
          'copysignAs',
          'reduceat',
          'reduceatUfunc',
          'interpolate',
          'conjugate',
          'fix',
          'mod',
          'modAs',
          'reduce',
          'accumulate',
          'at',
          'NdArrayException',
          'LinAlgError',
          'IndexSpec',
          'PaddingMode',
        };
        void checkRecordFieldNaming(DartType type, String context) {
          if (type is RecordType) {
            for (final f in type.namedFields) {
              if (f.name.contains('_')) {
                violations.add(
                  '$context — record field `${f.name}` uses snake_case.',
                );
              }
              checkRecordFieldNaming(f.type, context);
            }
          } else if (type is InterfaceType) {
            for (final arg in type.typeArguments) {
              checkRecordFieldNaming(arg, context);
            }
          }
        }

        void checkParamsNaming(
          List<FormalParameterElement> params,
          String context,
        ) {
          for (final p in params) {
            final pName = p.name ?? '';
            if (pName.isEmpty) continue;
            // Allow private initializing formals (`this._buffer`) on positional
            // constructor parameters.
            if (p is FieldFormalParameterElement && pName.startsWith('_')) {
              continue;
            }
            if (pName.contains('_')) {
              violations.add('$context — parameter `$pName` uses snake_case.');
            } else if (RegExp(r'^[A-Z]').hasMatch(pName)) {
              violations.add(
                '$context — parameter `$pName` starts with uppercase.',
              );
            }
          }
        }

        for (final entry in exportNames.entries) {
          final rawName = entry.key;
          final cleanName = rawName.endsWith('=')
              ? rawName.substring(0, rawName.length - 1)
              : rawName;
          final el = entry.value;
          if (cleanName.contains('_')) {
            violations.add(
              'Exported symbol `$cleanName` (${el.kind.displayName}) uses snake_case.',
            );
          }
          if (removedLegacyAliases.contains(cleanName)) {
            violations.add(
              'Exported symbol `$cleanName` is a removed legacy alias.',
            );
          }
          if (el is ExecutableElement) {
            checkParamsNaming(el.formalParameters, 'Exported `$cleanName`');
            checkRecordFieldNaming(el.returnType, 'Exported `$cleanName`');
          } else if (el is InterfaceElement) {
            for (final c in el.constructors) {
              if (c.isPrivate) continue;
              final cName = c.name ?? '';
              if (cName.contains('_')) {
                violations.add(
                  'Constructor `$cleanName.$cName` uses snake_case.',
                );
              }
              checkParamsNaming(
                c.formalParameters,
                'Constructor `$cleanName.$cName`',
              );
            }
            for (final m in el.methods) {
              if (m.isPrivate) continue;
              final mName = m.name ?? '';
              if (mName.contains('_')) {
                violations.add('Method `$cleanName.$mName` uses snake_case.');
              }
              checkParamsNaming(
                m.formalParameters,
                'Method `$cleanName.$mName`',
              );
              checkRecordFieldNaming(
                m.returnType,
                'Method `$cleanName.$mName`',
              );
            }
            for (final g in el.getters) {
              if (g.isPrivate || g.firstFragment.nameOffset == null) continue;
              if ((g.name ?? '').contains('_')) {
                violations.add(
                  'Getter `$cleanName.${g.name}` uses snake_case.',
                );
              }
            }
          } else if (el is ExtensionElement) {
            for (final m in el.methods) {
              if (m.isPrivate) continue;
              final mName = m.name ?? '';
              if (mName.contains('_')) {
                violations.add(
                  'Extension method `$cleanName.$mName` uses snake_case.',
                );
              }
              checkParamsNaming(
                m.formalParameters,
                'Extension method `$cleanName.$mName`',
              );
            }
          }
        }
        const allowedFfiIdentifierIgnoreFiles = <String>{
          'ndarray_bindings.dart',
          'ndarray_extensions_bindings.dart',
          'custom_checks.dart',
          'cpu_check.dart',
        };
        for (final file in libFiles) {
          final baseName = file.uri.pathSegments.last;
          if (allowedFfiIdentifierIgnoreFiles.contains(baseName)) continue;
          final src = file.readAsStringSync();
          if (RegExp(
            r'ignore_for_file:[^\n]*non_constant_identifier_names',
          ).hasMatch(src)) {
            violations.add(
              '${file.path} — must not suppress `non_constant_identifier_names` outside FFI binding files.',
            );
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Resolved semantic AST (`DartType` / `Element`) invariants violated:\n'
              '${violations.join('\n')}',
        );
        expect(
          selfOfBoundedFunctions,
          greaterThanOrEqualTo(70),
          reason:
              'Expected the shape-derived SelfOf rule (6b) to cover every same-dtype binary and multi-array function in package:ndarray.',
        );
        expect(
          optionalDTypeAnySpecParameters,
          greaterThanOrEqualTo(10),
          reason:
              'Expected the creation-style functions (random family, hanning, hamming, indices, ...) to use `T extends AnySpec` with `out: NDArray<T>`.',
        );
        expect(
          dependentOutParameters,
          greaterThanOrEqualTo(210),
          reason:
              'Expected rule 6c to find a dependent `Out extends T` parameter on every `out:`-bearing function whose result dtype follows an input or a projection.',
        );
        expect(
          verifiedProjectingFunctions.length,
          equals(97),
          reason:
              'Expected Rule 2 semantic check to verify all 97 single-slot projecting functions in package:ndarray (plus 3 extensions and 3 two-projection ops = 103 total).',
        );
        expect(
          runtimeDTypedResultFunctions,
          equals({
            'choose',
            'multiDot',
            'lstsq',
            'average',
            'binaryUfunc',
            'outerUfunc',
            'unaryUfunc',
          }),
          reason:
              'Exactly these functions have a run-time-determined result dtype typed only by `out:`; every other result dtype must be a static projection of an input.',
        );
        expect(
          verifiedProjectingExtensions,
          containsAll({
            'NDArrayDivide',
            'NDArrayElements',
            'NDEnumerateElements',
          }),
          reason:
              'Expected Rule 2 semantic check to verify all 3 projecting extensions in package:ndarray.',
        );
      },
    );

    test(
      'All workspace packages have identical standalone analysis_options.yaml ready for publishing',
      () {
        final canonicalFile = File('${pkgRoot.path}/analysis_options.yaml');
        expect(canonicalFile.existsSync(), isTrue);
        final canonicalContent = canonicalFile.readAsStringSync();
        expect(
          canonicalContent,
          contains('include: package:lints/recommended.yaml'),
        );
        expect(
          canonicalContent,
          isNot(contains('../../analysis_options.yaml')),
        );

        final pkgsDir = pkgRoot.parent;
        final mismatches = <String>[];
        for (final entity in pkgsDir.listSync().whereType<Directory>()) {
          final pubspec = File('${entity.path}/pubspec.yaml');
          if (!pubspec.existsSync()) continue;
          final optsFile = File('${entity.path}/analysis_options.yaml');
          if (!optsFile.existsSync()) {
            mismatches.add('${entity.path} is missing analysis_options.yaml');
            continue;
          }
          if (optsFile.readAsStringSync() != canonicalContent) {
            mismatches.add(
              '${optsFile.path} differs from canonical pkgs/ndarray/analysis_options.yaml',
            );
          }
        }
        expect(mismatches, isEmpty, reason: mismatches.join('\n'));
      },
    );

    test(
      'All NDArray mutator methods check isWriteable and same-dtype operators use _withSameDTypeOperand',
      () {
        final ndarrayFile = File('${pkgRoot.path}/lib/src/ndarray.dart');
        final parsed = parseFile(
          path: _native(ndarrayFile.path),
          featureSet: featureSet,
          throwIfDiagnostics: false,
        );

        const requiredWriteableMethods = {
          'fillUntyped',
          'setCellUntyped',
          'setCellRawUntyped',
          'setCellFlatUntyped',
          'setByMask',
          'setByMaskScalarUntyped',
          'setIndicesScalarUntyped',
          'setIndices',
          'sliceAssign',
          '[]=',
        };
        const sameDTypeOperators = {
          '+',
          '-',
          '*',
          '/',
          '~/',
          '%',
          '&',
          '|',
          '^',
          '<<',
          '>>',
          '>',
          '<',
          '>=',
          '<=',
        };

        final visitor = _NDArrayMutatorAndOperatorVisitor(
          requiredWriteableMethods: requiredWriteableMethods,
          sameDTypeOperators: sameDTypeOperators,
        );
        parsed.unit.accept(visitor);

        final missing = requiredWriteableMethods.difference(
          visitor.foundMutators,
        );
        final violations = [...visitor.violations];
        if (missing.isNotEmpty) {
          violations.add('Could not find expected mutator methods: $missing');
        }

        expect(violations, isEmpty, reason: violations.join('\n'));
      },
    );

    test(
      'All markdown Dart code blocks across doc/ and README.md parse cleanly and obey API invariants',
      () {
        final docFiles = [
          File('${pkgRoot.path}/README.md'),
          ...Directory(
            '${pkgRoot.path}/doc',
          ).listSync().whereType<File>().where((f) => f.path.endsWith('.md')),
        ];

        final dartBlockRegex = RegExp(r'```dart\s*\n([\s\S]*?)```');
        final bannedPatterns = [
          'NDArray<double>',
          'NDArray<int>',
          'NDArray<bool>',
          'Float64(',
          'Float32(',
          'Int32(',
          'Int64(',
          'view.detachToParentScope()',
          'view.detachFromScope()',
        ];

        final violations = <String>[];

        for (final file in docFiles) {
          if (!file.existsSync()) continue;
          final content = file.readAsStringSync();
          final matches = dartBlockRegex.allMatches(content);
          final relPath = _posix(file.path.substring(pkgRoot.path.length + 1));

          var blockIndex = 0;
          for (final match in matches) {
            blockIndex++;
            final code = match.group(1)!;

            // 1. Check for banned patterns
            for (final pattern in bannedPatterns) {
              if (code.contains(pattern)) {
                violations.add(
                  '$relPath block #$blockIndex contains banned pattern `$pattern`',
                );
              }
            }

            // 2. Syntax parse check
            final parseResult = parseString(
              content: code,
              featureSet: featureSet,
              throwIfDiagnostics: false,
            );
            if (parseResult.errors.isNotEmpty) {
              // If top-level statement diagnostics occur, try wrapping in a function
              final wrapped = 'void _snippet() {\n$code\n}';
              final wrappedResult = parseString(
                content: wrapped,
                featureSet: featureSet,
                throwIfDiagnostics: false,
              );
              if (wrappedResult.errors.isNotEmpty) {
                final errorsSummary = wrappedResult.errors
                    .map((e) {
                      final line = wrappedResult.lineInfo
                          .getLocation(e.offset)
                          .lineNumber;
                      return '    line $line: ${e.message}';
                    })
                    .join('\n');
                violations.add(
                  '$relPath block #$blockIndex syntax errors:\n$errorsSummary',
                );
              }
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Markdown documentation code block violations:\n${violations.join('\n')}',
        );
      },
    );

    test(
      'Package-level pubspec.yaml files do not contain buildMode: source or git/path runtime dependencies',
      () {
        final targetPkgs = ['ndarray', 'openblas', 'pocketfft'];
        final violations = <String>[];

        for (final pkgName in targetPkgs) {
          final pubspecFile = File('${pkgsDir.path}/$pkgName/pubspec.yaml');
          if (!pubspecFile.existsSync()) continue;
          final lines = pubspecFile.readAsLinesSync();

          var inRuntimeDeps = false;
          for (var i = 0; i < lines.length; i++) {
            final line = lines[i];
            final trimmed = line.trim();
            if (!line.startsWith(' ') &&
                !line.startsWith('\t') &&
                trimmed.isNotEmpty &&
                !trimmed.startsWith('#')) {
              inRuntimeDeps = trimmed == 'dependencies:';
            }
            if (line.contains('buildMode: source')) {
              violations.add(
                'pkgs/$pkgName/pubspec.yaml:${i + 1} — contains `buildMode: source` (belongs only in workspace root pubspec.yaml).',
              );
            }
            if (inRuntimeDeps &&
                (trimmed.startsWith('git:') || trimmed.startsWith('path:'))) {
              violations.add(
                'pkgs/$pkgName/pubspec.yaml:${i + 1} — contains `$trimmed` in runtime `dependencies:` (prohibited in publishable packages).',
              );
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Package-level pubspec.yaml must not contain buildMode: source or git/path runtime dependencies:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'AST scan of error messages in pkgs/ndarray/lib/ has no broken empty interpolation patterns or bare ArgumentError()',
      () {
        final violations = <String>[];
        for (final file in libFiles) {
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          final visitor = _ErrorMessageInterpolationVisitor(
            file.path,
            parsed.lineInfo,
          );
          parsed.unit.accept(visitor);
          violations.addAll(visitor.violations);
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Found error instantiation with missing variable interpolation or bare ArgumentError:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'All first-party source files carry the Google LLC Apache 2.0 header, LICENSE files use canonical template, and no legacy repo references remain',
      () {
        final workspaceRoot = pkgsDir.parent;
        final violations = <String>[];

        // 1. Check all LICENSE files in workspace root and pkgs/*
        final rootLicenseFile = File('${workspaceRoot.path}/LICENSE');
        final canonicalLicenseText = rootLicenseFile
            .readAsStringSync()
            .replaceAll('\r\n', '\n')
            .trim();
        final licenseFiles = <File>[
          rootLicenseFile,
          for (final dir in pkgsDir.listSync().whereType<Directory>())
            if (File('${dir.path}/LICENSE').existsSync())
              File('${dir.path}/LICENSE'),
        ];
        // Packages whose LICENSE intentionally appends OSI-recognized
        // third-party license text (verified separately via pana).
        const multiLicensePackages = {'pocketfft'};
        for (final lf in licenseFiles) {
          final text = lf.readAsStringSync().replaceAll('\r\n', '\n');
          if (!text.contains('Copyright [yyyy] [name of copyright owner]')) {
            violations.add(
              '${lf.path} — missing canonical Apache 2.0 boilerplate (`Copyright [yyyy] [name of copyright owner]`).',
            );
          }
          if (text.contains('Sigurd Meldgaard')) {
            violations.add(
              '${lf.path} — contains legacy copyright holder name.',
            );
          }
          final pkgName = _posix(lf.parent.path).split('/').last;
          if (!multiLicensePackages.contains(pkgName) &&
              text.trim() != canonicalLicenseText) {
            violations.add(
              '${lf.path} — diverges from canonical root Apache 2.0 LICENSE '
              '(keep third-party notices in THIRD_PARTY_NOTICES so pana recognizes Apache-2.0).',
            );
          }
        }

        // 1a. Verify vendored and fetched third-party components across pkgs/*
        // have corresponding entries in THIRD_PARTY_NOTICES.
        // Packages in `fetchedComponents` fetch binaries/headers dynamically
        // (e.g. `pkgs/openblas/third_party/` is gitignored and created locally
        // by `tool/download_headers.dart`), so skip scanning their
        // `third_party/` directory to avoid false failures on local checkouts.
        const fetchedComponents = {
          'openblas': ['OpenBLAS', 'LAPACK'],
        };
        for (final pkg in pkgsDir.listSync().whereType<Directory>()) {
          final pkgName = _posix(pkg.path).split('/').last;
          final thirdPartyDir = Directory('${pkg.path}/third_party');
          final expected = <String>[
            ...?fetchedComponents[pkgName],
            if (thirdPartyDir.existsSync() &&
                !fetchedComponents.containsKey(pkgName))
              for (final vendored
                  in thirdPartyDir.listSync().whereType<Directory>())
                'third_party/${_posix(vendored.path).split('/').last}/',
          ];
          if (expected.isEmpty) continue;
          final noticesFile = File('${pkg.path}/THIRD_PARTY_NOTICES');
          if (!noticesFile.existsSync()) {
            violations.add(
              '${_posix(noticesFile.path)} — missing THIRD_PARTY_NOTICES file.',
            );
            continue;
          }
          final noticesText = noticesFile.readAsStringSync();
          for (final component in expected) {
            if (!noticesText.contains(component)) {
              violations.add(
                '${_posix(noticesFile.path)} — missing third-party notice for $component.',
              );
            }
          }
        }

        // 1b. Check that root README.md and every package README.md in pkgs/* has the Google product disclaimer
        final readmeFiles = <File>[
          File('${workspaceRoot.path}/README.md'),
          for (final dir in pkgsDir.listSync().whereType<Directory>())
            if (File('${dir.path}/pubspec.yaml').existsSync())
              File('${dir.path}/README.md'),
        ];
        for (final rf in readmeFiles) {
          if (!rf.existsSync()) {
            violations.add('${_posix(rf.path)} — missing README.md.');
            continue;
          }
          final text = rf.readAsStringSync();
          if (!text.contains('This is not an official Google product.')) {
            violations.add(
              '${_posix(rf.path)} — missing "This is not an official Google product." disclaimer.',
            );
          }
        }

        // 2. Check all first-party .dart, .c, .cpp, .h files across pkgs/ and tool/
        const excludedSubpaths = [
          '/third_party/',
          '/hook/include/',
          '/hook/pocketfft_hdronly.h',
          '/lib/src/miniaudio.h',
          '/notebook/lib/src/workspace.dart',
          '/.dart_tool/',
          '/build/',
        ];
        bool isExcluded(String posixPath) =>
            excludedSubpaths.any((sub) => posixPath.contains(sub));

        final dirsToScan = [pkgsDir, Directory('${workspaceRoot.path}/tool')];
        for (final root in dirsToScan) {
          if (!root.existsSync()) continue;
          for (final entity in root.listSync(recursive: true)) {
            if (entity is! File) continue;
            final posixPath = _posix(entity.path);
            if (isExcluded(posixPath)) continue;

            if (posixPath.endsWith('.dart') ||
                posixPath.endsWith('.c') ||
                posixPath.endsWith('.cpp') ||
                posixPath.endsWith('.h')) {
              final content = entity.readAsStringSync();
              if (!content.contains('// Copyright 2026 Google LLC')) {
                violations.add(
                  '$posixPath — missing `// Copyright 2026 Google LLC` Apache 2.0 header.',
                );
              }
              if (!posixPath.endsWith('codebase_invariants_test.dart') &&
                  (content.contains('sigurdm/scientific_dart') ||
                      content.contains('math_workspace'))) {
                violations.add(
                  '$posixPath — contains legacy repository/workspace reference (`sigurdm/scientific_dart` or `math_workspace`).',
                );
              }
            } else if (posixPath.endsWith('.yaml') ||
                posixPath.endsWith('.yml') ||
                posixPath.endsWith('.md')) {
              final content = entity.readAsStringSync();
              if (content.contains('sigurdm/scientific_dart') ||
                  content.contains('math_workspace')) {
                violations.add(
                  '$posixPath — contains legacy repository/workspace reference (`sigurdm/scientific_dart` or `math_workspace`).',
                );
              }
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'License header or repository URL invariant violations:\n'
              '${violations.join('\n')}',
        );
      },
    );
  });

  group('64-Bit Size, Stride, and Index Invariants (R1–R4)', () {
    test(
      'Native C++ headers use int64_t (never 32-bit int* or intptr_t) for shape, stride, and index arrays',
      () {
        final headers = [
          File('${pkgRoot.path}/hook/custom_ufuncs.h'),
          File('${pkgRoot.path}/hook/custom_sorting.h'),
          File('${pkgRoot.path}/hook/custom_indexing.h'),
        ];
        final forbiddenShapeStridePtr = RegExp(
          r'\bconst\s+int\s*\*\s*(shape|strides|[a-z]+_strides)\b',
        );
        final forbiddenIndexPtr = RegExp(
          r'\bint\s*\*\s*(out_indices|indices)\b',
        );
        final forbiddenIntPtrT = RegExp(r'\bintptr_t\b');
        final violations = <String>[];

        for (final header in headers) {
          expect(header.existsSync(), isTrue, reason: 'Missing ${header.path}');
          final content = header.readAsStringSync();
          if (!content.contains('int64_t')) {
            violations.add('${header.path}: does not use int64_t');
          }
          for (final match in forbiddenShapeStridePtr.allMatches(content)) {
            violations.add(
              '${header.path}: found 32-bit shape/stride pointer "${match.group(0)}"',
            );
          }
          for (final match in forbiddenIndexPtr.allMatches(content)) {
            violations.add(
              '${header.path}: found 32-bit index pointer "${match.group(0)}"',
            );
          }
          for (final match in forbiddenIntPtrT.allMatches(content)) {
            violations.add(
              '${header.path}: found intptr_t "${match.group(0)}" (use int64_t in FFI headers)',
            );
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'Found 32-bit int* shape/stride/index declarations in C++ headers:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'Dart FFI bindings use ffi.Int64 and ffi.Pointer<ffi.Int64> for shapes, strides, and index buffers',
      () {
        final bindingsFiles = [
          File('${pkgRoot.path}/lib/src/ndarray_bindings.dart'),
          File('${pkgRoot.path}/lib/src/ndarray_extensions_bindings.dart'),
        ];
        final forbiddenShapeStrideOrIndexParam = RegExp(
          r'ffi\.Pointer<ffi\.Int(32)?>\s+(shape|strides|[a-zA-Z]+Strides|[a-z]+_strides|out_indices|indices|start_coords|directions|match_coords)\b',
        );
        final violations = <String>[];

        for (final file in bindingsFiles) {
          final lines = file.readAsLinesSync();
          for (var i = 0; i < lines.length; i++) {
            final line = lines[i];
            if (forbiddenShapeStrideOrIndexParam.hasMatch(line)) {
              violations.add(
                '${_posix(file.path)}:${i + 1}: 32-bit shape/stride/index pointer parameter: ${line.trim()}',
              );
            }
          }
        }

        expect(
          violations,
          isEmpty,
          reason:
              'FFI bindings must use ffi.Pointer<ffi.Int64> for shape, stride, and index arrays:\n'
              '${violations.join('\n')}',
        );
      },
    );

    test(
      'ScratchArena helpers return ffi.Pointer<ffi.Int64> for strided metadata and integer copies',
      () {
        final arenaFile = File('${pkgRoot.path}/lib/src/scratch_arena.dart');
        final content = arenaFile.readAsStringSync();
        expect(
          content,
          contains('static ffi.Pointer<ffi.Int64> getStridedBuffer('),
        );
        expect(content, contains('static ffi.Pointer<ffi.Int64> copyInts('));
        expect(content, contains('static ffi.Pointer<ffi.Int64> copyInt64s('));
      },
    );

    test(
      'Public index-producing and count-producing operations return NDArray<Int64>',
      () {
        final sortingContent = File(
          '${pkgRoot.path}/lib/src/operations/sorting.dart',
        ).readAsStringSync();
        expect(sortingContent, matches(RegExp(r'NDArray<Int64>\s+argsort\b')));
        expect(
          sortingContent,
          matches(RegExp(r'NDArray<Int64>\s+argpartition\b')),
        );
        expect(
          sortingContent,
          matches(RegExp(r'NDArray<Int64>\s+searchsorted\b')),
        );
        expect(sortingContent, matches(RegExp(r'NDArray<Int64>\s+argmax\b')));
        expect(sortingContent, matches(RegExp(r'NDArray<Int64>\s+argmin\b')));
        expect(
          sortingContent,
          matches(RegExp(r'List<NDArray<Int64>>\s+nonzero\b')),
        );
        expect(sortingContent, matches(RegExp(r'NDArray<Int64>\s+argwhere\b')));
        expect(
          sortingContent,
          matches(RegExp(r'NDArray<Int64>\s+countNonzero\b')),
        );
        expect(
          sortingContent,
          matches(RegExp(r'NDArray<Int64>\s+flatnonzero\b')),
        );

        final binningContent = File(
          '${pkgRoot.path}/lib/src/operations/binning.dart',
        ).readAsStringSync();
        expect(binningContent, matches(RegExp(r'NDArray<Int64>\s+digitize\b')));

        final indexingContent = File(
          '${pkgRoot.path}/lib/src/operations/indexing.dart',
        ).readAsStringSync();
        expect(
          indexingContent,
          matches(RegExp(r'List<NDArray<Int64>>\s+unravelIndex\b')),
        );
        expect(
          indexingContent,
          matches(RegExp(r'NDArray<Int64>\s+ravelMultiIndex\b')),
        );
        expect(
          indexingContent,
          matches(RegExp(r'List<NDArray<Int64>>\s+diagIndices\b')),
        );
        expect(
          indexingContent,
          matches(RegExp(r'List<NDArray<Int64>>\s+diagIndicesFrom\b')),
        );
        expect(
          indexingContent,
          matches(
            RegExp(
              r'\(\{NDArray<Int64>\s+row,\s*NDArray<Int64>\s+col\}\)\s+trilIndices\b',
            ),
          ),
        );
        expect(
          indexingContent,
          matches(
            RegExp(
              r'\(\{NDArray<Int64>\s+row,\s*NDArray<Int64>\s+col\}\)\s+triuIndices\b',
            ),
          ),
        );
        expect(
          indexingContent,
          matches(
            RegExp(
              r'\(\{NDArray<Int64>\s+row,\s*NDArray<Int64>\s+col\}\)\s+maskIndices\b',
            ),
          ),
        );

        final setOpsContent = File(
          '${pkgRoot.path}/lib/src/operations/set_operations.dart',
        ).readAsStringSync();
        expect(
          setOpsContent,
          matches(
            RegExp(
              r'NDArray<T>\s+unique<T\s+extends\s+DTypeTag,\s*Out\s+extends\s+T>',
            ),
          ),
        );
        expect(
          setOpsContent,
          matches(
            RegExp(
              r'\(\{NDArray<T>\s+values,\s*NDArray<Int64>\s+index\}\)\s+uniqueWithIndex<\s*T\s+extends\s+DTypeTag,\s*Out\s+extends\s+T\s*>',
            ),
          ),
        );
        expect(
          setOpsContent,
          matches(
            RegExp(
              r'\(\{NDArray<T>\s+values,\s*NDArray<Int64>\s+inverse\}\)\s+uniqueWithInverse<\s*T\s+extends\s+DTypeTag,\s*Out\s+extends\s+T\s*>',
            ),
          ),
        );
        expect(
          setOpsContent,
          matches(
            RegExp(
              r'\(\{NDArray<T>\s+values,\s*NDArray<Int64>\s+counts\}\)\s+uniqueWithCounts<\s*T\s+extends\s+DTypeTag,\s*Out\s+extends\s+T\s*>',
            ),
          ),
        );
        expect(
          setOpsContent,
          matches(
            RegExp(
              r'\(\{\s*NDArray<T>\s+values,\s*NDArray<Int64>\s+index,\s*NDArray<Int64>\s+inverse,\s*NDArray<Int64>\s+counts,?\s*\}\)\s+uniqueAll<T\s+extends\s+DTypeTag,\s*Out\s+extends\s+T>',
            ),
          ),
        );
      },
    );

    test(
      'Core NDArray, broadcasting, slicing, and NPY/NPZ I/O have no 32-bit 0x7fffffff ceilings',
      () {
        final hexCeilingPattern = RegExp(
          r'\b0x7fffffff\b',
          caseSensitive: false,
        );
        final decCeilingPattern = RegExp(r'\b2147483647\b');
        final coreFiles = [
          File('${pkgRoot.path}/lib/src/ndarray.dart'),
          File('${pkgRoot.path}/lib/src/operations/broadcasting.dart'),
          File('${pkgRoot.path}/lib/src/operations/spacers.dart'),
          File('${pkgRoot.path}/lib/src/operations/io.dart'),
        ];
        final violations = <String>[];
        for (final file in coreFiles) {
          final content = file.readAsStringSync();
          if (hexCeilingPattern.hasMatch(content)) {
            violations.add(
              '${_posix(file.path)} still contains a 32-bit 0x7fffffff ceiling.',
            );
          }
          if (!file.path.endsWith('ndarray.dart') &&
              decCeilingPattern.hasMatch(content)) {
            violations.add(
              '${_posix(file.path)} still contains a 32-bit 2147483647 ceiling.',
            );
          }
        }
        final ndarrayContent = File(
          '${pkgRoot.path}/lib/src/ndarray.dart',
        ).readAsStringSync();
        expect(
          ndarrayContent,
          contains('totalSize > 0x7fffffffffffffff ~/ dim'),
          reason:
              'NDArray._computeCheckedTotalSize must check 64-bit signed multiplication overflow.',
        );
        final npzIoCpp = File(
          '${pkgRoot.path}/hook/npz_io.cpp',
        ).readAsStringSync();
        expect(
          npzIoCpp,
          contains('0x06064b50'),
          reason: 'npz_io.cpp must support ZIP64 EOCD Record (0x06064b50).',
        );
        expect(
          npzIoCpp,
          contains('0x07064b50'),
          reason: 'npz_io.cpp must support ZIP64 EOCD Locator (0x07064b50).',
        );
        final helpersContent = File(
          '${pkgRoot.path}/lib/src/operations/helpers.dart',
        ).readAsStringSync();
        expect(
          helpersContent,
          contains('NDArray<Int64> counts'),
          reason:
              'nanReduceRecursive must use 64-bit NDArray<Int64> for reduction element counts.',
        );
        expect(violations, isEmpty, reason: violations.join('\n'));
      },
    );

    test('No public typedef in lib/ shadows dart:ffi type names', () {
      final bannedNames = {
        'Float',
        'Double',
        'Int8',
        'Int16',
        'Int32',
        'Int64',
        'Uint8',
        'Uint16',
        'Uint32',
        'Uint64',
        'Size',
        'IntPtr',
        'UintPtr',
      };

      final violations = <String>[];
      for (final file in libFiles) {
        final parsed = parseFile(
          path: _native(file.path),
          featureSet: featureSet,
          throwIfDiagnostics: false,
        );
        for (final decl in parsed.unit.declarations) {
          if (decl is GenericTypeAlias) {
            final name = decl.name.lexeme;
            if (bannedNames.contains(name) && !name.startsWith('_')) {
              final line = parsed.lineInfo.getLocation(decl.offset).lineNumber;
              violations.add(
                '${_posix(file.path)}:$line — public typedef `$name` shadows dart:ffi type.',
              );
            }
          } else if (decl is FunctionTypeAlias) {
            final name = decl.name.lexeme;
            if (bannedNames.contains(name) && !name.startsWith('_')) {
              final line = parsed.lineInfo.getLocation(decl.offset).lineNumber;
              violations.add(
                '${_posix(file.path)}:$line — public typedef `$name` shadows dart:ffi type.',
              );
            }
          }
        }
      }

      expect(
        violations,
        isEmpty,
        reason:
            'Public typedefs in lib/ must not shadow dart:ffi type names:\n${violations.join('\n')}',
      );
    });

    test(
      'Complex, Selector, and Index value/spec types have const generative constructors',
      () {
        final targetClasses = {'Complex', 'Index', 'Selector'};
        final found = <String>{};
        final violations = <String>[];

        for (final file in libFiles) {
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          for (final decl in parsed.unit.declarations) {
            if (decl is ClassDeclaration &&
                targetClasses.contains(decl.namePart.typeName.lexeme)) {
              final className = decl.namePart.typeName.lexeme;
              found.add(className);
              final constConstructors = decl.body.members
                  .whereType<ConstructorDeclaration>()
                  .where(
                    (c) => c.constKeyword != null && c.factoryKeyword == null,
                  )
                  .toList();
              if (constConstructors.isEmpty) {
                violations.add(
                  '$className is missing a const generative constructor.',
                );
              }
            }
          }
        }

        expect(found, containsAll(targetClasses));
        expect(violations, isEmpty, reason: violations.join('\n'));
      },
    );

    test(
      'Defensive collection copying: Indices, CoordinateSpacing, TensordotAxes, and BroadcastResult wrap list fields with List.unmodifiable',
      () {
        final targetClasses = {
          'Indices': 'values',
          'CoordinateSpacing': 'values',
          'TensordotAxes': 'explicitAxesA',
          'BroadcastResult': 'shape',
        };
        final foundClasses = <String>{};

        for (final file in libFiles) {
          final content = file.readAsStringSync();
          for (final entry in targetClasses.entries) {
            final cls = entry.key;
            if (content.contains('class $cls')) {
              foundClasses.add(cls);
              expect(
                content.contains('List') && content.contains('.unmodifiable('),
                isTrue,
                reason:
                    '$cls in ${file.path} must defensively wrap its list fields using List.unmodifiable',
              );
            }
          }
        }

        expect(foundClasses, containsAll(targetClasses.keys));
      },
    );

    test('Enum value documentation & {@example} tag hygiene across lib/', () {
      final violations = <String>[];
      final exampleDir = Directory('${pkgRoot.path}/example');
      expect(exampleDir.existsSync(), isTrue);

      // 1. Assert all public enum values in transitively exported public enums have /// comments
      final entrypoint = File('${libDir.path}/ndarray.dart');
      final visited = <String>{};
      final exportedFiles = <(File, Set<String>?, Set<String>?)>[];

      void collectExports(
        File file, {
        Set<String>? showNames,
        Set<String>? hideNames,
      }) {
        final canonical = file.resolveSymbolicLinksSync();
        if (!visited.add('$canonical|$showNames|$hideNames')) return;
        exportedFiles.add((file, showNames, hideNames));

        final parsed = parseFile(
          path: _native(file.path),
          featureSet: featureSet,
          throwIfDiagnostics: false,
        );
        for (final directive in parsed.unit.directives) {
          if (directive is ExportDirective) {
            final uriStr = directive.uri.stringValue;
            if (uriStr == null || uriStr.startsWith('package:')) continue;
            final resolved = File('${file.parent.path}/$uriStr');
            if (!resolved.existsSync()) continue;

            Set<String>? childShow = showNames;
            final childHide = <String>{...?hideNames};
            for (final combinator in directive.combinators) {
              if (combinator is ShowCombinator) {
                final names = combinator.shownNames.map((n) => n.name).toSet();
                childShow = childShow == null
                    ? names
                    : childShow.intersection(names);
              } else if (combinator is HideCombinator) {
                childHide.addAll(combinator.hiddenNames.map((n) => n.name));
              }
            }
            collectExports(
              resolved,
              showNames: childShow,
              hideNames: childHide,
            );
          }
        }
      }

      collectExports(entrypoint);

      for (final (file, showNames, hideNames) in exportedFiles) {
        final parsed = parseFile(
          path: _native(file.path),
          featureSet: featureSet,
          throwIfDiagnostics: false,
        );
        for (final decl in parsed.unit.declarations) {
          if (decl is EnumDeclaration) {
            final enumName = decl.namePart.typeName.lexeme;
            if (enumName.startsWith('_')) continue;
            if (showNames != null && !showNames.contains(enumName)) continue;
            if (hideNames != null && hideNames.contains(enumName)) continue;

            for (final constDecl in decl.body.constants) {
              final constName = constDecl.name.lexeme;
              if (constDecl.documentationComment == null) {
                final line = parsed.lineInfo
                    .getLocation(constDecl.offset)
                    .lineNumber;
                violations.add(
                  '${_posix(file.path)}:$line — enum value `$enumName.$constName` is missing /// dartdoc',
                );
              }
            }
          }
        }
      }

      // 2. Assert {@example ...} tag hygiene across lib/ and zero inline ```dart blocks in lib/
      for (final file in libFiles) {
        final posixPath = _posix(file.path);
        final baseName = file.uri.pathSegments.last;
        final isTopLevelOpModule =
            RegExp(r'/src/operations/[^/]+\.dart$').hasMatch(posixPath) &&
            !const {
              'helpers.dart',
              'math.dart',
              'polynomial.dart',
              'custom_checks.dart',
              'native_pointer.dart',
            }.contains(baseName);
        final lines = file.readAsLinesSync();
        var hasExampleTag = false;
        for (var i = 0; i < lines.length; i++) {
          final line = lines[i];
          if (RegExp(r'^\s*///\s*```dart\b').hasMatch(line)) {
            violations.add(
              '$posixPath:${i + 1} — inline ```` ```dart ```` code block in dartdoc; use `{@example /example/... lang=dart}` instead.',
            );
          }
          if (line.contains('{@example')) {
            hasExampleTag = true;
            // Must be on its own line and specify lang=dart
            if (!RegExp(
              r'^\s*///\s*\{@example\s+[^\n]+?\blang=dart\b[^\n]*\}\s*$',
            ).hasMatch(line)) {
              violations.add(
                '$posixPath:${i + 1} — `{@example}` tag must appear on its own line and include `lang=dart`: `$line`',
              );
            }
            // Extract target path
            final m = RegExp(r'\{@example\s+([^\s}]+)').firstMatch(line);
            if (m != null) {
              final rawPath = m.group(1)!;
              if (rawPath.contains('pkgs/ndarray/example/')) {
                violations.add(
                  '$posixPath:${i + 1} — `{@example}` must not contain `pkgs/ndarray/example/`: `$rawPath`',
                );
              }
              final cleanedPath = rawPath
                  .replaceFirst(RegExp(r'^/+'), '')
                  .split('#')
                  .first;
              final resolved = File('${pkgRoot.path}/$cleanedPath');
              if (!resolved.existsSync()) {
                violations.add(
                  '$posixPath:${i + 1} — `{@example}` references non-existent file: `$rawPath` -> `$cleanedPath`',
                );
              }
            }
          }
        }
        if (isTopLevelOpModule && !hasExampleTag) {
          violations.add(
            '$posixPath — operations module is missing `{@example /example/... lang=dart}` tags.',
          );
        }
      }

      // 3. Assert pkgs/*/hook/build.dart never uses non-portable Uri.file('${Directory.current.path}/...')
      if (pkgsDir.existsSync()) {
        for (final pkg in pkgsDir.listSync().whereType<Directory>()) {
          final buildHook = File('${pkg.path}/hook/build.dart');
          if (!buildHook.existsSync()) continue;
          final hookSrc = buildHook.readAsStringSync();
          if (hookSrc.contains(r'Uri.file(') &&
              hookSrc.contains('Directory.current.path')) {
            violations.add(
              '${_posix(buildHook.path)} — uses non-portable `Uri.file(\'...\${Directory.current.path}...\')`; use `Directory.current.uri.resolve(...)` instead.',
            );
          }
        }
      }

      expect(
        violations,
        isEmpty,
        reason:
            'Enum value documentation & {@example} tag hygiene violations:\n${violations.join('\n')}',
      );
    });

    test('Native C++ SIMD & ufunc dispatch invariants (P1-1, P1-2, P1-3)', () {
      // P1-1: ndarray_unique in custom_sorting.cpp dispatches all 10 integer/float DTypes to unique_*_fast
      final sortingCpp = File(
        '${pkgRoot.path}/hook/custom_sorting.cpp',
      ).readAsStringSync();
      final uniqueIdx = sortingCpp.indexOf('int64_t ndarray_unique(');
      expect(uniqueIdx, greaterThan(0));
      final uniqueBody = sortingCpp.substring(uniqueIdx);
      for (final fastFn in [
        'unique_double_fast',
        'unique_float_fast',
        'unique_int64_fast',
        'unique_int32_fast',
        'unique_int16_fast',
        'unique_int8_fast',
        'unique_uint64_fast',
        'unique_uint32_fast',
        'unique_uint16_fast',
        'unique_uint8_fast',
      ]) {
        expect(
          uniqueBody,
          contains(fastFn),
          reason: 'ndarray_unique must dispatch to $fastFn',
        );
      }
      expect(
        uniqueBody,
        isNot(contains('unique_scalar_fast<')),
        reason:
            'ndarray_unique must not fall back directly to unique_scalar_fast<T> for integer/float DTypes',
      );

      // P1-2 & P1-3: ufunc_methods.dart dispatches minimum/maximum/fmin/fmax to v_binary_minmax / s_binary_minmax
      final ufuncMethods = File(
        '${pkgRoot.path}/lib/src/operations/math/ufunc_methods.dart',
      ).readAsStringSync();
      expect(ufuncMethods, contains('v_binary_minmax('));
      expect(ufuncMethods, contains('s_binary_minmax('));

      // P1-3: outerUfunc delegates directly to binaryUfunc without manual ffi.Pointer loops
      final outerStart = ufuncMethods.indexOf('NDArray<R> outerUfunc<');
      final atStart = ufuncMethods.indexOf('void atUfunc<');
      expect(outerStart, greaterThan(0));
      expect(atStart, greaterThan(outerStart));
      final outerBody = ufuncMethods.substring(outerStart, atStart);
      expect(
        outerBody,
        isNot(contains('.pointer.cast<')),
        reason:
            'outerUfunc must delegate to binaryUfunc (native C strided kernels) rather than manual Dart pointer loops',
      );

      // Performance invariants:
      // 1. Contiguous binary arithmetic dispatches same-type ops through Highway SIMD.
      final customUfuncsCpp = File(
        '${hookDir.path}/custom_ufuncs.cpp',
      ).readAsStringSync();
      for (final dispatch in [
        'v_dispatch_add(',
        'v_dispatch_sub(',
        'v_dispatch_mul(',
        'v_dispatch_div(',
      ]) {
        final idx = customUfuncsCpp.indexOf(dispatch);
        expect(idx, greaterThan(0), reason: 'Missing $dispatch');
        final snippet = customUfuncsCpp.substring(idx, idx + 600);
        expect(
          snippet,
          contains('v_binary_hwy_impl('),
          reason:
              '$dispatch must dispatch same-type contiguous ops via Highway SIMD',
        );
      }

      // 2. svd / svdValues use divide-and-conquer LAPACKE_*gesdd (not QR-based gesvd).
      final linalgDart = File(
        '${libDir.path}/src/operations/linalg.dart',
      ).readAsStringSync();
      for (final sym in [
        'LAPACKE_dgesdd(',
        'LAPACKE_sgesdd(',
        'LAPACKE_zgesdd(',
        'LAPACKE_cgesdd(',
      ]) {
        expect(
          linalgDart,
          contains(sym),
          reason:
              'linalg.dart svd/svdValues must dispatch to divide-and-conquer $sym',
        );
      }
      expect(
        linalgDart,
        isNot(contains('LAPACKE_dgesvd(')),
        reason: 'linalg.dart must not regress to slower LAPACKE_dgesvd',
      );

      // 3. setNumThreads prevents _initializeOpenBLASOnce from overwriting user threads.
      final utilityDart = File(
        '${libDir.path}/src/operations/math/utility.dart',
      ).readAsStringSync();
      expect(
        utilityDart,
        contains('markOpenBlasThreadsInitialized()'),
        reason:
            'setNumThreads() must mark OpenBLAS threads initialized so first NDArray allocation does not reset threads back to 1',
      );

      // 4. OpenBLAS Linux source build configures NUM_THREADS=64 so CI-built
      // prebuilt artifacts do not cap threads to the runner core count.
      final openblasBuildDart = File(
        '${monorepoRoot.path}/pkgs/openblas/hook/build.dart',
      ).readAsStringSync();
      expect(
        openblasBuildDart,
        contains("'NUM_THREADS=64'"),
        reason:
            'pkgs/openblas/hook/build.dart must pass NUM_THREADS=64 to OpenBLAS make',
      );
    });

    test(
      'Round 4 Invariants: __int128 portability guards in C++, miniz.c/h in nativeSourceFiles, exhaustive BinaryOp switch in binaryUfunc, and checkNativeOom coverage',
      () {
        // 1. Every __int128 in hook/ C++ sources must be guarded by #if defined(__SIZEOF_INT128__) && !defined(_MSC_VER)
        final customUfuncsCpp = File(
          '${hookDir.path}/custom_ufuncs.cpp',
        ).readAsStringSync();
        expect(
          customUfuncsCpp,
          contains('#if defined(__SIZEOF_INT128__) && !defined(_MSC_VER)'),
          reason:
              'custom_ufuncs.cpp must guard __int128 behind #if defined(__SIZEOF_INT128__) && !defined(_MSC_VER) for MSVC/clang-cl/32-bit portability',
        );
        expect(
          customUfuncsCpp,
          isNot(contains('static_cast<unsigned long long>')),
          reason:
              'round_to_even_integer in custom_ufuncs.cpp must use fixed-width uint64_t instead of unsigned long long',
        );
        final commonHeaderSrc = File(
          '${hookDir.path}/ndarray_common.h',
        ).readAsStringSync();
        expect(
          commonHeaderSrc,
          contains('using ndarray_unsigned_arith_t ='),
          reason:
              'ndarray_common.h must promote narrow (<32-bit) integers to uint32_t in wrapping helpers to avoid C++ integral promotion to signed int',
        );
        expect(
          customUfuncsCpp,
          isNot(contains('((uint16_t)x * (uint16_t)x)')),
          reason:
              'custom_ufuncs.cpp must not multiply uint16_t values without uint32_t promotion (causes signed int overflow UB when >= 46341)',
        );
        expect(
          customUfuncsCpp,
          isNot(contains('(uint16_t)(x * x)')),
          reason:
              'custom_ufuncs.cpp must not multiply uint16_t x * x without uint32_t promotion (causes signed int overflow UB when >= 46341)',
        );

        // 2. nativeSourceFiles() in hashes.dart must include miniz.c and miniz.h
        final sourceFiles = nativeSourceFiles(
          hookDir.parent.uri,
        ).map((f) => f.uri.pathSegments.last).toSet();
        expect(sourceFiles, contains('miniz.c'));
        expect(sourceFiles, contains('miniz.h'));

        // 3. binaryUfunc must exhaustively switch on BinaryOp without a default: clause
        final ufuncMethods = File(
          '${libDir.path}/src/operations/math/ufunc_methods.dart',
        ).readAsStringSync();
        final binUfuncStart = ufuncMethods.indexOf('NDArray<R> binaryUfunc');
        final binUfuncEnd = ufuncMethods.indexOf('bool _isValueNaN');
        final binUfuncBody = ufuncMethods.substring(binUfuncStart, binUfuncEnd);
        expect(
          binUfuncBody,
          isNot(contains('default:')),
          reason:
              'binaryUfunc must exhaustively handle all BinaryOp values without a default: branch',
        );
        for (final op in BinaryOp.values) {
          expect(
            binUfuncBody,
            contains('BinaryOp.${op.name}'),
            reason: 'binaryUfunc must handle BinaryOp.${op.name}',
          );
        }

        // 4. Key files with native allocations must call checkNativeOom()
        for (final relPath in [
          'src/operations/math/ufunc_methods.dart',
          'src/operations/stats.dart',
          'src/operations/spacers.dart',
          'src/operations/sorting.dart',
          'src/operations/interpolation.dart',
          'src/operations/helpers.dart',
          'src/operations/calculus.dart',
          'src/operations/distance.dart',
          'src/operations/dsp.dart',
          'src/operations/linalg.dart',
          'src/operations/manipulation.dart',
          'src/operations/padding.dart',
          'src/operations/set_operations.dart',
          'src/operations/io.dart',
        ]) {
          final content = File('${libDir.path}/$relPath').readAsStringSync();
          expect(
            content,
            contains('checkNativeOom()'),
            reason: '$relPath must check native OOM via checkNativeOom()',
          );
        }

        // 5. DTypeSpec generic type parameters must have meaningful, non-single-letter names
        final ndarraySrc = File(
          '${libDir.path}/src/ndarray.dart',
        ).readAsStringSync();
        for (final paramName in [
          'RealTag extends DTypeTag',
          'Element',
          'RealFloatTag extends DTypeTag',
          'ComplexTag extends DTypeTag',
          'InexactTag extends DTypeTag',
          'AccumulatorTag extends DTypeTag',
          'DoublePrecisionTag extends DTypeTag',
          'DivideTag extends DTypeTag',
        ]) {
          expect(
            ndarraySrc,
            contains(paramName),
            reason:
                'DTypeSpec must declare descriptive type parameter `$paramName`',
          );
        }
        for (final decl in [
          'extension NDArrayBitwise<T extends BitwiseDType> on NDArray<T>',
          'extension NDArrayBitwiseSpec on NDArray<AnyBitwiseSpec>',
          'extension NDArrayShift<T extends IntegerDType> on NDArray<T>',
          'extension NDArrayShiftSpec on NDArray<AnyIntegerSpec>',
        ]) {
          expect(
            ndarraySrc,
            contains(decl),
            reason:
                'The bitwise/shift operators must be declared on the capability markers (so LUBs and marker-bounded generics keep them) with non-generic siblings on the run-time-checked rows: `$decl`',
          );
        }
        expect(
          ndarraySrc.contains('class BitwiseDType<'),
          isFalse,
          reason: 'BitwiseDType must be declared without type parameters.',
        );
        expect(
          ndarraySrc.contains('class IntegerDType<'),
          isFalse,
          reason: 'IntegerDType must be declared without type parameters.',
        );
      },
    );

    test(
      'No 8-argument DTypeSpec< bounds across pkgs/*/lib/ outside core table declarations and allow-listed two-projection functions (Rule 1)',
      () {
        const expectedCoreOwners = <String>{
          'DTypeSpec',
          'AnySpec',
          'AnyBitwiseSpec',
          'AnyIntegerSpec',
          'InexactSpec',
          'DivideSpec',
          'DoublePrecisionSpec',
          'Float64',
          'Float32',
          'Float16',
          'BFloat16',
          'Int64',
          'Int32',
          'Int16',
          'Int8',
          'Uint64',
          'Uint32',
          'Uint16',
          'Uint8',
          'Complex64',
          'Complex128',
          'Boolean',
        };
        const allowedTwoProjection = <String, Set<String>>{
          'pkgs/ndarray/lib/src/operations/linalg.dart': {
            'slogdet',
            'svd',
            'eigh',
          },
          'pkgs/gpuarray/lib/src/linalg/solvers.dart': {'lstsq', 'slogdet'},
          'pkgs/gpuarray/lib/src/linalg/decompositions.dart': {'svd', 'eigh'},
        };
        final expectedTwoProjectionSites = <String>{
          for (final entry in allowedTwoProjection.entries)
            for (final fn in entry.value) '${entry.key}:$fn',
        };

        final seenCoreOwners = <String>{};
        final seenTwoProjectionSites = <String>{};
        final violations = <String>[];

        final allPkgLibFiles = pkgsDir.existsSync()
            ? (pkgsDir
                  .listSync()
                  .whereType<Directory>()
                  .expand((d) => _dartFilesIn(Directory('${d.path}/lib')))
                  .toList()
                ..sort((a, b) => a.path.compareTo(b.path)))
            : libFiles;

        for (final file in allPkgLibFiles) {
          final relPath = _posix(
            file.path.substring(monorepoRoot.path.length + 1),
          );
          final parsed = parseFile(
            path: _native(file.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          final visitor = _DTypeSpecUsageVisitor(
            relPath: relPath,
            lineInfo: parsed.lineInfo,
            expectedCoreOwners: expectedCoreOwners,
            allowedTwoProjection: allowedTwoProjection,
            seenCoreOwners: seenCoreOwners,
            seenTwoProjectionSites: seenTwoProjectionSites,
            violations: violations,
          );
          parsed.unit.accept(visitor);
        }

        expect(
          violations,
          isEmpty,
          reason:
              '8-argument `DTypeSpec<...>` bounds are forbidden outside core table '
              'declarations and allow-listed two-projection functions:\n'
              '${violations.join('\n')}',
        );
        expect(
          seenCoreOwners,
          equals(expectedCoreOwners),
          reason:
              'Expected visitor to observe all 17 core DTypeSpec declarations in '
              'pkgs/ndarray/lib/src/ndarray.dart (DTypeSpec, AnySpec, and 15 tags).',
        );
        expect(
          seenTwoProjectionSites,
          equals(expectedTwoProjectionSites),
          reason:
              'Expected visitor to observe all 7 allow-listed two-projection functions '
              'across ndarray and gpuarray (no stale exemptions).',
        );
      },
    );

    test(
      'C++ Hardening Invariants: zero abort() calls, zero #define native_ symbol hacks, single canonical NoThrowBuffer in ndarray_common.h, and complete division error checks',
      () {
        final hookFiles = hookDir
            .listSync()
            .whereType<File>()
            .where((f) => f.path.endsWith('.cpp') || f.path.endsWith('.h'))
            .toList();

        final abortViolations = <String>[];
        final defineHackViolations = <String>[];
        final noThrowRedefViolations = <String>[];

        for (final file in hookFiles) {
          final baseName = file.uri.pathSegments.last;
          final stripped = _stripCppComments(file.readAsStringSync());
          if (RegExp(r'\babort\s*\(\s*\)').hasMatch(stripped)) {
            abortViolations.add(
              '$baseName: contains `abort()` call (return a safe fallback or error code instead).',
            );
          }
          if (file.path.endsWith('.cpp') &&
              RegExp(r'#\s*define\s+native_\w+').hasMatch(stripped)) {
            defineHackViolations.add(
              '$baseName: contains `#define native_...` symbol-renaming hack.',
            );
          }
          if (baseName != 'ndarray_common.h' &&
              RegExp(r'\bstruct\s+NoThrowBuffer\b').hasMatch(stripped)) {
            noThrowRedefViolations.add(
              '$baseName: redefines `struct NoThrowBuffer` (must use canonical definition in ndarray_common.h).',
            );
          }
        }

        final commonHeader = File(
          '${hookDir.path}/ndarray_common.h',
        ).readAsStringSync();
        expect(
          commonHeader,
          contains('struct NoThrowBuffer'),
          reason: 'ndarray_common.h must define canonical struct NoThrowBuffer',
        );
        expect(
          abortViolations,
          isEmpty,
          reason:
              'Forbidden abort() calls in hook/:\n${abortViolations.join('\n')}',
        );
        expect(
          defineHackViolations,
          isEmpty,
          reason:
              'Forbidden #define native_... workarounds in hook/:\n${defineHackViolations.join('\n')}',
        );
        expect(
          noThrowRedefViolations,
          isEmpty,
          reason:
              'Duplicate NoThrowBuffer definitions in hook/:\n${noThrowRedefViolations.join('\n')}',
        );

        // Complete get_and_reset_division_error() enforcement across all integer div/mod/at/reduceAt kernels
        final divKernelRegex = RegExp(
          r'\b(?:[vs]_(?:floordiv|remainder|fmod)_int\w*|s_at_\w+|[vs]_reduceat_\w+)\s*\(',
        );
        final divViolations = <String>[];
        for (final file in libFiles) {
          if (file.path.endsWith('ndarray_bindings.dart') ||
              file.path.endsWith('ndarray_extensions_bindings.dart')) {
            continue;
          }
          final content = file.readAsStringSync();
          if (divKernelRegex.hasMatch(content) &&
              !content.contains('get_and_reset_division_error()')) {
            divViolations.add(
              '${_posix(file.path)} invokes integer division/modulo/at/reduceAt native kernels without checking `get_and_reset_division_error()`.',
            );
          }
        }
        expect(divViolations, isEmpty, reason: divViolations.join('\n'));
      },
    );

    test(
      'Exact C Header <-> Dart @ffi.Native Signature & Type Parity across all bindings',
      () {
        final headerFiles = [
          File('${hookDir.path}/custom_ufuncs.h'),
          File('${hookDir.path}/custom_sorting.h'),
          File('${hookDir.path}/custom_indexing.h'),
          File('${hookDir.path}/npz_io.h'),
          File('${hookDir.path}/ndarray_common.h'),
        ];
        final headerMap = _parseCHeaderDeclarations(headerFiles);
        expect(
          headerMap.length,
          greaterThan(1500),
          reason: 'Expected >1500 C function declarations across hook/*.h',
        );

        final bindingFiles = [
          File('${libDir.path}/src/ndarray_bindings.dart'),
          File('${libDir.path}/src/ndarray_extensions_bindings.dart'),
        ];

        var totalNative = 0;
        final violations = <String>[];

        for (final bFile in bindingFiles) {
          final baseName = bFile.uri.pathSegments.last;
          final parsed = parseFile(
            path: _native(bFile.path),
            featureSet: featureSet,
            throwIfDiagnostics: false,
          );
          for (final decl in parsed.unit.declarations) {
            if (decl is FunctionDeclaration && decl.externalKeyword != null) {
              for (final meta in decl.metadata) {
                final metaName = meta.name.name;
                if (metaName == 'ffi.Native' || metaName == 'Native') {
                  final typeArgs = meta.typeArguments?.arguments;
                  if (typeArgs != null &&
                      typeArgs.length == 1 &&
                      typeArgs.first is GenericFunctionType) {
                    totalNative++;
                    final fnType = typeArgs.first as GenericFunctionType;
                    final fnName = decl.name.lexeme;
                    final ffiRet = fnType.returnType?.toSource() ?? 'ffi.Void';
                    final ffiParams = fnType.parameters.parameters
                        .map(_extractFfiParamType)
                        .toList();

                    final cDecls = headerMap[fnName];
                    if (cDecls == null || cDecls.isEmpty) {
                      violations.add(
                        '$baseName: `$fnName` is not declared in any hook/*.h file.',
                      );
                      continue;
                    }

                    for (final cDecl in cDecls) {
                      if (cDecl.paramTypes.length != ffiParams.length) {
                        violations.add(
                          '$baseName: `$fnName` has ${ffiParams.length} params in @ffi.Native, but ${cDecl.paramTypes.length} in ${cDecl.file}.',
                        );
                        continue;
                      }
                      if (!_cTypeMatchesFfi(cDecl.returnType, ffiRet)) {
                        violations.add(
                          '$baseName: `$fnName` return type `$ffiRet` does not match C return type `${cDecl.returnType}` in ${cDecl.file}.',
                        );
                      }
                      for (var i = 0; i < ffiParams.length; i++) {
                        if (!_cTypeMatchesFfi(
                          cDecl.paramTypes[i],
                          ffiParams[i],
                        )) {
                          violations.add(
                            '$baseName: `$fnName` param #${i + 1} type `${ffiParams[i]}` does not match C type `${cDecl.paramTypes[i]}` in ${cDecl.file}.',
                          );
                        }
                      }
                    }
                  }
                }
              }
            }
          }
        }

        expect(totalNative, greaterThan(800));
        expect(
          violations,
          isEmpty,
          reason:
              'C header <-> @ffi.Native signature parity violations:\n${violations.join('\n')}',
        );
      },
    );
  });
}

class _CFuncDecl {
  final String file;
  final String name;
  final String returnType;
  final List<String> paramTypes;

  _CFuncDecl(this.file, this.name, this.returnType, this.paramTypes);
}

String _expandUfuncMacros(String source) {
  final macroRows = <String, List<List<String>>>{};
  for (final macroName in [
    'GENERATE_COMMUTATIVE_COMBINATIONS',
    'GENERATE_OP_COMBINATIONS',
    'GENERATE_DIV_COMBINATIONS',
  ]) {
    final m = RegExp(
      '#define\\s+$macroName\\(OP,\\s*MACRO\\)\\s*((?:.*\\\\\\r?\\n)*.*)',
    ).firstMatch(source);
    if (m != null) {
      final body = m.group(1)!;
      final rows = <List<String>>[];
      for (final call in RegExp(
        r'MACRO\(\s*OP\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*\)',
      ).allMatches(body)) {
        rows.add([
          call.group(1)!,
          call.group(2)!,
          call.group(3)!,
          call.group(4)!,
          call.group(5)!,
          call.group(6)!,
        ]);
      }
      macroRows[macroName] = rows;
    }
  }

  final sb = StringBuffer(source);
  for (final inv in RegExp(
    r'\b(GENERATE_COMMUTATIVE_COMBINATIONS|GENERATE_OP_COMBINATIONS|GENERATE_DIV_COMBINATIONS)\(\s*(\w+)\s*,\s*DECLARE_FFI_HELPER\s*\)',
  ).allMatches(source)) {
    final macroName = inv.group(1)!;
    final op = inv.group(2)!;
    final rows = macroRows[macroName] ?? const [];
    for (final r in rows) {
      final taTok = r[0], tbTok = r[1], trTok = r[2];
      final ta = r[3], tb = r[4], tr = r[5];
      sb.writeln(
        'void v_${op}_${taTok}_${tbTok}_$trTok(const $ta *a, const $tb *b, $tr *res, int64_t size, const uint8_t *mask);',
      );
      sb.writeln(
        'void s_${op}_${taTok}_${tbTok}_$trTok(const $ta *a, const int64_t *stridesA, const $tb *b, const int64_t *stridesB, $tr *res, const int64_t *stridesRes, const int64_t *shape, int rank, const uint8_t *mask);',
      );
    }
  }
  return sb.toString();
}

String _stripCParamName(String rawParam) {
  final clean = rawParam
      .replaceAll(RegExp(r'\bRESTRICT\b'), '')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();
  final ptrMatch = RegExp(r'^(.*\*+)\s*([A-Za-z_]\w*)$').firstMatch(clean);
  if (ptrMatch != null) {
    final candName = ptrMatch.group(2)!;
    if (candName != 'const' && candName != 'restrict') {
      return ptrMatch.group(1)!.trim();
    }
  }
  final valMatch = RegExp(r'^(.+?)\s+([A-Za-z_]\w*)$').firstMatch(clean);
  if (valMatch != null) {
    final candName = valMatch.group(2)!;
    const typeKeywords = {
      'void',
      'char',
      'short',
      'int',
      'long',
      'float',
      'double',
      'signed',
      'unsigned',
      'bool',
      'const',
      'int64_t',
      'uint64_t',
      'int32_t',
      'uint32_t',
      'int16_t',
      'uint16_t',
      'int8_t',
      'uint8_t',
      'size_t',
      'cpx_t',
      'cpx_f_t',
      'complex128_t',
      'complex64_t',
    };
    if (!typeKeywords.contains(candName)) {
      return valMatch.group(1)!.trim();
    }
  }
  return clean;
}

Map<String, List<_CFuncDecl>> _parseCHeaderDeclarations(
  List<File> headerFiles,
) {
  final map = <String, List<_CFuncDecl>>{};
  for (final file in headerFiles) {
    final baseName = file.uri.pathSegments.last;
    var src = file.readAsStringSync();
    src = src.replaceAll(RegExp(r'/\*[\s\S]*?\*/'), '');
    src = src.replaceAll(RegExp(r'//[^\n]*'), '');
    if (baseName == 'custom_ufuncs.h') {
      src = _expandUfuncMacros(src);
    }
    src = src.replaceAll(
      RegExp(r'^\s*#(?:.*\\\r?\n)*.*$', multiLine: true),
      '',
    );
    src = src.replaceAll(RegExp(r'extern\s+"C"\s*\{'), '');
    while (RegExp(r'\{[^{}]*\}').hasMatch(src)) {
      src = src.replaceAll(RegExp(r'\{[^{}]*\}'), ';');
    }
    src = src.replaceAll(
      RegExp(r'[A-Za-z_]\w*\s*\(\s*\*\s*[A-Za-z_]\w*\s*\)\s*\([^()]*\)'),
      'void *fn_ptr',
    );

    final declRegex = RegExp(
      r'(?:NDARRAY_EXPORT|FFI_PLUGIN_EXPORT)?\s*((?:const\s+|unsigned\s+|signed\s+|struct\s+)*[A-Za-z_]\w*(?:\s*\*+)*)\s+([A-Za-z_]\w*)\s*\(([^;()]*)\)\s*;',
      multiLine: true,
    );
    for (final m in declRegex.allMatches(src)) {
      final ret = m.group(1)!.trim().replaceAll(RegExp(r'\s+'), ' ');
      final name = m.group(2)!.trim();
      if (name == 'typedef') continue;
      final paramsRaw = m.group(3)!.trim();
      final paramTypes = <String>[];
      if (paramsRaw.isNotEmpty && paramsRaw != 'void') {
        for (final p in paramsRaw.split(',')) {
          paramTypes.add(_stripCParamName(p));
        }
      }
      (map[name] ??= []).add(_CFuncDecl(baseName, name, ret, paramTypes));
    }
  }
  return map;
}

String _extractFfiParamType(FormalParameter p) {
  final src = p.toSource().trim();
  final name = p.name?.lexeme;
  if (name != null && name.isNotEmpty && src.endsWith(name)) {
    return src.substring(0, src.length - name.length).trim();
  }
  return src;
}

bool _cTypeMatchesFfi(String cType, String ffiType) {
  final c = cType
      .replaceAll(RegExp(r'\bconst\b'), '')
      .replaceAll(RegExp(r'\bRESTRICT\b'), '')
      .replaceAll(RegExp(r'\s+'), ' ')
      .trim();
  final f = ffiType.replaceAll(RegExp(r'\s+'), '');

  if (f.startsWith('ffi.Pointer<') || f.startsWith('Pointer<')) {
    return c.endsWith('*');
  }
  if (c.endsWith('*')) {
    return false;
  }

  return switch (f) {
    'ffi.Void' || 'Void' => c == 'void',
    'ffi.Int64' ||
    'Int64' => c == 'int64_t' || c == 'long long' || c == 'signed long long',
    'ffi.Uint64' || 'Uint64' => c == 'uint64_t',
    'ffi.UnsignedLongLong' || 'UnsignedLongLong' => c == 'unsigned long long',
    'ffi.Int32' ||
    'Int32' ||
    'ffi.Int' ||
    'Int' => c == 'int32_t' || c == 'int' || c == 'signed int',
    'ffi.Uint32' ||
    'Uint32' ||
    'ffi.UnsignedInt' ||
    'UnsignedInt' => c == 'uint32_t' || c == 'unsigned int' || c == 'unsigned',
    'ffi.Int16' ||
    'Int16' => c == 'int16_t' || c == 'short' || c == 'signed short',
    'ffi.Uint16' || 'Uint16' => c == 'uint16_t' || c == 'unsigned short',
    'ffi.Int8' || 'Int8' => c == 'int8_t' || c == 'signed char' || c == 'char',
    'ffi.Uint8' ||
    'Uint8' ||
    'ffi.Bool' ||
    'Bool' => c == 'uint8_t' || c == 'bool' || c == 'unsigned char',
    'ffi.Size' || 'Size' => c == 'size_t',
    'ffi.Double' || 'Double' => c == 'double',
    'ffi.Float' || 'Float' => c == 'float',
    'cpx_t' || 'Complex128Struct' => c == 'cpx_t' || c == 'complex128_t',
    'cpx_f_t' || 'Complex64Struct' => c == 'cpx_f_t' || c == 'complex64_t',
    _ => false,
  };
}

class _NDArrayMutatorAndOperatorVisitor extends RecursiveAstVisitor<void> {
  final Set<String> requiredWriteableMethods;
  final Set<String> sameDTypeOperators;
  final Set<String> foundMutators = {};
  final List<String> violations = [];

  _NDArrayMutatorAndOperatorVisitor({
    required this.requiredWriteableMethods,
    required this.sameDTypeOperators,
  });

  @override
  void visitClassDeclaration(ClassDeclaration node) {
    if (node.namePart.typeName.lexeme == 'NDArray') {
      super.visitClassDeclaration(node);
    }
  }

  @override
  void visitExtensionDeclaration(ExtensionDeclaration node) {
    const operatorExtensions = {
      'NDArrayDivide',
      'NDArrayBitwise',
      'NDArrayShift',
      'NDArrayBaseBitwise',
      'NDArrayBaseShift',
    };
    if (operatorExtensions.contains(node.name?.lexeme)) {
      super.visitExtensionDeclaration(node);
    }
  }

  @override
  void visitMethodDeclaration(MethodDeclaration member) {
    final name = member.name.lexeme;
    final bodySrc = member.body.toSource();
    if (requiredWriteableMethods.contains(name)) {
      foundMutators.add(name);
      if (!bodySrc.contains('!isWriteable')) {
        violations.add('NDArray.$name is missing `if (!isWriteable)` guard.');
      }
    }
    if (member.isOperator &&
        sameDTypeOperators.contains(name) &&
        member.parameters?.parameters.length == 1) {
      if (!bodySrc.contains('_withSameDTypeOperand')) {
        violations.add(
          'NDArray.operator $name must dispatch via `_withSameDTypeOperand` (never raw `as NDArray<T>`).',
        );
      }
    }
  }
}

class _ErrorMessageInterpolationVisitor extends RecursiveAstVisitor<void> {
  final String filePath;
  final dynamic lineInfo;
  final List<String> violations = [];

  static const _errorClasses = {
    'ArgumentError',
    'RangeError',
    'StateError',
    'UnsupportedError',
    'FormatException',
  };

  static final _brokenPattern = RegExp(
    r'(?:'
    r'was rank \)|'
    r'of rank \.|'
    r'of rank \x27|'
    r'of rank \x22|'
    r'\(was \)'
    r')',
  );

  _ErrorMessageInterpolationVisitor(this.filePath, this.lineInfo);

  @override
  void visitThrowExpression(ThrowExpression node) {
    _checkExpression(node.expression);
    super.visitThrowExpression(node);
  }

  void _checkExpression(Expression expr) {
    if (expr is InstanceCreationExpression) {
      final typeName = expr.constructorName.type.name.lexeme;
      final constructorName = expr.constructorName.name?.name;
      if (typeName == 'ArgumentError' && constructorName == null) {
        final line = lineInfo.getLocation(expr.offset).lineNumber;
        violations.add(
          '$filePath:$line — bare `ArgumentError(...)` is forbidden; use `ArgumentError.value(...)` instead.',
        );
      }
      if (_errorClasses.contains(typeName)) {
        for (final arg in expr.argumentList.arguments) {
          _inspectArgument(arg);
        }
      }
    } else if (expr is MethodInvocation) {
      final target = expr.target?.toSource();
      if (expr.methodName.name == 'ArgumentError' && target == null) {
        final line = lineInfo.getLocation(expr.offset).lineNumber;
        violations.add(
          '$filePath:$line — bare `ArgumentError(...)` is forbidden; use `ArgumentError.value(...)` instead.',
        );
      }
      if (target != null && _errorClasses.contains(target)) {
        for (final arg in expr.argumentList.arguments) {
          _inspectArgument(arg);
        }
      }
    }
  }

  void _inspectArgument(AstNode arg) {
    final finder = _BrokenStringVisitor(filePath, lineInfo, _brokenPattern);
    arg.accept(finder);
    violations.addAll(finder.violations);
  }
}

class _BrokenStringVisitor extends RecursiveAstVisitor<void> {
  final String filePath;
  final dynamic lineInfo;
  final RegExp pattern;
  final List<String> violations = [];

  _BrokenStringVisitor(this.filePath, this.lineInfo, this.pattern);

  @override
  void visitSimpleStringLiteral(SimpleStringLiteral node) {
    if (pattern.hasMatch(node.value)) {
      final line = lineInfo.getLocation(node.offset).lineNumber;
      violations.add(
        '$filePath:$line — broken string literal: "${node.value}"',
      );
    }
    super.visitSimpleStringLiteral(node);
  }

  @override
  void visitStringInterpolation(StringInterpolation node) {
    for (final element in node.elements) {
      if (element is InterpolationString && pattern.hasMatch(element.value)) {
        final line = lineInfo.getLocation(element.offset).lineNumber;
        violations.add(
          '$filePath:$line — broken interpolation string element: "${element.value}" in "${node.toSource()}"',
        );
      }
    }
    super.visitStringInterpolation(node);
  }
}

class _ResolvedSemanticVisitor extends RecursiveAstVisitor<void> {
  final String filePath;
  final dynamic lineInfo;
  final Set<ExecutableElement> usedExtFunctions;
  final List<String> violations = [];

  _ResolvedSemanticVisitor(this.filePath, this.lineInfo, this.usedExtFunctions);

  bool _isNDArrayType(DartType? type) =>
      type is InterfaceType && type.element.name == 'NDArray';

  @override
  void visitSimpleIdentifier(SimpleIdentifier node) {
    final el = node.element;
    if (el is ExecutableElement) {
      usedExtFunctions.add(el);
    }
    super.visitSimpleIdentifier(node);
  }

  @override
  void visitMethodInvocation(MethodInvocation node) {
    final isOperations = _posix(filePath).contains('/src/operations/');
    final targetType = node.realTarget?.staticType;

    // Receiver-type-aware ban on NDArray.toList() in lib/src/operations/
    if (isOperations &&
        _isNDArrayType(targetType) &&
        node.methodName.name == 'toList') {
      final line = lineInfo.getLocation(node.offset).lineNumber;
      violations.add(
        '$filePath:$line — `NDArray.toList()` called in operations (`${node.toSource()}`); use views, `NDIter`, or FFI pointers instead.',
      );
    }

    // Resolved DartType equality between ScratchArena.allocate<T>(...) and sizeOf<U>()
    if (node.target?.toSource() == 'ScratchArena' &&
        node.methodName.name == 'allocate') {
      final allocType = node.typeArgumentTypes?.firstOrNull;
      final arg = node.argumentList.arguments.firstOrNull;
      if (allocType != null && arg != null) {
        final sizeOfFinder = _FindSizeOfTypeVisitor();
        arg.accept(sizeOfFinder);
        final displayType = allocType.getDisplayString();
        const singleByteTypes = {
          'Uint8',
          'Int8',
          'Void',
          'Bool',
          'Char',
          'UnsignedChar',
          'SignedChar',
        };
        if (sizeOfFinder.sizeOfTypes.isEmpty &&
            !singleByteTypes.contains(displayType) &&
            !arg.toSource().contains('Bytes') &&
            !arg.toSource().contains('byteWidth')) {
          final line = lineInfo.getLocation(node.offset).lineNumber;
          violations.add(
            '$filePath:$line — `ScratchArena.allocate<$displayType>` byte count expression (`${arg.toSource()}`) is missing `ffi.sizeOf<$displayType>()`.',
          );
        }
        for (final sizeType in sizeOfFinder.sizeOfTypes) {
          if (allocType != sizeType) {
            final line = lineInfo.getLocation(node.offset).lineNumber;
            violations.add(
              '$filePath:$line — `ScratchArena.allocate<$displayType>` byte count uses mismatched `sizeOf<${sizeType.getDisplayString()}>()`.',
            );
          }
        }
      }
    }

    super.visitMethodInvocation(node);
  }

  @override
  void visitPropertyAccess(PropertyAccess node) {
    if (_posix(filePath).contains('/src/operations/') &&
        _isNDArrayType(node.realTarget.staticType) &&
        node.propertyName.name == 'data') {
      final line = lineInfo.getLocation(node.offset).lineNumber;
      violations.add(
        '$filePath:$line — `@internal` `NDArray.data` accessed in operations (`${node.toSource()}`).',
      );
    }
    super.visitPropertyAccess(node);
  }

  @override
  void visitPrefixedIdentifier(PrefixedIdentifier node) {
    if (_posix(filePath).contains('/src/operations/') &&
        _isNDArrayType(node.prefix.staticType) &&
        node.identifier.name == 'data') {
      final line = lineInfo.getLocation(node.offset).lineNumber;
      violations.add(
        '$filePath:$line — `@internal` `NDArray.data` accessed in operations (`${node.toSource()}`).',
      );
    }
    super.visitPrefixedIdentifier(node);
  }
}

class _FindSizeOfTypeVisitor extends RecursiveAstVisitor<void> {
  final List<DartType> sizeOfTypes = [];

  @override
  void visitMethodInvocation(MethodInvocation node) {
    if (node.methodName.name == 'sizeOf') {
      final t = node.typeArgumentTypes?.firstOrNull;
      if (t != null) sizeOfTypes.add(t);
    }
    super.visitMethodInvocation(node);
  }

  @override
  void visitFunctionExpressionInvocation(FunctionExpressionInvocation node) {
    if (node.function.toSource().endsWith('sizeOf')) {
      final t = node.typeArgumentTypes?.firstOrNull;
      if (t != null) sizeOfTypes.add(t);
    }
    super.visitFunctionExpressionInvocation(node);
  }
}

class _ScratchArenaVisitor extends RecursiveAstVisitor<void> {
  final String filePath;
  final dynamic lineInfo;
  final List<String> violations = [];

  _ScratchArenaVisitor(this.filePath, this.lineInfo);

  @override
  void visitVariableDeclarationStatement(VariableDeclarationStatement node) {
    for (final variable in node.variables.variables) {
      final init = variable.initializer;
      if (init != null && init.toSource() == 'ScratchArena.marker') {
        final markerName = variable.name.lexeme;
        final parent = node.parent;
        final List<Statement>? statements = switch (parent) {
          Block(:final statements) => statements,
          SwitchPatternCase(:final statements) => statements,
          SwitchCase(:final statements) => statements,
          SwitchDefault(:final statements) => statements,
          _ => null,
        };
        if (statements != null) {
          final idx = statements.indexOf(node);
          final hasTryFinallyReset = statements
              .skip(idx + 1)
              .whereType<TryStatement>()
              .any((tryStmt) {
                final finallySrc = tryStmt.finallyBlock?.toSource() ?? '';
                return finallySrc.contains('ScratchArena.reset($markerName)');
              });
          if (!hasTryFinallyReset) {
            final line = lineInfo.getLocation(node.offset).lineNumber;
            violations.add(
              '$filePath:$line — `ScratchArena.marker` stored in `$markerName` is not paired with `try { ... } finally { ScratchArena.reset($markerName); }`.',
            );
          }
        } else {
          final line = lineInfo.getLocation(node.offset).lineNumber;
          violations.add(
            '$filePath:$line — `ScratchArena.marker` must be declared in a Block or SwitchCase before a TryStatement.',
          );
        }
      }
    }
    super.visitVariableDeclarationStatement(node);
  }
}

class _UncheckedNativeCallVisitor extends RecursiveAstVisitor<void> {
  final String filePath;
  final dynamic lineInfo;
  final Set<String> intReturningNativeFunctions;
  final List<String> violations = [];

  _UncheckedNativeCallVisitor(
    this.filePath,
    this.lineInfo,
    this.intReturningNativeFunctions,
  );

  @override
  void visitMethodInvocation(MethodInvocation node) {
    final name = node.methodName.name;
    if (intReturningNativeFunctions.contains(name)) {
      if (node.parent is ExpressionStatement) {
        final line = lineInfo.getLocation(node.offset).lineNumber;
        violations.add(
          '$filePath:$line — return value of `$name(...)` is ignored.',
        );
      }
    }
    super.visitMethodInvocation(node);
  }
}

class _FinalizerExternalSizeVisitor extends RecursiveAstVisitor<void> {
  final String filePath;
  final dynamic lineInfo;
  final List<String> violations = [];

  _FinalizerExternalSizeVisitor(this.filePath, this.lineInfo);

  @override
  void visitMethodInvocation(MethodInvocation node) {
    if (node.methodName.name == 'attach') {
      for (final arg in node.argumentList.arguments) {
        if (arg.toSource().startsWith('externalSize:')) {
          final line = lineInfo.getLocation(arg.offset).lineNumber;
          violations.add(
            '$filePath:$line — `externalSize:` passed to `.attach(...)`.',
          );
        }
      }
    }
    super.visitMethodInvocation(node);
  }
}

class _DTypeSpecUsageVisitor extends RecursiveAstVisitor<void> {
  final String relPath;
  final dynamic lineInfo;
  final Set<String> expectedCoreOwners;
  final Map<String, Set<String>> allowedTwoProjection;
  final Set<String> seenCoreOwners;
  final Set<String> seenTwoProjectionSites;
  final List<String> violations;

  _DTypeSpecUsageVisitor({
    required this.relPath,
    required this.lineInfo,
    required this.expectedCoreOwners,
    required this.allowedTwoProjection,
    required this.seenCoreOwners,
    required this.seenTwoProjectionSites,
    required this.violations,
  });

  @override
  void visitClassDeclaration(ClassDeclaration node) {
    if (node.namePart.typeName.lexeme == 'DTypeSpec') {
      final line = lineInfo.getLocation(node.offset).lineNumber;
      final paramCount =
          node.namePart.typeParameters?.typeParameters.length ?? 0;
      if (relPath == 'pkgs/ndarray/lib/src/ndarray.dart' && paramCount == 8) {
        if (!seenCoreOwners.add('DTypeSpec')) {
          violations.add(
            '$relPath:$line — duplicate `DTypeSpec` class declaration.',
          );
        }
      } else {
        violations.add(
          '$relPath:$line — unexpected `DTypeSpec` class declaration (type parameter count: $paramCount).',
        );
      }
    }
    super.visitClassDeclaration(node);
  }

  @override
  void visitNamedType(NamedType node) {
    if (node.name.lexeme == 'DTypeSpec') {
      final line = lineInfo.getLocation(node.offset).lineNumber;
      final argCount = node.typeArguments?.arguments.length ?? 0;
      if (argCount != 8) {
        violations.add(
          '$relPath:$line — `DTypeSpec` referenced with $argCount type arguments (expected 8).',
        );
      } else if (relPath == 'pkgs/ndarray/lib/src/ndarray.dart') {
        AstNode? current = node.parent;
        String? ownerName;
        while (current != null) {
          if (current is ClassDeclaration) {
            ownerName = current.namePart.typeName.lexeme;
            break;
          } else if (current is GenericTypeAlias) {
            ownerName = current.name.lexeme;
            break;
          } else if (current is FunctionDeclaration) {
            ownerName = current.name.lexeme;
            break;
          } else if (current is ExtensionDeclaration) {
            ownerName = current.name?.lexeme ?? '<extension>';
            break;
          }
          current = current.parent;
        }
        if (ownerName != null && expectedCoreOwners.contains(ownerName)) {
          if (ownerName != 'DTypeSpec' && !seenCoreOwners.add(ownerName)) {
            violations.add(
              '$relPath:$line — duplicate 8-arg `DTypeSpec` in `$ownerName`.',
            );
          }
        } else {
          violations.add(
            '$relPath:$line — forbidden 8-arg `DTypeSpec<...>` bound in `${ownerName ?? '<unknown>'}`; use a single-slot `*Of<R>` projection interface instead.',
          );
        }
      } else {
        AstNode? current = node.parent;
        String? ownerFn;
        while (current != null) {
          if (current is FunctionDeclaration) {
            ownerFn = current.name.lexeme;
            break;
          }
          current = current.parent;
        }
        final allowedFns = allowedTwoProjection[relPath];
        if (ownerFn != null &&
            allowedFns != null &&
            allowedFns.contains(ownerFn)) {
          final site = '$relPath:$ownerFn';
          if (!seenTwoProjectionSites.add(site)) {
            violations.add(
              '$relPath:$line — duplicate 8-arg `DTypeSpec` bound in `$ownerFn`.',
            );
          }
        } else {
          violations.add(
            '$relPath:$line — forbidden 8-arg `DTypeSpec<...>` bound in `${ownerFn ?? '<unknown>'}`; use a single-slot `*Of<R>` projection interface instead.',
          );
        }
      }
    }
    super.visitNamedType(node);
  }
}
