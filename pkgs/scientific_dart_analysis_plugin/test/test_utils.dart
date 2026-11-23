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

import 'package:analyzer/analysis_rule/rule_context.dart';
import 'package:analyzer/dart/analysis/results.dart';
import 'package:analyzer/diagnostic/diagnostic.dart';
import 'package:analyzer/error/listener.dart';
import 'package:analyzer/src/analysis_rule/rule_context.dart';
import 'package:analyzer/src/lint/linter_visitor.dart';
import 'package:scientific_dart_analysis_plugin/scientific_dart_analysis_plugin.dart';

/// Walks upward from [Directory.current] to locate the `scientific_dart`
/// workspace root.
Directory findWorkspaceRoot() {
  var dir = Directory.current;
  while (true) {
    if (File.fromUri(dir.uri.resolve('pubspec.yaml')).existsSync() &&
        Directory.fromUri(dir.uri.resolve('pkgs/ndarray')).existsSync()) {
      return dir;
    }
    final parent = dir.parent;
    if (parent.path == dir.path) {
      throw StateError(
        'Could not locate scientific_dart_workspace root directory.',
      );
    }
    dir = parent;
  }
}

/// Runs [rules] (defaulting to [createAllScientificDartRules]) against a
/// resolved compilation unit [unitResult] and returns all reported
/// [Diagnostic]s.
List<Diagnostic> runScientificDartLintsOnUnit(
  ResolvedUnitResult unitResult, {
  List<AnalysisRule>? rules,
}) {
  final activeRules = rules ?? createAllScientificDartRules();
  final recordingListener = RecordingDiagnosticListener();
  final reporter = DiagnosticReporter(
    recordingListener,
    unitResult.libraryElement.firstFragment.source,
  );

  final contextUnit = RuleContextUnit(
    file: unitResult.file,
    content: unitResult.content,
    diagnosticReporter: reporter,
    unit: unitResult.unit,
  );
  final ruleContext = RuleContextWithResolvedResults(
    [contextUnit],
    contextUnit,
    unitResult.typeProvider,
    unitResult.typeSystem,
    null,
  )..currentUnit = contextUnit;

  final visitorRegistry = RuleVisitorRegistryImpl(enableTiming: false);
  for (final rule in activeRules) {
    rule.reporter = reporter;
    rule.registerNodeProcessors(visitorRegistry, ruleContext);
  }

  final astVisitor = AnalysisRuleVisitor(
    visitorRegistry,
    shouldPropagateExceptions: true,
  );
  unitResult.unit.accept(astVisitor);
  astVisitor.afterLibrary();

  return recordingListener.diagnostics;
}
