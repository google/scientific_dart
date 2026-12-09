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

/// Dart Analysis Server plugin entrypoint for `scientific_dart_analysis_plugin`.
library;

import 'package:scientific_dart_analysis_plugin/scientific_dart_analysis_plugin.dart';

/// Entrypoint discovered by the Dart analysis server when
/// `scientific_dart_analysis_plugin` is configured under the `plugins:`
/// section of `analysis_options.yaml`.
final plugin = ScientificDartAnalysisPlugin();
