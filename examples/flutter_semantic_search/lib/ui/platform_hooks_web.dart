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

import 'dart:js_interop';

import 'package:web/web.dart' as web;

/// Logs a showcase synchronization marker to the browser console on Web.
Future<void> emitShowcaseMarker(String marker) async {
  web.console.log(marker.toJS);
}

/// No-op on Web where browser tabs cannot self-terminate.
void exitShowcaseApp() {}

/// Reads URL query parameters (`?mode=synthetic&demo=1&query=...`) on Web.
Map<String, String> platformQueryParameters() => Uri.base.queryParameters;
