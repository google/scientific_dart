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

/// `dart2wasm` worker entrypoint executing `package:ndarray` +
/// `package:ndarray_transformer` + live 2D LAPACK SVD PCA inside a browser Web
/// Worker backed by `native_math.wasm`.
///
/// Compiled and staged into `web/wasm/` (using the derived package config at
/// `examples/flutter_semantic_search/.dart_tool/wasm_worker_package_config.json`)
/// via:
/// ```bash
/// cd examples/flutter_semantic_search
/// dart tool/build_web.dart --skip-flutter-build
/// ```
library;

import 'dart:convert';
import 'dart:js_interop';

import 'package:flutter_semantic_search/engine/engine_codec.dart';
import 'package:flutter_semantic_search/engine/engine_types.dart';
import 'package:flutter_semantic_search/engine/semantic_index.dart';
import 'package:ndarray_transformer/ndarray_transformer.dart';

@JS('globalThis._semanticWorkerProgress')
external JSFunction? get _jsProgress;

@JS('globalThis._semanticWorkerInitSynthetic')
external set _jsInitSynthetic(JSFunction fn);

@JS('globalThis._semanticWorkerInitReal')
external set _jsInitReal(JSFunction fn);

@JS('globalThis._semanticWorkerSearch')
external set _jsSearch(JSFunction fn);

@JS('globalThis._semanticWorkerAddDocuments')
external set _jsAddDocuments(JSFunction fn);

@JS('globalThis._semanticWorkerDispose')
external set _jsDispose(JSFunction fn);

final SemanticIndex _index = SemanticIndex(
  backendLabel: 'Wasm128 · OpenBLAS + Highway SIMD',
);

void _emitProgress(String status, double progress) {
  final fn = _jsProgress;
  if (fn != null) {
    fn.callAsFunction(null, status.toJS, progress.toJS);
  }
}

void main() {
  _jsInitSynthetic = ((JSString documentsJson) {
    final docs = decodeCorpusDocuments(documentsJson.toDart);
    final result = _index.initializeSynthetic(
      documents: docs,
      onProgress: _emitProgress,
    );
    return jsonEncode(engineInitResultToJson(result)).toJS;
  }).toJS;

  _jsInitReal =
      ((
            JSString configJson,
            JSString tokenizerJson,
            JSUint8Array weightsBytes,
            JSString documentsJson,
          ) {
            final docs = decodeCorpusDocuments(documentsJson.toDart);
            final watch = Stopwatch()..start();
            _index.dispose();

            _emitProgress(
              'Loading all-MiniLM-L6-v2 safetensors into Wasm linear memory...',
              0.82,
            );
            final config = BertConfig.fromJson(
              jsonDecode(configJson.toDart) as Map<String, Object?>,
            );
            final tokenizer = WordPieceTokenizer.fromTokenizerJson(
              tokenizerJson.toDart,
            );
            final st = SafetensorsFile.fromBytes(weightsBytes.toDart);
            late final BertEncoder encoder;
            try {
              final weights = BertWeights.fromSafetensors(st, config);
              encoder = BertEncoder(config: config, weights: weights);
            } finally {
              st.close();
            }

            final result = _index.initializeWithEncoder(
              mode: EngineMode.realMiniLm,
              encoder: encoder,
              tokenizer: tokenizer,
              documents: docs,
              parameterCount: 22713216,
              modelLabel: 'all-MiniLM-L6-v2',
              stopwatch: watch,
              onProgress: _emitProgress,
            );
            return jsonEncode(engineInitResultToJson(result)).toJS;
          })
          .toJS;

  _jsSearch = ((JSString query, JSNumber? topK) {
    final result = _index.search(query: query.toDart, topK: topK?.toDartInt);
    return jsonEncode(searchResponseToJson(result)).toJS;
  }).toJS;

  _jsAddDocuments =
      ((JSString documentsJson, JSString activeQuery, JSNumber? topK) {
        final docs = decodeCorpusDocuments(documentsJson.toDart);
        final queryStr = activeQuery.toDart;
        final result = _index.addDocuments(
          documents: docs,
          activeQuery: queryStr.isEmpty ? null : queryStr,
          topK: topK?.toDartInt,
        );
        return jsonEncode(addDocumentResponseToJson(result)).toJS;
      }).toJS;

  _jsDispose = (() {
    _index.dispose();
  }).toJS;
}
