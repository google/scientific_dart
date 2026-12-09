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

import 'dart:async';
import 'dart:convert';
import 'dart:js_interop';
import 'dart:js_interop_unsafe';

import 'package:web/web.dart' as web;

import 'corpus_data.dart';
import 'engine_codec.dart';
import 'engine_types.dart';
import 'semantic_engine_interface.dart';

/// Creates the platform-appropriate [SemanticEngine] (Web Worker Wasm on Web).
SemanticEngine createSemanticEngine() => WebWorkerSemanticEngine();

/// Browser Web Worker implementation of [SemanticEngine].
///
/// Offloads `native_math.wasm` (OpenBLAS Wasm128, LAPACKE, Highway SIMD) and
/// `semantic_worker.wasm` (`dart2wasm` + `package:ndarray` +
/// `package:ndarray_transformer`) into a dedicated ES-module Web Worker
/// (`semantic_worker.js`) so the Flutter Web UI remains responsive at 60fps
/// while loading weights and executing transformer inference.
final class WebWorkerSemanticEngine implements SemanticEngine {
  web.Worker? _worker;
  int _nextRequestId = 1;
  final Map<int, Completer<String>> _pending = <int, Completer<String>>{};
  final Map<int, void Function(String status, double? progress)>
  _progressCallbacks = <int, void Function(String status, double? progress)>{};

  EngineMode? _currentMode;
  EngineStatus _status = EngineStatus.idle;
  bool _isDisposed = false;
  int _initGeneration = 0;

  @override
  EngineMode? get currentMode => _currentMode;

  @override
  EngineStatus get status => _status;

  @override
  bool get isDisposed => _isDisposed;

  @override
  Future<EngineInitResult> initialize(
    EngineMode mode, {
    String? modelDir,
    List<CorpusDocument>? initialDocuments,
    void Function(String status, double? progress)? onProgress,
  }) async {
    _ensureNotDisposed();
    _ensureWorkerStarted();
    final generation = ++_initGeneration;

    _status = mode == EngineMode.realMiniLm
        ? EngineStatus.downloading
        : EngineStatus.loading;

    final docs = List<CorpusDocument>.unmodifiable(
      initialDocuments ?? showcaseCorpus,
    );

    try {
      final rawJson = await _sendRequest(
        <String, Object?>{
          'op': 'init',
          'mode': mode.name,
          'modelBaseUrl': modelDir,
          'documentsJson': encodeCorpusDocuments(docs),
        },
        onProgress: (message, progress) {
          if (_isDisposed || generation != _initGeneration) return;
          if (message.toLowerCase().contains('download')) {
            _status = EngineStatus.downloading;
          } else if (_status == EngineStatus.downloading) {
            _status = EngineStatus.loading;
          }
          onProgress?.call(message, progress);
        },
      );
      if (_isDisposed || generation != _initGeneration) {
        throw StateError('Model initialization was superseded.');
      }
      final result = engineInitResultFromJson(
        jsonDecode(rawJson) as Map<String, Object?>,
      );
      _currentMode = mode;
      _status = EngineStatus.ready;
      return result;
    } catch (_) {
      if (!_isDisposed && generation == _initGeneration) {
        _status = EngineStatus.error;
      }
      rethrow;
    }
  }

  @override
  Future<SearchResponse> search(String query, {int? topK}) async {
    _ensureNotDisposed();
    if (_status != EngineStatus.ready) {
      throw StateError(
        'Cannot search before initialize() completes (status: $_status).',
      );
    }
    if (topK != null && topK <= 0) {
      throw ArgumentError.value(topK, 'topK', 'Must be positive');
    }
    final rawJson = await _sendRequest(<String, Object?>{
      'op': 'search',
      'query': query,
      'topK': topK,
    });
    return searchResponseFromJson(jsonDecode(rawJson) as Map<String, Object?>);
  }

  @override
  Future<AddDocumentResponse> addDocument(
    CorpusDocument document, {
    String? activeQuery,
    int? topK,
  }) => addDocuments(
    <CorpusDocument>[document],
    activeQuery: activeQuery,
    topK: topK,
  );

  @override
  Future<AddDocumentResponse> addDocuments(
    List<CorpusDocument> documents, {
    String? activeQuery,
    int? topK,
  }) async {
    _ensureNotDisposed();
    if (_status != EngineStatus.ready) {
      throw StateError(
        'Cannot addDocuments before initialize() completes (status: $_status).',
      );
    }
    if (documents.isEmpty) {
      throw ArgumentError.value(documents, 'documents', 'Must not be empty');
    }
    if (topK != null && topK <= 0) {
      throw ArgumentError.value(topK, 'topK', 'Must be positive');
    }
    final rawJson = await _sendRequest(<String, Object?>{
      'op': 'addDocuments',
      'documentsJson': encodeCorpusDocuments(documents),
      'activeQuery': activeQuery ?? '',
      'topK': topK,
    });
    return addDocumentResponseFromJson(
      jsonDecode(rawJson) as Map<String, Object?>,
    );
  }

  @override
  Future<void> dispose() async {
    if (_isDisposed) return;
    _isDisposed = true;
    _initGeneration++;
    _status = EngineStatus.idle;

    final worker = _worker;
    _worker = null;
    if (worker != null) {
      try {
        await _sendRequestOnWorker(worker, <String, Object?>{
          'op': 'dispose',
        }).timeout(const Duration(seconds: 2));
      } catch (_) {
        // Ignore teardown timeouts when closing the worker.
      } finally {
        worker.terminate();
      }
    }

    for (final completer in _pending.values) {
      if (!completer.isCompleted) {
        completer.completeError(
          StateError('WebWorkerSemanticEngine was disposed.'),
        );
      }
    }
    _pending.clear();
    _progressCallbacks.clear();
  }

  void _ensureNotDisposed() {
    if (_isDisposed) {
      throw StateError('WebWorkerSemanticEngine has already been disposed.');
    }
  }

  void _ensureWorkerStarted() {
    if (_worker != null) return;

    final baseUri = Uri.parse(web.document.baseURI);
    final workerUrl = baseUri.resolve('semantic_worker.js').toString();
    final worker = web.Worker(
      workerUrl.toJS,
      web.WorkerOptions(type: 'module'),
    );

    worker.onmessage = ((web.MessageEvent event) {
      final raw = event.data;
      if (raw == null || !raw.isA<JSString>()) return;
      final decoded =
          jsonDecode((raw as JSString).toDart) as Map<String, Object?>;
      final type = decoded['type'] as String?;
      final requestId = (decoded['requestId'] as num?)?.toInt();
      if (requestId == null) return;

      if (type == 'progress') {
        final callback = _progressCallbacks[requestId];
        if (callback != null) {
          final statusText = decoded['status'] as String? ?? '';
          final progress = (decoded['progress'] as num?)?.toDouble();
          callback(statusText, progress);
        }
        return;
      }

      _progressCallbacks.remove(requestId);
      final completer = _pending.remove(requestId);
      if (completer == null || completer.isCompleted) return;

      if (type == 'response') {
        completer.complete(decoded['payload'] as String? ?? '{}');
      } else if (type == 'error') {
        completer.completeError(
          StateError(decoded['message'] as String? ?? 'Web Worker error'),
        );
      }
    }).toJS;

    worker.onerror = ((web.Event event) {
      var msg = '';
      if (event.isA<web.ErrorEvent>()) {
        msg = (event as web.ErrorEvent).message;
      }
      if (msg.isEmpty) {
        msg =
            'Semantic Wasm Web Worker failed to load or crashed '
            '(ensure semantic_worker.js and web/wasm/* are staged).';
      }
      if (identical(_worker, worker)) {
        _worker = null;
      }
      if (!_isDisposed) {
        _status = EngineStatus.error;
      }
      worker.terminate();
      for (final completer in _pending.values) {
        if (!completer.isCompleted) {
          completer.completeError(StateError(msg));
        }
      }
      _pending.clear();
      _progressCallbacks.clear();
    }).toJS;

    _worker = worker;
  }

  Future<String> _sendRequest(
    Map<String, Object?> payload, {
    void Function(String status, double? progress)? onProgress,
  }) {
    final worker = _worker;
    if (worker == null) {
      throw StateError('Web Worker is not running.');
    }
    return _sendRequestOnWorker(worker, payload, onProgress: onProgress);
  }

  Future<String> _sendRequestOnWorker(
    web.Worker worker,
    Map<String, Object?> payload, {
    void Function(String status, double? progress)? onProgress,
  }) {
    final requestId = _nextRequestId++;
    final completer = Completer<String>();
    _pending[requestId] = completer;
    if (onProgress != null) {
      _progressCallbacks[requestId] = onProgress;
    }
    final envelope = JSObject();
    envelope.setProperty(
      'json'.toJS,
      jsonEncode(<String, Object?>{'requestId': requestId, ...payload}).toJS,
    );
    worker.postMessage(envelope);
    return completer.future;
  }
}
