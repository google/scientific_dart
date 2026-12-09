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
import 'dart:io';
import 'dart:isolate';

import 'package:ndarray/ndarray.dart';
import 'package:ndarray_transformer/ndarray_transformer.dart';

import 'corpus_data.dart';
import 'engine_types.dart';
import 'semantic_engine_interface.dart';
import 'semantic_index.dart';

/// Creates the platform-appropriate [SemanticEngine] (worker [Isolate] on VM).
SemanticEngine createSemanticEngine() => IsolateSemanticEngine();

/// Default local cache directory for downloaded `all-MiniLM-L6-v2` weights.
///
/// Uses `~/.cache/scientific_dart/all-MiniLM-L6-v2` on desktop,
/// `$HOME/Library/Caches/scientific_dart/all-MiniLM-L6-v2` on iOS, and the
/// app-private cache directory (from `TMPDIR` or `/proc/self/cmdline` package
/// name) on Android.
String defaultMiniLmCacheDir() {
  final sep = Platform.pathSeparator;
  final home =
      Platform.environment['HOME'] ?? Platform.environment['USERPROFILE'];
  final hasUsableHome = home != null && home.isNotEmpty && home != '/';

  if (Platform.isIOS && hasUsableHome) {
    return '$home${sep}Library${sep}Caches${sep}scientific_dart${sep}all-MiniLM-L6-v2';
  }

  if (Platform.isAndroid) {
    final tmpDir = Platform.environment['TMPDIR'];
    if (tmpDir != null && tmpDir.isNotEmpty && tmpDir != '/data/local/tmp') {
      return '$tmpDir${sep}scientific_dart${sep}all-MiniLM-L6-v2';
    }
    try {
      final rawCmd = File('/proc/self/cmdline').readAsStringSync();
      final pkg = rawCmd.split('\x00').first.trim();
      if (pkg.isNotEmpty && !pkg.contains('/')) {
        final appCache = Directory('/data/user/0/$pkg/cache');
        if (appCache.existsSync()) {
          return '${appCache.path}${sep}scientific_dart${sep}all-MiniLM-L6-v2';
        }
      }
    } catch (_) {
      // Fall through to systemTemp if /proc/self/cmdline is unavailable.
    }
    return '${Directory.systemTemp.path}${sep}scientific_dart_all-MiniLM-L6-v2';
  }

  if (hasUsableHome) {
    return '$home$sep.cache${sep}scientific_dart${sep}all-MiniLM-L6-v2';
  }
  return '${Directory.systemTemp.path}${sep}scientific_dart_all-MiniLM-L6-v2';
}

/// Returns `true` if all required Hugging Face files (`config.json`,
/// `tokenizer.json`, `model.safetensors`) are already cached in [modelDir].
bool hasCachedMiniLmModel([String? modelDir]) {
  final dirPath = modelDir ?? defaultMiniLmCacheDir();
  for (final fileName in requiredModelFiles) {
    final file = File('$dirPath${Platform.pathSeparator}$fileName');
    if (!file.existsSync() || file.lengthSync() <= 0) {
      return false;
    }
  }
  return true;
}

/// Persistent background-isolate implementation of [SemanticEngine].
///
/// Hosts `BertEncoder`, `WordPieceTokenizer`, the native corpus
/// `NDArray<Float32>` embedding matrix, and the `PcaProjector` entirely inside
/// a dedicated Dart worker `Isolate` so OpenBLAS/LAPACK/Highway SIMD execution
/// never blocks the Flutter UI isolate.
final class IsolateSemanticEngine implements SemanticEngine {
  Isolate? _isolate;
  ReceivePort? _mainReceivePort;
  ReceivePort? _exitReceivePort;
  SendPort? _workerSendPort;
  StreamSubscription<Object?>? _subscription;
  StreamSubscription<Object?>? _exitSubscription;
  Completer<SendPort>? _handshakeCompleter;
  Future<void>? _startFuture;
  Isolate? _downloadIsolate;
  ReceivePort? _downloadReceivePort;
  int _initGeneration = 0;
  int _downloadGeneration = 0;

  int _nextRequestId = 1;
  final Map<int, Completer<Object?>> _pending = <int, Completer<Object?>>{};
  final Map<int, void Function(String status, double? progress)>
  _progressCallbacks = <int, void Function(String status, double? progress)>{};

  EngineMode? _currentMode;
  EngineStatus _status = EngineStatus.idle;
  bool _isDisposed = false;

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
    final generation = ++_initGeneration;
    _cancelActiveDownload();

    final resolvedDir = modelDir ?? defaultMiniLmCacheDir();
    final needsDownload =
        mode == EngineMode.realMiniLm && !hasCachedMiniLmModel(resolvedDir);
    _status = needsDownload ? EngineStatus.downloading : EngineStatus.loading;

    try {
      if (needsDownload) {
        await _downloadModelCancellable(
          modelDir: resolvedDir,
          generation: generation,
          onProgress: (message, progress) {
            if (_isDisposed || generation != _initGeneration) return;
            _status = EngineStatus.downloading;
            onProgress?.call(message, progress);
          },
        );
        if (_isDisposed || generation != _initGeneration) {
          throw StateError('Model initialization was superseded.');
        }
        _status = EngineStatus.loading;
      }

      await _ensureWorkerStarted();
      if (_isDisposed || generation != _initGeneration) {
        throw StateError('Model initialization was superseded.');
      }

      final result =
          await _sendRequest(
                <String, Object?>{
                  'op': 'init',
                  'mode': mode,
                  'modelDir': resolvedDir,
                  'documents': List<CorpusDocument>.unmodifiable(
                    initialDocuments ?? showcaseCorpus,
                  ),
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
              )
              as EngineInitResult;
      if (_isDisposed || generation != _initGeneration) {
        throw StateError('Model initialization was superseded.');
      }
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
    final result = await _sendRequest(<String, Object?>{
      'op': 'search',
      'query': query,
      'topK': topK,
    });
    return result as SearchResponse;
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
    final result = await _sendRequest(<String, Object?>{
      'op': 'addDocuments',
      'documents': List<CorpusDocument>.unmodifiable(documents),
      'activeQuery': activeQuery,
      'topK': topK,
    });
    return result as AddDocumentResponse;
  }

  @override
  Future<void> dispose() async {
    if (_isDisposed) return;
    _isDisposed = true;
    _initGeneration++;
    _cancelActiveDownload();
    _status = EngineStatus.idle;

    Object? disposeError;
    StackTrace? disposeStack;
    try {
      if (_workerSendPort != null) {
        try {
          await _sendRequest(<String, Object?>{
            'op': 'dispose',
          }).timeout(const Duration(seconds: 5));
        } on StateError catch (e, st) {
          disposeError = e;
          disposeStack = st;
        } catch (_) {
          // Ensure the isolate is still terminated on timeout or worker exit.
        }
      }
    } finally {
      await _subscription?.cancel();
      _subscription = null;
      await _exitSubscription?.cancel();
      _exitSubscription = null;
      _mainReceivePort?.close();
      _mainReceivePort = null;
      _exitReceivePort?.close();
      _exitReceivePort = null;
      _workerSendPort = null;
      _startFuture = null;
      _isolate?.kill(priority: Isolate.immediate);
      _isolate = null;

      final handshake = _handshakeCompleter;
      _handshakeCompleter = null;
      if (handshake != null && !handshake.isCompleted) {
        handshake.completeError(
          StateError('IsolateSemanticEngine was disposed.'),
        );
      }

      for (final completer in _pending.values) {
        if (!completer.isCompleted) {
          completer.completeError(
            StateError('IsolateSemanticEngine was disposed.'),
          );
        }
      }
      _pending.clear();
      _progressCallbacks.clear();
    }

    if (disposeError != null) {
      Error.throwWithStackTrace(disposeError, disposeStack!);
    }
  }

  void _ensureNotDisposed() {
    if (_isDisposed) {
      throw StateError('IsolateSemanticEngine has already been disposed.');
    }
  }

  void _cancelActiveDownload() {
    _downloadIsolate?.kill(priority: Isolate.immediate);
    _downloadIsolate = null;
    _downloadReceivePort?.close();
    _downloadReceivePort = null;
  }

  /// Downloads Hugging Face weights in a dedicated cancellable isolate outside
  /// the main worker queue so switching to Offline Demo cancels immediately.
  Future<void> _downloadModelCancellable({
    required String modelDir,
    required int generation,
    required void Function(String status, double? progress) onProgress,
  }) async {
    final downloadGen = ++_downloadGeneration;
    onProgress(
      'Downloading sentence-transformers/all-MiniLM-L6-v2 (~87 MiB)...',
      0.05,
    );
    final receivePort = ReceivePort();
    final exitPort = ReceivePort();
    final completer = Completer<void>();
    completer.future.ignore();
    _downloadReceivePort = receivePort;

    final sub = receivePort.listen((Object? message) {
      if (message is! Map<Object?, Object?>) return;
      final type = message['type'] as String?;
      if (type == 'progress') {
        onProgress(
          message['status'] as String? ?? '',
          message['progress'] as double?,
        );
      } else if (type == 'done') {
        if (!completer.isCompleted) completer.complete();
      } else if (type == 'error') {
        if (!completer.isCompleted) {
          completer.completeError(
            StateError(message['message'] as String? ?? 'Download failed'),
          );
        }
      }
    });

    final exitSub = exitPort.listen((_) {
      if (!completer.isCompleted) {
        completer.completeError(StateError('Download cancelled.'));
      }
    });

    Isolate? isolate;
    try {
      isolate = await Isolate.spawn<Map<String, Object?>>(
        _downloadWorkerEntryPoint,
        <String, Object?>{
          'sendPort': receivePort.sendPort,
          'modelDir': modelDir,
        },
        onExit: exitPort.sendPort,
        debugName: 'scientific_dart_model_download',
      );
      if (_isDisposed || generation != _initGeneration) {
        isolate.kill(priority: Isolate.immediate);
        throw StateError('Model initialization was superseded.');
      }
      _downloadIsolate = isolate;
      await completer.future;
    } finally {
      if (identical(_downloadIsolate, isolate)) {
        _downloadIsolate = null;
      }
      if (identical(_downloadReceivePort, receivePort)) {
        _downloadReceivePort = null;
      }
      await sub.cancel();
      await exitSub.cancel();
      receivePort.close();
      exitPort.close();
      if ((_isDisposed || generation != _initGeneration) &&
          downloadGen == _downloadGeneration) {
        _cleanupPartialDownloads(modelDir);
      }
    }
  }

  void _cleanupPartialDownloads(String modelDir) {
    final sep = Platform.pathSeparator;
    for (final fileName in requiredModelFiles) {
      final partFile = File('$modelDir$sep$fileName.part');
      try {
        if (partFile.existsSync()) partFile.deleteSync();
      } catch (_) {}
    }
  }

  Future<void> _ensureWorkerStarted() {
    if (_workerSendPort != null) return Future<void>.value();
    return _startFuture ??= _startWorkerImpl().catchError((
      Object e,
      StackTrace st,
    ) {
      _startFuture = null;
      Error.throwWithStackTrace(e, st);
    });
  }

  Future<void> _startWorkerImpl() async {
    final receivePort = ReceivePort();
    final exitPort = ReceivePort();
    final handshake = Completer<SendPort>();
    handshake.future.ignore();

    _mainReceivePort = receivePort;
    _exitReceivePort = exitPort;
    _handshakeCompleter = handshake;

    _exitSubscription = exitPort.listen((_) {
      final err = StateError('Semantic worker isolate exited unexpectedly.');
      if (!handshake.isCompleted) {
        handshake.completeError(err);
      }
      if (identical(_handshakeCompleter, handshake)) {
        _handshakeCompleter = null;
      }
      if (identical(_mainReceivePort, receivePort)) {
        _mainReceivePort = null;
        _exitReceivePort = null;
        _subscription = null;
        _exitSubscription = null;
        _workerSendPort = null;
        _isolate = null;
        _startFuture = null;
      }
      if (!_isDisposed && _status != EngineStatus.idle) {
        _status = EngineStatus.error;
      }
      for (final completer in _pending.values) {
        if (!completer.isCompleted) {
          completer.completeError(err);
        }
      }
      _pending.clear();
      _progressCallbacks.clear();
      receivePort.close();
      exitPort.close();
    });

    _subscription = receivePort.listen((Object? message) {
      if (message is SendPort) {
        if (!handshake.isCompleted) {
          handshake.complete(message);
        }
        return;
      }
      if (message is! Map<Object?, Object?>) return;

      final type = message['type'] as String?;
      final requestId = message['requestId'] as int?;
      if (requestId == null) return;

      if (type == 'progress') {
        final callback = _progressCallbacks[requestId];
        if (callback != null) {
          final statusText = message['status'] as String? ?? '';
          final progress = message['progress'] as double?;
          callback(statusText, progress);
        }
        return;
      }

      _progressCallbacks.remove(requestId);
      final completer = _pending.remove(requestId);
      if (completer == null || completer.isCompleted) return;

      if (type == 'response') {
        completer.complete(message['value']);
      } else if (type == 'error') {
        final errorMessage = message['message'] as String? ?? 'Worker error';
        completer.completeError(StateError(errorMessage));
      }
    });

    final Isolate spawned;
    try {
      spawned = await Isolate.spawn<SendPort>(
        _workerEntryPoint,
        receivePort.sendPort,
        onExit: exitPort.sendPort,
        debugName: 'scientific_dart_semantic_engine',
      );
    } catch (_) {
      if (identical(_handshakeCompleter, handshake)) {
        _handshakeCompleter = null;
      }
      if (identical(_mainReceivePort, receivePort)) {
        _mainReceivePort = null;
        _exitReceivePort = null;
      }
      await _subscription?.cancel();
      _subscription = null;
      await _exitSubscription?.cancel();
      _exitSubscription = null;
      receivePort.close();
      exitPort.close();
      rethrow;
    }
    if (_isDisposed) {
      spawned.kill(priority: Isolate.immediate);
      if (identical(_handshakeCompleter, handshake)) {
        _handshakeCompleter = null;
      }
      await _subscription?.cancel();
      _subscription = null;
      await _exitSubscription?.cancel();
      _exitSubscription = null;
      receivePort.close();
      exitPort.close();
      throw StateError('IsolateSemanticEngine was disposed during startup.');
    }
    _isolate = spawned;
    final sendPort = await handshake.future;
    if (identical(_handshakeCompleter, handshake)) {
      _handshakeCompleter = null;
    }
    if (_isDisposed) {
      spawned.kill(priority: Isolate.immediate);
      throw StateError('IsolateSemanticEngine was disposed during startup.');
    }
    _workerSendPort = sendPort;
  }

  Future<Object?> _sendRequest(
    Map<String, Object?> payload, {
    void Function(String status, double? progress)? onProgress,
  }) {
    final sendPort = _workerSendPort;
    if (sendPort == null) {
      throw StateError('Worker isolate is not running.');
    }
    final requestId = _nextRequestId++;
    final completer = Completer<Object?>();
    _pending[requestId] = completer;
    if (onProgress != null) {
      _progressCallbacks[requestId] = onProgress;
    }
    sendPort.send(<String, Object?>{'requestId': requestId, ...payload});
    return completer.future;
  }
}

/// One-shot isolate entrypoint for cancellable Hugging Face downloads.
Future<void> _downloadWorkerEntryPoint(Map<String, Object?> args) async {
  final sendPort = args['sendPort']! as SendPort;
  final modelDir = args['modelDir']! as String;
  try {
    var stepIndex = 0;
    await downloadHuggingFaceModel(
      targetDir: Directory(modelDir),
      onProgress: (String msg) {
        if (msg.startsWith('Saved') || msg.startsWith('Cached')) {
          stepIndex++;
        }
        final fraction = (stepIndex / requiredModelFiles.length).clamp(
          0.08,
          0.75,
        );
        sendPort.send(<String, Object?>{
          'type': 'progress',
          'status': msg,
          'progress': fraction,
        });
      },
    );
    sendPort.send(const <String, Object?>{'type': 'done'});
  } catch (e, st) {
    sendPort.send(<String, Object?>{'type': 'error', 'message': '$e\n$st'});
  }
}

/// Top-level worker isolate entrypoint holding all native `NDArray` state.
void _workerEntryPoint(SendPort mainSendPort) {
  final workerReceivePort = ReceivePort();
  mainSendPort.send(workerReceivePort.sendPort);

  final state = _WorkerState(mainSendPort);
  var queue = Future<void>.value();
  late final StreamSubscription<Object?> sub;
  sub = workerReceivePort.listen((Object? rawMessage) {
    if (rawMessage is! Map<Object?, Object?>) return;
    final requestId = rawMessage['requestId'] as int?;
    final op = rawMessage['op'] as String?;
    if (requestId == null || op == null) return;

    queue = queue.then((_) async {
      try {
        switch (op) {
          case 'init':
            final result = await state.handleInit(
              requestId: requestId,
              mode: rawMessage['mode']! as EngineMode,
              modelDir: rawMessage['modelDir']! as String,
              documents: (rawMessage['documents']! as List<Object?>)
                  .cast<CorpusDocument>(),
            );
            mainSendPort.send(<String, Object?>{
              'type': 'response',
              'requestId': requestId,
              'value': result,
            });
          case 'search':
            final result = state.handleSearch(
              query: rawMessage['query']! as String,
              topK: rawMessage['topK'] as int?,
            );
            mainSendPort.send(<String, Object?>{
              'type': 'response',
              'requestId': requestId,
              'value': result,
            });
          case 'addDocuments':
            final result = state.handleAddDocuments(
              documents: (rawMessage['documents']! as List<Object?>)
                  .cast<CorpusDocument>(),
              activeQuery: rawMessage['activeQuery'] as String?,
              topK: rawMessage['topK'] as int?,
            );
            mainSendPort.send(<String, Object?>{
              'type': 'response',
              'requestId': requestId,
              'value': result,
            });
          case 'dispose':
            state.disposeAll();
            if (NDArray.trackAllocations) {
              NDArray.checkNoLeaks();
            }
            mainSendPort.send(<String, Object?>{
              'type': 'response',
              'requestId': requestId,
              'value': true,
            });
            await sub.cancel();
            workerReceivePort.close();
          default:
            throw ArgumentError.value(
              op,
              'op',
              'Must be a supported worker op',
            );
        }
      } catch (e, st) {
        mainSendPort.send(<String, Object?>{
          'type': 'error',
          'requestId': requestId,
          'message': '$e\n$st',
        });
      }
    });
  });
}

final class _WorkerState {
  final SendPort _mainSendPort;
  final SemanticIndex _index = SemanticIndex(
    backendLabel: 'OpenBLAS + Highway SIMD',
  );

  _WorkerState(this._mainSendPort);

  void _sendProgress(int requestId, String status, [double? progress]) {
    _mainSendPort.send(<String, Object?>{
      'type': 'progress',
      'requestId': requestId,
      'status': status,
      'progress': progress,
    });
  }

  void disposeAll() => _index.dispose();

  Future<EngineInitResult> handleInit({
    required int requestId,
    required EngineMode mode,
    required String modelDir,
    required List<CorpusDocument> documents,
  }) async {
    void onProgress(String status, double progress) =>
        _sendProgress(requestId, status, progress);

    switch (mode) {
      case EngineMode.syntheticDemo:
        return _index.initializeSynthetic(
          documents: documents,
          onProgress: onProgress,
        );

      case EngineMode.realMiniLm:
        if (!hasCachedMiniLmModel(modelDir)) {
          throw StateError(
            'Missing cached all-MiniLM-L6-v2 model files in $modelDir.',
          );
        }
        final watch = Stopwatch()..start();
        _index.dispose();
        _sendProgress(
          requestId,
          'Loading all-MiniLM-L6-v2 safetensors into native NDArray memory...',
          0.80,
        );
        final loaded = BertEncoder.fromDirectory(Directory(modelDir));
        return _index.initializeWithEncoder(
          mode: EngineMode.realMiniLm,
          encoder: loaded.encoder,
          tokenizer: loaded.tokenizer,
          documents: documents,
          parameterCount: 22713216,
          modelLabel: 'all-MiniLM-L6-v2',
          stopwatch: watch,
          onProgress: onProgress,
        );
    }
  }

  SearchResponse handleSearch({required String query, int? topK}) =>
      _index.search(query: query, topK: topK);

  AddDocumentResponse handleAddDocuments({
    required List<CorpusDocument> documents,
    required String? activeQuery,
    int? topK,
  }) => _index.addDocuments(
    documents: documents,
    activeQuery: activeQuery,
    topK: topK,
  );
}
