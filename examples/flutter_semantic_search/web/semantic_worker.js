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

/**
 * ES-module Web Worker hosting `native_math.wasm` (OpenBLAS Wasm128, LAPACKE,
 * PocketFFT, and Google Highway SIMD128 `ndarray` kernels) alongside the
 * `dart2wasm`-compiled `semantic_worker.wasm` inference engine.
 *
 * Keeps all model loading, BERT forward passes, and LAPACK SVD projections off
 * the Flutter Web UI thread while caching Hugging Face `all-MiniLM-L6-v2`
 * weights in the browser Cache API.
 */

const DEFAULT_MODEL_BASE_URL =
  'https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/main';
const CACHE_NAME = 'scientific-dart-minilm-v1';

let runtimePromise = null;
let activeRequestId = null;
let activeInitAbortController = null;
let queue = Promise.resolve();

function sendMessage(obj) {
  self.postMessage(JSON.stringify(obj));
}

function sendProgress(requestId, status, progress) {
  if (requestId == null) return;
  sendMessage({
    type: 'progress',
    requestId,
    status,
    progress: typeof progress === 'number' ? progress : null,
  });
}

async function ensureWasmRuntime(requestId) {
  if (runtimePromise) {
    return runtimePromise;
  }
  runtimePromise = (async () => {
    sendProgress(
      requestId,
      'Loading native_math.wasm (OpenBLAS + Highway SIMD128)...',
      0.04,
    );
    const loaderUrl = new URL('./wasm/ndarray_wasm_loader.mjs', import.meta.url);
    const nativeUrl = new URL('./wasm/native_math.wasm', import.meta.url);
    const workerWasmUrl = new URL('./wasm/semantic_worker.wasm', import.meta.url);
    const workerMjsUrl = new URL('./wasm/semantic_worker.mjs', import.meta.url);

    globalThis._semanticWorkerProgress = (status, progress) => {
      sendProgress(activeRequestId, String(status), Number(progress));
    };

    const [{ instantiateDartWasmApp }, dartSupport] = await Promise.all([
      import(loaderUrl.href),
      import(workerMjsUrl.href),
    ]);

    await instantiateDartWasmApp({
      nativeMath: fetch(nativeUrl),
      dartWasm: fetch(workerWasmUrl),
      dartSupport,
    });

    if (typeof globalThis._semanticWorkerInitSynthetic !== 'function') {
      throw new Error(
        'semantic_worker.wasm did not register expected worker exports.',
      );
    }
    return true;
  })().catch((err) => {
    runtimePromise = null;
    throw err;
  });

  return runtimePromise;
}

function resolveModelBaseUrl(modelBaseUrl) {
  if (typeof modelBaseUrl === 'string') {
    const trimmed = modelBaseUrl.trim();
    if (
      trimmed.startsWith('http://') ||
      trimmed.startsWith('https://') ||
      trimmed.startsWith('/')
    ) {
      return trimmed.replace(/\/+$/, '');
    }
  }
  return DEFAULT_MODEL_BASE_URL;
}

async function openModelCache() {
  if (typeof caches === 'undefined') return null;
  try {
    return await caches.open(CACHE_NAME);
  } catch (_) {
    return null;
  }
}

async function fetchModelAsset(
  url,
  { asText = false, onChunk = null, signal = null } = {},
) {
  if (signal?.aborted) {
    throw new DOMException('Aborted', 'AbortError');
  }
  const cache = await openModelCache();
  if (cache) {
    try {
      const cached = await cache.match(url);
      if (cached && cached.ok) {
        return asText
          ? await cached.text()
          : new Uint8Array(await cached.arrayBuffer());
      }
    } catch (_) {
      // Ignore Cache API read failures and fall back to network.
    }
  }

  const response = await fetch(url, signal ? { signal } : undefined);
  if (!response.ok) {
    throw new Error(`Failed to download ${url} (HTTP ${response.status})`);
  }

  if (asText) {
    const text = await response.text();
    if (cache) {
      try {
        await cache.put(
          url,
          new Response(text, {
            headers: { 'content-type': 'application/json; charset=utf-8' },
          }),
        );
      } catch (_) {}
    }
    return text;
  }

  const totalHeader = response.headers.get('content-length');
  const totalBytes = totalHeader ? Number.parseInt(totalHeader, 10) : 0;

  let bytes;
  if (response.body && typeof response.body.getReader === 'function') {
    const reader = response.body.getReader();
    const chunks = [];
    let received = 0;
    let lastEmitMs = 0;
    try {
      while (true) {
        if (signal?.aborted) {
          await reader.cancel();
          throw new DOMException('Aborted', 'AbortError');
        }
        const { done, value } = await reader.read();
        if (done) break;
        chunks.push(value);
        received += value.byteLength;
        const now = performance.now();
        if (onChunk && now - lastEmitMs >= 100) {
          lastEmitMs = now;
          onChunk(received, totalBytes);
        }
      }
    } catch (err) {
      try {
        await reader.cancel();
      } catch (_) {}
      throw err;
    }
    if (onChunk) {
      onChunk(received, totalBytes || received);
    }
    bytes = new Uint8Array(received);
    let offset = 0;
    for (const chunk of chunks) {
      bytes.set(chunk, offset);
      offset += chunk.byteLength;
    }
  } else {
    bytes = new Uint8Array(await response.arrayBuffer());
    if (onChunk) {
      onChunk(bytes.byteLength, bytes.byteLength);
    }
  }

  if (cache) {
    try {
      await cache.put(
        url,
        new Response(bytes, {
          headers: { 'content-type': 'application/octet-stream' },
        }),
      );
    } catch (_) {
      // Storage quota exceeded or private browsing — keep running in-memory.
    }
  }

  return bytes;
}

async function handleRequest(msg) {
  const { requestId, op } = msg;
  activeRequestId = requestId;
  try {
    switch (op) {
      case 'init': {
        const controller = msg._abortController || new AbortController();
        const { signal } = controller;
        if (signal.aborted) {
          throw new DOMException('Initialization superseded', 'AbortError');
        }
        await ensureWasmRuntime(requestId);
        if (signal.aborted) {
          throw new DOMException('Initialization superseded', 'AbortError');
        }
        if (msg.mode === 'syntheticDemo') {
          const payload = globalThis._semanticWorkerInitSynthetic(
            msg.documentsJson,
          );
          sendMessage({ type: 'response', requestId, payload });
          return;
        }

        const baseUrl = resolveModelBaseUrl(msg.modelBaseUrl);
        sendProgress(requestId, 'Fetching config.json & tokenizer.json...', 0.08);
        const [configJson, tokenizerJson] = await Promise.all([
          fetchModelAsset(`${baseUrl}/config.json`, { asText: true, signal }),
          fetchModelAsset(`${baseUrl}/tokenizer.json`, {
            asText: true,
            signal,
          }),
        ]);

        sendProgress(
          requestId,
          'Downloading model.safetensors (~87 MiB, cached in browser)...',
          0.14,
        );
        const weightsBytes = await fetchModelAsset(
          `${baseUrl}/model.safetensors`,
          {
            asText: false,
            signal,
            onChunk: (received, total) => {
              if (signal.aborted) return;
              const recvMib = (received / (1024 * 1024)).toFixed(1);
              if (total > 0) {
                const totalMib = (total / (1024 * 1024)).toFixed(1);
                const frac = Math.min(0.78, 0.14 + 0.64 * (received / total));
                sendProgress(
                  requestId,
                  `Downloading model.safetensors (${recvMib} / ${totalMib} MiB)...`,
                  frac,
                );
              } else {
                sendProgress(
                  requestId,
                  `Downloading model.safetensors (${recvMib} MiB)...`,
                  0.45,
                );
              }
            },
          },
        );

        if (signal.aborted) {
          throw new DOMException('Initialization superseded', 'AbortError');
        }
        const payload = globalThis._semanticWorkerInitReal(
          configJson,
          tokenizerJson,
          weightsBytes,
          msg.documentsJson,
        );
        sendMessage({ type: 'response', requestId, payload });
        return;
      }

      case 'search': {
        await ensureWasmRuntime(requestId);
        const payload = globalThis._semanticWorkerSearch(
          msg.query,
          msg.topK ?? null,
        );
        sendMessage({ type: 'response', requestId, payload });
        return;
      }

      case 'addDocuments': {
        await ensureWasmRuntime(requestId);
        const payload = globalThis._semanticWorkerAddDocuments(
          msg.documentsJson,
          msg.activeQuery ?? '',
          msg.topK ?? null,
        );
        sendMessage({ type: 'response', requestId, payload });
        return;
      }

      case 'dispose': {
        if (typeof globalThis._semanticWorkerDispose === 'function') {
          globalThis._semanticWorkerDispose();
        }
        sendMessage({ type: 'response', requestId, payload: '{}' });
        return;
      }

      default:
        throw new Error(`Unsupported worker op: ${String(op)}`);
    }
  } finally {
    activeRequestId = null;
  }
}

self.onmessage = (event) => {
  const data = event.data;
  if (!data || typeof data.json !== 'string') return;
  let parsed;
  try {
    parsed = JSON.parse(data.json);
  } catch (err) {
    console.error('Invalid worker message JSON:', err);
    return;
  }
  if (parsed.op === 'init' || parsed.op === 'dispose') {
    if (activeInitAbortController) {
      activeInitAbortController.abort();
    }
    if (parsed.op === 'init') {
      const controller = new AbortController();
      activeInitAbortController = controller;
      parsed._abortController = controller;
    } else {
      activeInitAbortController = null;
    }
  }
  queue = queue.then(() =>
    handleRequest(parsed).catch((err) => {
      sendMessage({
        type: 'error',
        requestId: parsed.requestId,
        message: String(err && err.stack ? err.stack : err),
      });
    }),
  );
};
