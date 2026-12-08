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
 * Shared ES-module loader for `package:ndarray` compiled with
 * `dart compile wasm --extra-compiler-option=--enable-experimental-ffi`.
 *
 * Works in browsers, Web Workers, and Node.js (>= 22) with zero external
 * dependencies. Instantiates `native_math.wasm` (OpenBLAS, LAPACKE, PocketFFT,
 * miniz, and `ndarray` C++ kernels) and wires its linear memory and exported
 * `@ffi.Native` symbols into a `dart2wasm` module's `additionalImports`.
 */

/**
 * Default Wasm import namespaces used by `scientific_dart` `@ffi.Native`
 * bindings (`ndarray`, `openblas`, `pocketfft`, and `package:ffi`).
 */
export const DEFAULT_FFI_MODULE_NAMES = Object.freeze([
  'ffi',
  'package:ndarray/ndarray',
  'package:ndarray/ndarray_cpu_check',
  'package:pocketfft/pocketfft',
  'package:openblas/openblas',
  'package:openblas/openblas_extensions',
]);

const WASI_EBADF = 8;
const WASI_ENOSYS = 52;

/**
 * Creates a minimal `wasi_snapshot_preview1` import object for browser and
 * Web Worker environments (where Node's `node:wasi` is unavailable).
 *
 * File-descriptor and path syscalls return `EBADF`/`ENOSYS` so browser
 * callers should use in-memory APIs (`saveBytes`, `loadBytes`, `savezBytes`,
 * `loadzBytes`).
 *
 * @param {object} options
 * @param {() => WebAssembly.Memory} options.getMemory
 *   Returns the instantiated `native_math.wasm` linear memory.
 * @param {(text: string, fd: number) => void} [options.onStdout]
 *   Optional sink for fd 1 writes (defaults to `console.debug`).
 * @param {(text: string, fd: number) => void} [options.onStderr]
 *   Optional sink for fd 2+ writes (defaults to `console.debug`).
 * @returns {Record<string, Function>}
 */
export function createBrowserWasiShim({ getMemory, onStdout, onStderr } = {}) {
  if (typeof getMemory !== 'function') {
    throw new TypeError(
      'createBrowserWasiShim requires a getMemory() callback.',
    );
  }
  const utf8Decoder = new TextDecoder('utf-8');
  const getView = () => new DataView(getMemory().buffer);

  return {
    environ_sizes_get(countPtr, sizePtr) {
      const view = getView();
      view.setUint32(countPtr, 0, true);
      view.setUint32(sizePtr, 0, true);
      return 0;
    },
    environ_get() {
      return 0;
    },
    clock_time_get(_id, _precision, outPtr) {
      getView().setBigUint64(
        outPtr,
        BigInt(Math.round(Date.now() * 1e6)),
        true,
      );
      return 0;
    },
    random_get(ptr, len) {
      const arr = new Uint8Array(getMemory().buffer, ptr, len);
      if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
        // Web Crypto limits getRandomValues to 65,536 bytes per call.
        const maxChunk = 65536;
        for (let offset = 0; offset < len; offset += maxChunk) {
          const end = Math.min(offset + maxChunk, len);
          crypto.getRandomValues(arr.subarray(offset, end));
        }
      } else {
        for (let i = 0; i < len; i++) {
          arr[i] = (Math.random() * 256) | 0;
        }
      }
      return 0;
    },
    fd_write(fd, iovsPtr, iovsLen, nwrittenPtr) {
      let total = 0;
      let text = '';
      const memoryBuffer = getMemory().buffer;
      const view = new DataView(memoryBuffer);
      for (let i = 0; i < iovsLen; i++) {
        const ptr = view.getUint32(iovsPtr + i * 8, true);
        const len = view.getUint32(iovsPtr + i * 8 + 4, true);
        text += utf8Decoder.decode(new Uint8Array(memoryBuffer, ptr, len), {
          stream: i + 1 < iovsLen,
        });
        total += len;
      }
      if (text) {
        if (fd === 1 && typeof onStdout === 'function') {
          onStdout(text, fd);
        } else if (fd !== 1 && typeof onStderr === 'function') {
          onStderr(text, fd);
        } else {
          console.debug(`[native_math fd${fd}]`, text);
        }
      }
      view.setUint32(nwrittenPtr, total, true);
      return 0;
    },
    proc_exit(code) {
      throw new Error(`native_math proc_exit(${code})`);
    },
    fd_close() {
      return WASI_EBADF;
    },
    fd_fdstat_get() {
      return WASI_EBADF;
    },
    fd_fdstat_set_flags() {
      return WASI_EBADF;
    },
    fd_pread() {
      return WASI_EBADF;
    },
    fd_prestat_get() {
      return WASI_EBADF;
    },
    fd_prestat_dir_name() {
      return WASI_EBADF;
    },
    fd_read() {
      return WASI_EBADF;
    },
    fd_seek() {
      return WASI_EBADF;
    },
    path_create_directory() {
      return WASI_ENOSYS;
    },
    path_filestat_get() {
      return WASI_ENOSYS;
    },
    path_open() {
      return WASI_ENOSYS;
    },
  };
}

function _isResponseLike(value) {
  return (
    value !== null &&
    typeof value === 'object' &&
    typeof value.arrayBuffer === 'function' &&
    typeof value.clone === 'function'
  );
}

/**
 * Instantiates `native_math.wasm` and runs its WASI reactor `_initialize()`
 * hook.
 *
 * @param {WebAssembly.Module | BufferSource | Response | Promise<Response>} source
 *   Compiled `WebAssembly.Module`, raw bytes (`ArrayBuffer`/`Uint8Array`), or
 *   a `fetch()` `Response` (or promise thereof).
 * @param {object} [options]
 * @param {{ wasiImport: Record<string, Function>, initialize?: (instance: WebAssembly.Instance) => void }} [options.wasi]
 *   Optional Node `new WASI(...)` instance. When provided, its `wasiImport`
 *   and `initialize()` method are used directly.
 * @param {Record<string, Function>} [options.wasiImport]
 *   Optional custom `wasi_snapshot_preview1` import table.
 * @param {(text: string, fd: number) => void} [options.onStdout]
 *   Optional stdout callback when using the default browser WASI shim.
 * @param {(text: string, fd: number) => void} [options.onStderr]
 *   Optional stderr callback when using the default browser WASI shim.
 * @returns {Promise<{
 *   instance: WebAssembly.Instance,
 *   exports: WebAssembly.Exports,
 *   memory: WebAssembly.Memory,
 *   wasiImport: Record<string, Function>,
 * }>}
 */
export async function instantiateNativeMath(
  source,
  { wasi, wasiImport, onStdout, onStderr } = {},
) {
  let nativeMemory = null;
  const resolvedWasiImport =
    wasi?.wasiImport ??
    wasiImport ??
    createBrowserWasiShim({
      getMemory: () => nativeMemory,
      onStdout,
      onStderr,
    });

  const imports = {
    wasi_snapshot_preview1: resolvedWasiImport,
  };

  const resolvedSource = await source;
  let instance;
  if (resolvedSource instanceof WebAssembly.Module) {
    instance = await WebAssembly.instantiate(resolvedSource, imports);
  } else if (_isResponseLike(resolvedSource)) {
    if ('ok' in resolvedSource && !resolvedSource.ok) {
      throw new Error(
        `Failed to fetch native_math.wasm: HTTP ${resolvedSource.status} ${resolvedSource.statusText ?? ''}`.trim(),
      );
    }
    if (typeof WebAssembly.instantiateStreaming === 'function') {
      try {
        const result = await WebAssembly.instantiateStreaming(
          resolvedSource.clone(),
          imports,
        );
        instance = result.instance;
      } catch {
        // Fallback when server omits `application/wasm` MIME type.
        const bytes = await resolvedSource.arrayBuffer();
        const result = await WebAssembly.instantiate(bytes, imports);
        instance = result.instance;
      }
    } else {
      const bytes = await resolvedSource.arrayBuffer();
      const result = await WebAssembly.instantiate(bytes, imports);
      instance = result.instance;
    }
  } else {
    const result = await WebAssembly.instantiate(resolvedSource, imports);
    instance = result.instance;
  }

  const exports = instance.exports;
  nativeMemory = exports.memory;
  if (!nativeMemory) {
    throw new Error('native_math.wasm does not export linear memory.');
  }

  if (typeof exports._initialize === 'function') {
    if (wasi && typeof wasi.initialize === 'function') {
      wasi.initialize(instance);
    } else {
      exports._initialize();
    }
  }

  return {
    instance,
    exports,
    memory: nativeMemory,
    wasiImport: resolvedWasiImport,
  };
}

/**
 * Builds the `additionalImports` map required by a `dart2wasm` module compiled
 * with `--enable-experimental-ffi`.
 *
 * Returns a plain object whose own enumerable properties list every wired
 * import namespace (so `dart2wasm`'s `{ ...baseImports, ...additionalImports }`
 * spread preserves them).
 *
 * @param {WebAssembly.Exports} nativeExports
 *   Exports of an instantiated `native_math.wasm`.
 * @param {object} [options]
 * @param {Record<string, Function>} [options.wasiImport]
 *   The `wasi_snapshot_preview1` import table used by `native_math.wasm`.
 * @param {WebAssembly.Module} [options.dartModule]
 *   Optional compiled Dart Wasm module (e.g. `compiledApp.module` returned by
 *   `dartSupport.compile(...)`); when provided, any additional `package:*`
 *   import namespaces it declares are automatically wired to `nativeExports`.
 * @param {Iterable<string>} [options.extraModuleNames]
 *   Optional extra Wasm import module names to wire to `nativeExports`.
 * @returns {Record<string, object>}
 */
export function createDartWasmImports(
  nativeExports,
  { wasiImport, dartModule, extraModuleNames } = {},
) {
  if (
    !nativeExports ||
    !nativeExports.memory ||
    typeof nativeExports.malloc !== 'function' ||
    typeof nativeExports.free !== 'function'
  ) {
    throw new TypeError(
      'nativeExports must export memory, malloc, and free from native_math.wasm.',
    );
  }
  const ffiNamespace = new Proxy(nativeExports, {
    get(target, prop) {
      if (prop in target) {
        return target[prop];
      }
      throw new WebAssembly.LinkError(
        `Unresolved @ffi.Native symbol imported by dart2wasm: ffi.${String(prop)}`,
      );
    },
  });

  const additionalImports = {
    memory: {
      memory: nativeExports.memory,
      malloc: nativeExports.malloc,
      calloc: nativeExports.calloc,
      realloc: nativeExports.realloc,
      free: nativeExports.free,
    },
  };

  if (wasiImport) {
    additionalImports.wasi_snapshot_preview1 = wasiImport;
  }

  for (const moduleName of DEFAULT_FFI_MODULE_NAMES) {
    additionalImports[moduleName] = ffiNamespace;
  }
  if (extraModuleNames) {
    for (const moduleName of extraModuleNames) {
      additionalImports[moduleName] = ffiNamespace;
    }
  }
  if (dartModule instanceof WebAssembly.Module) {
    for (const imp of WebAssembly.Module.imports(dartModule)) {
      if (imp.module === 'ffi' || imp.module.startsWith('package:')) {
        additionalImports[imp.module] = ffiNamespace;
      }
    }
  }

  return additionalImports;
}

/**
 * High-level helper that instantiates `native_math.wasm` (or reuses an already
 * instantiated handle), compiles and instantiates a `dart2wasm` app via its
 * generated `.mjs` support module (`compileStreaming`/`compile`), and
 * optionally invokes `main`.
 *
 * @param {object} options
 * @param {WebAssembly.Module | BufferSource | Response | Promise<Response> | { exports: WebAssembly.Exports, wasiImport?: Record<string, Function>, memory?: WebAssembly.Memory, instance?: WebAssembly.Instance }} options.nativeMath
 *   Either a source for `instantiateNativeMath(...)` or an already-instantiated
 *   result object containing `exports`.
 * @param {BufferSource | Response | Promise<Response>} options.dartWasm
 *   The compiled Dart `.wasm` raw bytes (`BufferSource`) or `fetch()`
 *   `Response` (or promise thereof). Precompiled `WebAssembly.Module` values
 *   are rejected because `dart2wasm`'s `.mjs` module must compile the binary
 *   itself with `{ builtins: ['js-string'] }`.
 * @param {{ compile: Function, compileStreaming?: Function }} options.dartSupport
 *   The imported `*.mjs` runtime module emitted by `dart compile wasm`.
 * @param {object} [options.wasi]
 *   Optional Node `WASI` instance forwarded to `instantiateNativeMath`.
 * @param {Record<string, Function>} [options.wasiImport]
 *   Optional custom `wasi_snapshot_preview1` table.
 * @param {Iterable<string>} [options.extraModuleNames]
 *   Optional extra non-`package:*` Wasm import module names to wire to
 *   `nativeMath.exports`.
 * @param {(text: string, fd: number) => void} [options.onStdout]
 * @param {(text: string, fd: number) => void} [options.onStderr]
 * @param {boolean} [options.invokeMain=true]
 * @param {string[]} [options.args=[]]
 *   Arguments forwarded to `invokeMain(...args)`.
 * @returns {Promise<{
 *   nativeMath: object,
 *   compiledApp: object,
 *   dartInstance: object,
 *   additionalImports: Record<string, object>,
 * }>}
 */
export async function instantiateDartWasmApp({
  nativeMath,
  dartWasm,
  dartSupport,
  wasi,
  wasiImport,
  extraModuleNames,
  onStdout,
  onStderr,
  invokeMain = true,
  args = [],
}) {
  if (!dartSupport || typeof dartSupport.compile !== 'function') {
    throw new TypeError(
      'dartSupport must be a dart2wasm .mjs module exporting compile().',
    );
  }

  const nativePromise =
    nativeMath &&
    typeof nativeMath === 'object' &&
    !(nativeMath instanceof WebAssembly.Module) &&
    'exports' in nativeMath
      ? Promise.resolve(nativeMath)
      : instantiateNativeMath(nativeMath, {
          wasi,
          wasiImport,
          onStdout,
          onStderr,
        });

  const compileDartPromise = (async () => {
    const resolvedDartWasm = await dartWasm;
    if (resolvedDartWasm instanceof WebAssembly.Module) {
      throw new TypeError(
        'dartWasm must be raw bytes (BufferSource) or a fetch() Response; ' +
          "dart2wasm .mjs requires compiling the module itself with { builtins: ['js-string'] }.",
      );
    }
    if (_isResponseLike(resolvedDartWasm)) {
      if ('ok' in resolvedDartWasm && !resolvedDartWasm.ok) {
        throw new Error(
          `Failed to fetch Dart Wasm module: HTTP ${resolvedDartWasm.status} ${resolvedDartWasm.statusText ?? ''}`.trim(),
        );
      }
      if (typeof dartSupport.compileStreaming === 'function') {
        try {
          return await dartSupport.compileStreaming(resolvedDartWasm.clone());
        } catch {
          // Fallback when server omits `application/wasm` MIME type.
          const bytes = await resolvedDartWasm.arrayBuffer();
          return await dartSupport.compile(bytes);
        }
      }
      const bytes = await resolvedDartWasm.arrayBuffer();
      return await dartSupport.compile(bytes);
    }
    return await dartSupport.compile(resolvedDartWasm);
  })();

  const [nativeHandle, compiledApp] = await Promise.all([
    nativePromise,
    compileDartPromise,
  ]);

  const additionalImports = createDartWasmImports(nativeHandle.exports, {
    wasiImport: nativeHandle.wasiImport ?? wasiImport,
    dartModule: compiledApp.module,
    extraModuleNames,
  });

  const dartInstance = await compiledApp.instantiate(additionalImports);
  if (invokeMain) {
    dartInstance.invokeMain(...args);
  }

  return {
    nativeMath: nativeHandle,
    compiledApp,
    dartInstance,
    additionalImports,
  };
}
