## 0.1.1-wip

- Built Linux OpenBLAS with `NUM_THREADS=64` so multi-threaded workloads on hosts with more than 4 cores are not capped by the build host's core count.
- Added `LAPACKE_dgesdd`, `LAPACKE_sgesdd`, `LAPACKE_zgesdd`, and `LAPACKE_cgesdd` native bindings (including Apple Accelerate Fortran wrappers).
- Added `THIRD_PARTY_NOTICES` with OpenBLAS and LAPACK BSD-3-Clause attribution notices and linked it from `README.md`.
- Add Android (`arm64`, `x64`, NDK API >= 24, 16 KB page alignment) and iOS (`iphoneos-arm64`, `iphonesimulator-arm64`, `iphonesimulator-x64`, iOS >= 13.0) native build hook support.
- Replace `-Wl,-reexport_framework,Accelerate` on Apple platforms with 18 thin C `cblas_*` forwarders linking `-framework Accelerate` directly.
- Expanded `pubspec.yaml` `description` (for `pana` compliance) and added `issue_tracker` and `topics` metadata.
- Widened `archive` dependency constraint to `>=3.6.1 <5.0.0` to support `archive` 4.x.

## 0.1.0

- Initial version.
