## 0.1.0-wip

- Initial release of `scientific_dart_analysis_plugin`, an analyzer plugin built on `package:analysis_server_plugin` for `package:ndarray`, `package:ndarray_ma`, `package:resource_scope`, and `package:symbolic_dart` consumers.
- Added 18 static analysis rules covering:
  - **Scope & view lifecycle**: `ndarray_unescaped_scope_return`, `ndarray_view_lifecycle_misuse`, `ndarray_loop_reassignment_leak`, `ndarray_identity_cast_dispose`, `ndarray_sendable_borrow_outlives_scope`, `ndarray_from_pointer_dangling_arena`, `scoped_resource_unawaited_in_scope`.
  - **DType & API safety**: `ndarray_equality_operator`, `ndarray_uint64_signed_comparison`, `ndarray_broadcast_view_as_out`, `ndarray_mismatched_dtype_operands`, `ndarray_unsupported_dtype_operation`, `ndarray_unwidened_dynamic_dtype`, `ndarray_0d_reduction_indexing`, `nditer_coords_aliasing_or_mutation`, `ndarray_lost_mutation_on_copy`.
  - **Performance**: `ndarray_hot_loop_element_indexing`, `symbolic_lambdify_in_loop`.
- Added 8 IDE quick fixes (`ReplaceWithEqualsFix`, `ReplaceWithIdenticalFix`, `AddDetachToParentScopeFix`, `AddCopyBeforeViewLifecycleFix`, `ReplaceWithUint64CompareFix`, `CastOperandWithAstypeFix`, `ReplaceWithMixedDTypeAsFix`, `WidenWithAsSpecFix`).
