#pragma once
#include "ir.hpp"
#include <optional>
#include <vector>

namespace sel2metal {

// Differentiates `output_id` in `g` using reverse-mode AD (VJP) starting from
// `seed_cotangent` (which must have the same shape as `output_id`), emitting
// backward SSA nodes into `g` and returning exact cotangent ValueIds for each
// target in `wrt_ids` (creating a zero constant if `output_id` does not depend on it).
std::vector<ValueId> build_vjp(IRGraph& g, ValueId output_id, ValueId seed_cotangent,
                               const std::vector<ValueId>& wrt_ids,
                               double vjp_sign_scale = 1.0);

// Forward-mode tangent propagation (JVP) for scalar/pointwise differentiation:
// returns the tangent of `target_id` when `wrt_id` is seeded with `tangent_id`,
// preserving 1D tensor-product separability without broadcasting `wrt_id` across
// independent batch axes. Returns std::nullopt if an active node on the path
// uses an op without a JVP rule (such as Scan), allowing seamless VJP fallback.
std::optional<ValueId> build_jvp(IRGraph& g, ValueId wrt_id, ValueId tangent_id,
                                 ValueId target_id, double jvp_sign_scale = 1.0);

// Eliminates unreachable SSA nodes (dead folded constants and unused cotangents w.r.t. constants)
// while preserving all declared `params`, `inputs`, `outputs`, and optional `tracked_ids`,
// and with `keep_subscripts` (always so inside a recurrence's step) the subscripts not yet judged.
void prune_dead_nodes(IRGraph& g, std::vector<ValueId*> tracked_ids = {},
                      bool keep_subscripts = false);

// Builds a scalar value+gradient graph from `forward_graph` and `obj_id`, then prunes dead nodes.
void populate_selection_val_grad(CompiledTarget& target, double vjp_sign_scale = 1.0);

}  // namespace sel2metal
