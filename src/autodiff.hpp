#pragma once
#include "ir.hpp"
#include <vector>

namespace sel2metal {

// Differentiates `output_id` in `g` using reverse-mode AD (VJP) starting from
// `seed_cotangent` (which must have the same shape as `output_id`), emitting
// backward SSA nodes into `g` and returning exact cotangent ValueIds for each
// target in `wrt_ids` (creating a zero constant if `output_id` does not depend on it).
std::vector<ValueId> build_vjp(IRGraph& g, ValueId output_id, ValueId seed_cotangent,
                               const std::vector<ValueId>& wrt_ids,
                               double vjp_sign_scale = 1.0);

// Eliminates unreachable SSA nodes (dead folded constants and unused cotangents w.r.t. constants)
// while preserving all declared `params`, `inputs`, `outputs`, and optional `tracked_ids`.
void prune_dead_nodes(IRGraph& g, std::vector<ValueId*> tracked_ids = {});

// Builds a scalar value+gradient graph from `forward_graph` and `obj_id`, then prunes dead nodes.
void populate_selection_val_grad(CompiledTarget& target, double vjp_sign_scale = 1.0);

}  // namespace sel2metal
