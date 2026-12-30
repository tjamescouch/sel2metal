#pragma once
#include "ir.hpp"
#include <string>

namespace sel2metal {

// A computed subscript (`v[2 i]`, `v[idx[i]]`) outside its axis is refused, as
// in sel. Kernels hold an index inside the axis, so that no memory outside it is
// read, and by themselves would give the nearest entry instead.
//
// The lowerer writes the axis a subscript must lie in on the node that computes
// it (IRNode::subscripts). judge_subscripts settles all it can before anything
// runs: from the range the subscript can take, or from its values where they
// do not depend on an unknown. Those left go, with only what they need, into
// `open`, which is evaluated beside the answer. `open` has the parameters of
// `g`, in the same order, without their values. Throws RefuseError.
// With `data_may_change`, for a program that is handed out and given its data
// later, the values of its named data are not relied on.
void judge_subscripts(IRGraph& g, IRGraph& open, bool data_may_change = false);

// "v[2 i]: index 4 is out of bounds for axis 0, which has 3 entries", as sel says it.
std::string out_of_axis(const std::string& where, double index, int axis, int64_t length);

// ... and for one that is not a whole number
std::string not_whole(const std::string& where, double index);

// Whether `n` is a subscript still to be judged, or a recurrence with one in its step.
bool computes_subscript(const IRNode& n);

void clear_subscripts(IRGraph& g);

// Clears the subscripts of `g` that are computed from node `p`, looking at the
// nodes from `from` on, all added after `p`. True if there were any.
bool clear_subscripts_that_follow(IRGraph& g, ValueId p, size_t from);

// One of the subscripts of `g`, as the program writes it; empty if there is none.
std::string any_subscript(const IRGraph& g);

}  // namespace sel2metal
