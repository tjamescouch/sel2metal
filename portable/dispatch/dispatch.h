// A stand-in for Apple's <dispatch/dispatch.h>, for a build without it
// (make PORTABLE=1). sel2metal uses one call, dispatch_apply_f, to split an
// elementwise loop into chunks. Here the chunks run one after another on the
// calling thread: the answers are the same, the CPU reference is slower.
#pragma once
#include <cstddef>

typedef void* dispatch_queue_t;
#define QOS_CLASS_USER_INITIATED 0x19

inline dispatch_queue_t dispatch_get_global_queue(long, unsigned long) { return nullptr; }

inline void dispatch_apply_f(size_t iterations, dispatch_queue_t, void* context,
                             void (*work)(void*, size_t)) {
  for (size_t i = 0; i < iterations; ++i) work(context, i);
}
