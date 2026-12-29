#pragma once
#include <string_view>

namespace sel2metal {

inline constexpr std::string_view kPreludeSel = R"SEL(
dx(f) = \x y. '[x] f(x, y)
dy(f) = \x y. '[y] f(x, y)

lap(f)  = \x y. ('[x] ('[x] f(x, y))) + ('[y] ('[y] f(x, y)))
lap3(f) = \x y z. ('[x] ('[x] f(x, y, z))) + ('[y] ('[y] f(x, y, z)))
                  + ('[z] ('[z] f(x, y, z)))

div(u)  = \x y. ('[x] u(x, y)[0]) + ('[y] u(x, y)[1])
div3(u) = \x y z. ('[x] u(x, y, z)[0]) + ('[y] u(x, y, z)[1]) + ('[z] u(x, y, z)[2])
curl(u) = \x y. ('[x] u(x, y)[1]) - ('[y] u(x, y)[0])

transpose(X)[i, j] = X[j, i]

eye(k)[i: 0..k-1, j: 0..k-1] = (i = j) * 1.0
diag(a)[i, j] = (i = j) * (a[i] + a[j]) / 2
trace(A) = +[i] A[i, i]
outer(p, q)[i, j] = p[i] q[j]
cumsum(a) = s
  where s[t: 0..len(a)-1] = s[t-1] + a[t]
        s[0] = a[0]
roll(a, k)[i: 0..len(a)-1] = a[mod(i - k, len(a))]

tan(x) = sin(x) / cos(x)
cosh(x) = (exp(x) + exp(-x)) / 2
sinh(x) = (exp(x) - exp(-x)) / 2
acos(x) = atan2(sqrt((1 - x) (1 + x)), x)
asin(x) = atan2(x, sqrt((1 - x) (1 + x)))

clamp(x, lo, hi) = min(max(x, lo), hi)

rngunit(x) = (x - mod(x, 65536)) / 65536 / 65536
)SEL";

}  // namespace sel2metal
