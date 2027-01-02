// A common choice for measured data.
#define SR_UNARY_OPS(X)                                          \
    X(Exp, "exp", M::exp(x), y, HIDES_NONFINITE)                 \
    X(Log, "log", M::log(x), M::div(T(1), x), NO_TRAITS)         \
    X(Sqrt, "sqrt", M::sqrt(x), M::div(T(0.5), y), NO_TRAITS)    \
    X(Sin, "sin", M::sin(x), M::cos(x), QUICK_RANGE)

#define SR_BINARY_OPS(X)                                                                 \
    X(Add, "add", l + r, PlusOne{}, PlusOne{}, NO_TRAITS)                                \
    X(Sub, "sub", l - r, PlusOne{}, MinusOne{}, NO_TRAITS)                               \
    X(Mul, "mul", l * r, r, l, NO_TRAITS)                                                \
    X(Div, "div", M::div(l, r), M::div(T(1), r), -M::div(y, r), QUICK_RANGE)
