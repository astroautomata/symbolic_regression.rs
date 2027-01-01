// No addition and no sine, for testing that nothing assumes them.
#define SR_UNARY_OPS(X)                                             \
    X(Exp, "exp", M::exp(x), y, HIDES_NONFINITE)                    \
    X(Log, "log", M::log(x), M::div(T(1), x), NO_TRAITS)            \
    X(Tanh, "tanh", M::tanh(x), T(1) - y * y, HIDES_NONFINITE)

#define SR_BINARY_OPS(X)                                                                 \
    X(Mul, "mul", l * r, r, l, NO_TRAITS)                                                \
    X(Div, "div", M::div(l, r), M::div(T(1), r), -M::div(y, r), QUICK_RANGE)             \
    X(Max, "max", l > r ? l : r, T(l > r), T(!(l > r)), HIDES_NONFINITE)
