// Sine, cosine and square, with the four arithmetic operators.
#define SR_UNARY_OPS(X)                                    \
    X(Sin, "sin", M::sin(x), M::cos(x), QUICK_RANGE)       \
    X(Cos, "cos", M::cos(x), -M::sin(x), QUICK_RANGE)      \
    X(Square, "abs2", x * x, x + x, NO_TRAITS)             \
    X(Neg, "neg", -x, MinusOne{}, NO_TRAITS)

#define SR_BINARY_OPS(X)                                                                 \
    X(Add, "add", l + r, PlusOne{}, PlusOne{}, NO_TRAITS)                                \
    X(Sub, "sub", l - r, PlusOne{}, MinusOne{}, NO_TRAITS)                               \
    X(Mul, "mul", l * r, r, l, NO_TRAITS)                                                \
    X(Div, "div", M::div(l, r), M::div(T(1), r), -M::div(y, r), QUICK_RANGE)
