# Parametric item banks

Parametric IRT models

## High-level item banks

The high-level item banks provide shortcuts for common IRT parameterisations.

```@autodocs
Modules = [FittedItemBanks]
Pages   = ["porcelain.jl"]
```

## CDF item banks

A predictor computes a scalar score for each item and ability. The distribution
turns that score into a probability. For example, we can hold the predictor
fixed and compare logistic and normal CDFs.

```@example predictors
using FittedItemBanks
using FittedItemBanks: Logistic, Normal

p = DifficultyDiscrimination([0.5], [2.0])
logit_bank = CdfItemBank(Logistic(), p)
probit_bank = CdfItemBank(Normal(), p)
θ = 1.0
(score = p(1, θ), logistic = resp(ItemResponse(logit_bank, 1), θ),
    probit = resp(ItemResponse(probit_bank, 1), θ))
```

Changing the CDF generally changes the probabilities. Changing the
parameterisation can preserve them. In this example the scalar difficulty
`b` shifts **both** coordinates, so the subtracted intercept is
`b * sum(a)`, where `a` is the item's discrimination column.

```@example predictors
multidimensional = DifficultyDiscrimination([0.5], [2.0; 1.0;;])
equivalent = SlopeIntercept(multidimensional)
ability = [1.0, -0.5]
@assert multidimensional(1, ability) ≈ equivalent(1, ability)
(intercept = equivalent.intercepts[1], score = equivalent(1, ability))
```

The reverse conversion requires a nonzero slope sum. A one-row matrix
still describes a vector-valued ability. Use a vector of coefficients for
scalar abilities. The old names remain available as constructors and type
aliases, and existing access such as `bank.difficulties` refers to the same
array as `bank.predictor.difficulties`.

| Predictor | Vector of coefficients | Matrix of coefficients |
|---|---|---|
| `DifficultyDiscrimination` | `TransferItemBank` | `CdfMirtItemBank` |
| `SlopeIntercept` | `SlopeInterceptTransferItemBank` | `SlopeInterceptMirtItemBank` |

### Nonlinear scores

[`MonotonicPolynomial`](@ref) and [`BSplinePredictor`](@ref) compute scores
before the CDF is applied. The original [`MonopolyItemBank`](@ref) and
[`BSplineItemBank`](@ref) constructors use the standard logistic CDF.

```@example predictors
using FittedItemBanks: BSplineBasis

# The polynomial score is -0.5 + θ + 0.5θ³.
poly = MonotonicPolynomial([-0.5], [[1.0, 0.0, 0.5]])
spline = BSplinePredictor([BSplineBasis(4, [-2.0, 0.0, 2.0])],
    [[-2.0, -0.5, 0.5, 0.75, 2.0]])
probit_poly = CdfItemBank(Normal(), poly)
probit_spline = CdfItemBank(Normal(), spline)
(resp(ItemResponse(probit_poly, 1), 0.5), resp(ItemResponse(probit_spline, 1), 0.5))
```

For an increasing polynomial, `item_bank_domain` inverts the score at the
chosen distribution's quantiles. For a spline, it uses the first and last
knots. Evaluation beyond those knots continues the boundary polynomial pieces.

### Nonlinear curves in multiple dimensions

[`ComposedPredictor`](@ref) applies the inner predictor first. For example,
[`LinearProjection`](@ref) maps a vector ability to a scalar using the
weights in the item's column. Each item's polynomial then transforms its
own projection. Only the final score goes through the CDF.

```@example predictors
projection = LinearProjection([1.0 -0.5; -2.0 0.75])
curves = MonotonicPolynomial([0.1, -0.2], [[1.0, 0.0, 0.25], [0.5, 0.0, 1.0]])
scores = ComposedPredictor(curves, projection)
bank = CdfItemBank(Logistic(), scores)
θ = [0.5, -0.75]
@assert projection(1, θ) == 2.0
@assert scores(1, θ) ≈ 4.1
[resp(ItemResponse(bank, i), θ) for i in eachindex(bank)]
```

The outer predictor can also be a [`BSplinePredictor`](@ref). For a shifted
projection, use a matrix-valued [`SlopeIntercept`](@ref) as the inner
predictor. Both components must have the same number of items.

Ability bounds are computed by mapping the scalar curve's boundaries back
through the projection. For instance, if a spline has knots from `-1` to
`3` and the projection is `-2θ₁ + 0.5θ₂`, the interval along the first
axis with `θ₂ = 0` is `[-1.5, 0.5]`.

### Defining a new predictor

A predictor can also compute a nonlinear score. Define how to evaluate
`p(i, θ)`, how many items there are, the ability domain and the item parameters.
The bank supplies the Boolean response methods, including both log tails.

```@example predictors
struct CubicPredictor
    centers::Vector{Float64}
end
(p::CubicPredictor)(i, θ) = (θ - p.centers[i])^3
Base.length(p::CubicPredictor) = length(p.centers)
FittedItemBanks.DomainType(::CubicPredictor) = OneDimContinuousDomain()
FittedItemBanks.domdims(::CubicPredictor) = 0
FittedItemBanks.item_params(p::CubicPredictor, i) = (; center = p.centers[i])

base = CdfItemBank(Normal(), CubicPredictor([0.5]))
wrapped = GuessAndSlipItemBank([0.2], [0.1], base)
evaluate = log_resp_vec(ItemResponse(wrapped, 1))
evaluate(0.5)
```

Implement `subset` and `subset_view` for the predictor to support item selection.
Estimating an ability range also needs model-specific geometry. For example,
a polynomial can cross a probability threshold more than once. The linear
predictors' range calculations do not apply automatically to a custom predictor.

```@autodocs
Modules = [FittedItemBanks]
Pages   = ["cdf_items.jl", "predictors.jl", "monopoly.jl", "bspline.jl", "composed_predictors.jl"]
```

## Other composable item banks

The composable item banks allow flexible specification of item banks by
combining different blocks to build a variety of model parameterisations.

```@autodocs
Modules = [FittedItemBanks]
Pages   = ["guess_slip_items.jl", "nominal_items.jl"]
```
