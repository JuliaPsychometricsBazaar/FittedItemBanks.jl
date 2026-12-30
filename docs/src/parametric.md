# Parametric item banks

[`ResponseItemBank`](@ref) pairs a predictor with a response function.
The predictor determines the ability domain and computes scores. The response
function maps those scores to probabilities. For example, `CdfItemBank(dist, p)`
is shorthand for `ResponseItemBank(BinaryCdf(dist), p)`.

## High-level item banks

Use `ItemBank2PL`, `ItemBank3PL` and `ItemBank4PL` for both scalar and vector
abilities. Pass a vector of discriminations for scalar abilities or a matrix
for multidimensional IRT (MIRT). Each column of the matrix corresponds to
one item and each row to one ability dimension.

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

To build a linear predictor from parameter arrays, supply one keyword pair.
A vector of coefficients selects scalar abilities. A matrix selects vector
abilities, with one column per item, even if the matrix has only one row.

| Predictor | Constructor |
|---|---|
| [`DifficultyDiscrimination`](@ref) | `CdfItemBank(dist; difficulties=b, discriminations=a)` |
| [`SlopeIntercept`](@ref) | `CdfItemBank(dist; intercepts=d, slopes=a)` |

In the example above, `logit_bank.predictor.difficulties` gives the item
difficulties and `logit_bank.response_function.distribution` gives the
logistic distribution.

### Changing parameterisation

Use `convert` for one linear predictor. In this example the scalar difficulty
`b` shifts **both** coordinates, so the subtracted intercept is
`b * sum(a)`, where `a` is the item's discrimination column.

```@example predictors
multidimensional = DifficultyDiscrimination([0.5], [2.0; 1.0;;])
equivalent = convert(SlopeIntercept, multidimensional)
ability = [1.0, -0.5]
@assert multidimensional(1, ability) ≈ equivalent(1, ability)
(intercept = equivalent.intercepts[1], score = equivalent(1, ability))
```

Use [`reparameterize`](@ref) to change all linear predictors in a composition.
It preserves the response function and wrappers, including guess and slip.

```@example predictors
base = CdfItemBank(Normal(); difficulties=[0.5], discriminations=[2.0; 1.0;;])
wrapped = GuessAndSlipItemBank(base; guesses = 0.1, slips = 0.05)
changed = reparameterize(SlopeIntercept, wrapped)
@assert resp_vec(ItemResponse(wrapped, 1), ability) ≈ resp_vec(ItemResponse(changed, 1), ability)
item_params(changed, 1)
```

The reverse conversion to `DifficultyDiscrimination` throws a `DomainError`
if any item's slopes sum to zero. A zero intercept then fits every difficulty,
while a nonzero intercept cannot be represented.

### Nonlinear scores

[`MonotonicPolynomial`](@ref) and [`BSplinePredictor`](@ref) compute scores
before the CDF is applied. Pass either predictor to `CdfItemBank` with the
distribution of your choice. This example uses a standard normal CDF for both.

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
wrapped = GuessAndSlipItemBank(base; guesses = 0.2, slips = 0.1)
evaluate = log_resp_vec(ItemResponse(wrapped, 1))
evaluate(0.5)
```

Implement `subset` and `subset_view` for the predictor to support item selection.
Estimating an ability range also needs model-specific geometry. For example,
a polynomial can cross a probability threshold more than once. The linear
predictors' range calculations do not apply automatically to a custom predictor.

For [`expected_item_information`](@ref), a custom predictor can rely on
automatic differentiation or provide its own derivative. The chain rule
also applies when this predictor is part of a [`ComposedPredictor`](@ref).

```@example predictors
function FittedItemBanks.predictor_value_and_derivative(p::CubicPredictor, i, θ, backend)
    x = θ - p.centers[i]
    x^3, 3 * x^2
end
expected_item_information(ItemResponse(wrapped, 1), 1.0)
```

```@docs
FittedItemBanks.predictor_value_and_derivative
```

The final argument carries the requested AD backend, `nothing` for the default,
or a marker that disables AD under [`AnalyticalOnly`](@ref). An analytical
implementation can ignore it. A predictor that delegates to other predictors
should pass it on unchanged. To supply analytical information
for a custom response function, implement
`response_information(r::MyResponse, η, backend)`. Otherwise the package
differentiates [`FittedItemBanks.log_response_probabilities`](@ref) with
respect to `η`.

```@autodocs
Modules = [FittedItemBanks]
Pages   = ["cdf_items.jl", "predictors.jl", "reparameterize.jl", "monopoly.jl", "bspline.jl", "composed_predictors.jl"]
```

## Categorical response functions

### Graded response and generalized partial credit

For an item with `K` categories, [`Thresholds`](@ref) subtracts each of
`K - 1` thresholds from a scalar score `z`. The thresholds use the same
scale as `z`. For example, if the desired steps are `a * (θ - b[k])`,
use `LinearProjection([a])` and thresholds `a .* b`. A vector of vectors
allows different category counts across items.

```@example predictors
thresholds = Thresholds([[-1.0, 1.0], [0.25]])
steps = ComposedPredictor(thresholds, LinearProjection([2.0, 0.5]))
grm = GRMItemBank(steps)
gpcm = GPCMItemBank(steps)
logits = ComposedPredictor(CumulativeScores(), steps)
@assert grm === ResponseItemBank(CumulativeCdf(Logistic()), steps)
@assert gpcm === ResponseItemBank(Softmax(), logits)
(steps = steps(1, 0.25), logits = logits(1, 0.25),
    graded = resp_vec(ItemResponse(grm, 1), 0.25),
    partial_credit = resp_vec(ItemResponse(gpcm, 1), 0.25))
```

For linear steps, both constructors accept raw threshold arrays and
discriminations directly. The GRM defaults to the standard logistic CDF.

```@example predictors
args = (; thresholds = [[-1.0, 1.0], [0.25]], discriminations = [2.0, 0.5])
@assert GRMItemBank(; args...).predictor(1, 0.25) == steps(1, 0.25)
@assert resp_vec(ItemResponse(GPCMItemBank(; args...), 1), 0.25) ≈ resp_vec(ItemResponse(gpcm, 1), 0.25)
probit_grm = GRMItemBank(; args..., distribution = Normal())
resp_vec(ItemResponse(probit_grm, 1), 0.25)
```

Both banks label responses `1:K`. They interpret the step scores differently.

- In the graded response model (GRM), `cdf(dist, steps(i, θ)[k])` gives
  `P(Y > k)`. [`CumulativeCdf`](@ref) takes differences of successive tail
  probabilities. Thresholds must increase strictly within each item.
- In the generalized partial credit model (GPCM), step `k` gives
  `log(P(Y = k + 1) / P(Y = k))`. [`CumulativeScores`](@ref) starts with
  a zero reference logit and sums the steps. [`Softmax`](@ref) normalizes
  the resulting category logits. Steps can occur in any order.

Either model can use the nonlinear multidimensional predictor from above.
In this composition, the thresholds are on the polynomial's output scale.

```@example predictors
nonlinear_steps = ComposedPredictor(thresholds, scores)
graded = GRMItemBank(nonlinear_steps; distribution = Normal())
partial_credit = GPCMItemBank(nonlinear_steps)
[resp_vec(ItemResponse(model, 1), [0.5, -0.75]) for model in (graded, partial_credit)]
```

### Nominal responses

[`NominalScores`](@ref) takes a scalar score `z` and returns one logit
`rank[k] * (z + cut_point[k])` per category. [`NominalItemBank`](@ref)
applies softmax to those logits. Use `NominalItemBank(scores)` for a bare
or composed nominal predictor. The keyword form uses `discriminations` to
build a linear projection before applying the nominal scores.

```@example predictors
ranks = [[2, -1, 0], [1, 3]]
cuts = [[0.5, 1.0, -0.5], [0.1, 0.3]]
a = [1.5, -0.75]
nominal = NominalItemBank(; ranks, discriminations = a, cut_points = cuts)
categories = NominalScores(ranks, cuts)
linear = ComposedPredictor(categories, LinearProjection(a))
@assert nominal === NominalItemBank(linear)
resp_vec(ItemResponse(nominal, 1), 0.5)
```

The same category transformation can follow the multidimensional polynomial
predictor `scores` from above. Its output determines the input to each item's
category logits.

```@example predictors
nonlinear = NominalItemBank(ComposedPredictor(categories, scores))
resp_vec(ItemResponse(nonlinear, 1), [0.5, -0.75])
```

Inspect `item_params(nominal, i).outer` for ranks and cut points and
`item_params(nominal, i).inner.weights` for the discrimination. The full arrays
belong to `nominal.predictor.outer` and `nominal.predictor.inner`.

For scalar linear models the endpoint probabilities depend on the extreme
ranks. A negative discrimination reverses the endpoints. Categories tied
at an extreme rank share the limiting probability according to their logit
offsets. A zero discrimination makes probabilities constant.

### Relating nominal scores to partial credit

When the nominal ranks are `1:K`, category `k` has logit `k * (z + d[k])`,
where `d[k]` is its cut point. Subtracting each logit from the next gives
a GPCM step score `z - t[k]` with threshold `t[k] = k * d[k] - (k + 1) * d[k + 1]`.
The two models give the same response probabilities.

```@example predictors
d = [0.0, -0.5, 0.2]
ranked = NominalItemBank(; ranks = [1:3], cut_points = [d], discriminations = [1.5])
t = -diff((1:3) .* d)
credit = GPCMItemBank(; thresholds = [t], discriminations = [1.5])
@assert resp_vec(ItemResponse(ranked, 1), 0.3) ≈ resp_vec(ItemResponse(credit, 1), 0.3)
t
```

### Scalar and vector abilities

For `GRMItemBank`, `GPCMItemBank` and `NominalItemBank`, a vector of
discriminations selects scalar abilities such as `0.5`. A matrix selects
vector abilities with one component per row. A one-row matrix therefore
takes a one-element vector such as `[0.5]`.

```@example predictors
row = reshape(a, 1, :)
scalar_bank = NominalItemBank(; ranks, discriminations = a, cut_points = cuts)
vector_bank = NominalItemBank(; ranks, discriminations = row, cut_points = cuts)
@assert resp_vec(ItemResponse(scalar_bank, 1), 0.5) ≈
        resp_vec(ItemResponse(vector_bank, 1), [0.5])
item_params(scalar_bank, 1)
```

```@autodocs
Modules = [FittedItemBanks]
Pages   = ["response_items.jl", "thresholds.jl", "nominal_items.jl"]
```

## Guessing and slipping

Use [`GuessAndSlipItemBank`](@ref) with any Boolean item bank. Supply a
scalar for a shared value or a vector for one value per item. You can mix
the two forms. Omitting either keyword sets that probability to zero and
leaves it out of `item_params`. An explicit scalar zero counts as a parameter.

```@example predictors
base = ItemBank2PL([0.0, 0.5], [1.5, 1.0])
guess_only = GuessAndSlipItemBank(base; guesses = 0.25)
slip_only = GuessAndSlipItemBank(base; slips = [0.1, 0.05])
both = GuessAndSlipItemBank(base; guesses = 0.25, slips = [0.1, 0.05])
@assert resp(ItemResponse(both, 1), 0.0) ≈ 0.25 + (1 - 0.25 - 0.1) * 0.5
[item_params(bank, 1) for bank in (guess_only, slip_only, both)]
```

The same scalar and vector conventions apply to the guess and slip arguments
of the 3PL and 4PL constructors, including MIRT. A single wrapper applies both
asymptotes so the lower limit is `guess` and the upper limit is `1 - slip`.

For [`expected_item_information`](@ref), let ``p`` be the inner probability of
success, ``c = 1 - g - s`` and ``P = g + cp`` the wrapped probability. For
interior probabilities, the wrapper scales the inner information by

``I_{\mathrm{wrapped}} = \frac{c^2 p (1-p)}{P(1-P)} I_{\mathrm{inner}}.``

The same rule applies to scalar and vector abilities and composes through
nested wrappers. A constant response has zero information. For example, an
analytical calculation can use a logarithmic inner bank directly.

```@example predictors
wrapped = GuessAndSlipItemBank(LogItemBank(base); guesses = 0.2, slips = 0.1)
expected_item_information(ItemResponse(wrapped, 1), 0.3; strategy = AnalyticalOnly())
```

To check which parameters were supplied, use `haskey(item_params(bank, i), :guess)`
or `haskey(item_params(bank, i), :slip)`.

Both `GuessAndSlipItemBank` and `LogItemBank` expose the wrapped bank as
`inner_bank`. Use [`reparameterize`](@ref) to change the linear parameterisation
through a stack of wrappers.

```@autodocs
Modules = [FittedItemBanks]
Pages   = ["guess_slip_items.jl"]
```
