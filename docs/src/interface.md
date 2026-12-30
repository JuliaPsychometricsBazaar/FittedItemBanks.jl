# Generic interface

```@meta
CurrentModule = FittedItemBanks
```

This page details the operations which should be supported by different
`ItemResponse` elements, as well as traits for categorisation which can be used
to dispatch to different operations.

## Basic types

```@docs
AbstractItemBank
ItemResponse
```

## AbstractItemBank traits

### Domain

```@docs
DomainType
DiscreteDomain
ContinuousDomain
VectorContinuousDomain
OneDimContinuousDomain
DiscreteIndexableDomain
DiscreteIterableDomain
```

### Response

```@docs
ResponseType
BooleanResponse
MultinomialResponse
```

## Ability ranges

[`item_bank_domain`](@ref) gives a range for plotting or integrating item
responses. For a monotone transition, `thresh` specifies the fraction of the
transition allowed to remain in each tail. If the limiting probability
vectors are ``p_-`` and ``p_+``, the left tail satisfies

``d_{TV}(p(θ),p_-) \leq \text{thresh}\,d_{TV}(p_-,p_+), \qquad
d_{TV}(p,q) = \tfrac12\sum_k |p_k-q_k|.``

The right tail uses ``p_+``. The bounds can be conservative. In a nominal
model, tied extreme ranks share the limiting probability. Their combined
probability approaches one even when no individual category does.

For a binary item with guess ``g`` and slip ``s``, the success probability
ranges from ``g`` to ``1-s``. The relative tolerance scales with
``1-g-s``, so a nonconstant guess/slip transformation preserves the inner
transition bounds. Spline predictors use their outer knots and sampled
items use their grid endpoints instead of a tail probability criterion.

Only items that vary along a coordinate contribute to its bounds. A
coordinate with no active items has range `(-Inf, Inf)`. An empty selection
returns `NaN` for both bounds in each dimension.

### Coordinate ranges in multiple dimensions

For vector abilities, `item_bank_domain` varies one coordinate at a time,
holding the others at `reference_point` (the origin by default). For
example, a logistic item with score ``θ_1 - 2θ_2`` has a decreasing
response along its second coordinate. The lower coordinate bound on
that axis therefore gives the higher success probability.

```@example domains
using FittedItemBanks

bank = ItemBank2PL([0.0], [1.0; -2.0;;])
ir = ItemResponse(bank, 1)
r = [1.0, 0.5]
lo, hi = item_bank_domain(bank; reference_point = r, thresh = 0.1)
@assert resp(ir, [lo[1], r[2]]) ≈ 0.1
@assert resp(ir, [r[1], lo[2]]) ≈ 0.9
(lo, hi)
```

Each bound is an absolute coordinate. Substituting all entries of `lo` or
`hi` at once generally takes the item off the transition boundary. Use
`items` to select the items to cover and `zero_symmetric = true` to expand
the resulting ranges symmetrically around zero.

## AbstractItemBank methods

```@docs
Base.length(::_DocsItemBank)
subset
subset_view
item_bank_domain
model_description
component_description
predictor_description
Base.eachindex(::AbstractItemBank)
item_params(::AbstractItemBank, ::Any)
```

## ItemResponse methods

```@docs
resp
resp_vec
log_resp
log_resp_vec
responses
```

## Item information

Expected information describes how much an item can tell us about ability
before the response is known. Observed information measures the curvature of
the negative log likelihood for a particular response.

Built-in parametric models can compute expected information analytically.
Observed information uses automatic differentiation (AD). Load ForwardDiff
to enable the default AD backend.

```@example information
using FittedItemBanks
import ForwardDiff

ir = ItemResponse(ItemBank4PL([0.0], [1.2], 0.2, 0.1), 1)
θ = 0.3
expected = expected_item_information(ir, θ)
observed = [observed_item_information(ir, y, θ) for y in responses(ir)]
@assert expected ≈ sum(resp_vec(ir, θ) .* observed)
(expected, observed)
```

For vector abilities both functions return a matrix with one row and column
per ability dimension. The number of response categories can differ from
the number of dimensions.

```@example information
bank = GRMItemBank(; thresholds = [-0.5, 0.3], discriminations = [1.3; -0.7;;])
expected_item_information(ItemResponse(bank, 1), [0.4, -0.2])
```

For category probabilities ``p_k``, let ``s_k = ∇_θ \log p_k(θ)``. The
expected information is ``\sum_{k:p_k>0} p_k s_k s_k^\mathsf{T}``.
This needs only first derivatives. Observed information for category ``k``
uses ``-∇_θ^2 \log p_k(θ)``. For smooth models with fixed support, its
probability-weighted average equals the expected information.

These operations require a continuous ability domain. For a sampled bank,
use a differentiable smoother before computing information.

### Information on the score scale

A predictor maps ability to scores ``η`` with Jacobian ``J``. The response
function supplies information ``I_η`` about those scores. Combining the two
gives ability information ``J^\mathsf{T} I_η J``.

```@example information
θ = [0.4, -0.2]
η, J = FittedItemBanks.predictor_value_and_derivative(bank.predictor, 1, θ)
Iη = response_information(bank.response_function, η)
@assert J' * Iη * J ≈ expected_item_information(ItemResponse(bank, 1), θ)
Iη
```

For `K` categories, [`CumulativeCdf`](@ref) uses `K - 1` boundary scores. Its
information matrix is tridiagonal because each boundary affects two adjacent
categories. [`Softmax`](@ref) uses `K` logits and has information
``\operatorname{diag}(p) - p p^\mathsf{T}``. For both response functions,
[`expected_item_information`](@ref) evaluates the product directly, so you only
need [`response_information`](@ref) when working with the scores themselves.

For [`GPCMItemBank`](@ref) and [`NominalItemBank`](@ref), each logit depends
on the same scalar score ``z(θ)``. Its slope with respect to that score is
the category rank ``r_k``. Partial credit uses ranks `0:K-1` and nominal
models use the supplied ranks. The analytical calculation uses

``I_θ = \operatorname{Var}_p(r)\, ∇z(θ) ∇z(θ)^\mathsf{T}.``

The resulting information has rank at most one, even for nonlinear scores.
Softmax models with independent logit gradients use the full Jacobian and
can have higher rank.

### Rank-one information for vector abilities

Use [`expected_item_information_factor`](@ref) to work with a weight and
direction without constructing a square matrix. For a logistic item with
score ``g(a^\mathsf{T}θ)``, the direction is ``a`` and the weight is
``p(1-p)g'(a^\mathsf{T}θ)^2``. For example, take ``g(x) = x + x^3 - 2``.

```@example information
using FittedItemBanks: Logistic

projection = LinearProjection([1.0; -2.0;;])
curve = MonotonicPolynomial([-2.0], [[1.0, 0.0, 1.0]])
model = CdfItemBank(Logistic(), ComposedPredictor(curve, projection))
ir = ItemResponse(model, 1)
x = [1.0, 0.0]
info = expected_item_information_factor(ir, x)
@assert info isa RankOneInformation
@assert info.weight == 4.0 && info.direction == [1.0, -2.0]
@assert Matrix(info) ≈ expected_item_information(ir, x)
Matrix(info)
```

Changing ability changes the weight while the projection stays fixed. This
also works for shared projections in graded response, partial credit and
nominal models. The direction can share storage with the item bank. Treat it
as read-only. For a nonlinear innermost predictor its gradient can itself
depend on ability.

For scalar ability the result is a number. For vector ability, check
`info isa RankOneInformation` before using its fields. Independent logits
and whole-bank AD return a matrix. Both forms support `Matrix(info)`.

### Accumulating information

Use [`add_information!`](@ref) to sum item information at a fixed vector
ability. It accepts both rank-one factors and ordinary matrices. The
rank-one update writes directly into both triangles of the accumulator.

```@example information
items = (ir, ItemResponse(bank, 1))
total = zeros(length(x), length(x))
for item in items
    add_information!(total, expected_item_information_factor(item, x))
end
@assert total ≈ sum(expected_item_information(item, x) for item in items)
total
```

For scalar ability, sum the numbers returned by [`expected_item_information`](@ref).

### Choosing a differentiation strategy

The `strategy` argument to [`expected_item_information`](@ref) controls which
derivatives to compute automatically. The backend determines how to compute
them. For example, compare the analytical result for the graded response
model above with two independent AD calculations.

```@example information
item = ItemResponse(bank, 1)
analytical = expected_item_information(item, θ; strategy = AnalyticalOnly())
whole = expected_item_information(item, θ; strategy = AutomaticOnly())
parts = expected_item_information(item, θ; strategy = ComponentwiseAutomatic())
@assert analytical ≈ whole && analytical ≈ parts
analytical
```

For this item, `AutomaticOnly()` differentiates all log probabilities in one
call at `θ`. `ComponentwiseAutomatic()` differentiates the linear projection
at `θ`, the threshold subtraction at the projected ability, and the cumulative
response function at the vector of boundary scores. It combines those
derivatives by the chain rule.

Use the default `PreferAnalytical()` to mix analytical methods and AD. For
example, a custom predictor can use AD while the response function uses an
analytical method. Use `AnalyticalOnly()` to detect missing derivatives.

Pass a DifferentiationInterface backend independently of the strategy.
For example, with DifferentiationInterface and ForwardDiff loaded, use
`expected_item_information(item, θ, AutoForwardDiff(); strategy = AutomaticOnly())`.
Omitting the strategy keeps the analytical methods enabled. Load ForwardDiff
to supply the default backend if AD is needed.

Observed information uses the second derivative or Hessian of
[`log_resp`](@ref) for the selected outcome. It accepts a backend directly.

```@docs
PreferAnalytical
AnalyticalOnly
AutomaticOnly
ComponentwiseAutomatic
response_information
expected_item_information
RankOneInformation
expected_item_information_factor
add_information!
observed_item_information
```

## Logarithmic probabilities

```@docs
LogItemBank
```

## Testing an item bank

When implementing an `AbstractItemBank`, either in another package or for inclusion
here, use the `Test` extension to check the response interface:

```julia
using Test, FittedItemBanks

bank_tests = Base.get_extension(FittedItemBanks, :TestExt)
@testset "MyItemBank" begin
    # bank is an instance of your implementation.
    bank_tests.test_item_bank(bank, [-40.0, -0.7, 0.0, 0.9, 40.0];
        strictly_positive=true)
end
```

The helper checks metadata, category ordering, probability bounds and normalization,
and agreement between scalar, vector, and log responses. Supply valid abilities
for your bank: scalars for scalar domains, or vectors of length `domdims(bank)` for
vector domains. Include ordinary and extreme finite abilities to exercise numerical
stability.

Ordinary probability comparisons allow small absolute errors near zero, such as
those from computing a complement as `1 - p`; adjust `rtol` and `atol` if needed.
Log normalization and scalar/vector log agreement are checked separately.

Set `strictly_positive=true` only if every category has mathematically positive
probability at every supplied ability. This requires finite log probabilities even
when ordinary probabilities underflow. Otherwise, leave it at its default `false`,
which allows `-Inf` for exact zero probabilities.

For a raw `PointsItemBank`, use `bank_tests.test_points_item_bank(bank)` to check
its `item_xs`/`item_ys` interface; use `test_item_bank` for continuous smoothed
wrappers. Add model-specific tests for numerical accuracy, derivatives, and other
operations beyond the response contract. If contributing a bank here, also add a
fixture to `test/invariants.jl`.
