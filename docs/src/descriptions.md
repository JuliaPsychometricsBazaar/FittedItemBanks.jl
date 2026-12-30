# Model descriptions

Use [`model_description`](@ref FittedItemBanks.model_description) on a bank to get a readable description,
a compact label for plots or a slug for filenames. These three calls replace
`spec_description_long`, `spec_description_short` and `spec_description_slug`,
respectively.

```@example labels
using FittedItemBanks
using FittedItemBanks: Normal
base = ItemBank2PL([0.0], [1.0; 0.5;;])
bank = GuessAndSlipItemBank(base; slips = 0.1)
@assert model_description(bank; format = :short) == "3PLu MIRT 2D"
@assert model_description(bank; format = :slug) == "3plu_mirt_2d"
model_description(bank)
```

A vector of coefficients gives a scalar ability. A matrix adds the MIRT
suffix even for one row. The slug describes the model family. Banks with
different item parameters can share a slug.

## Conventional names

For a linear score with the standard logistic CDF, the supplied asymptotes
determine the name. An explicit zero still counts. The upper asymptote is
`1 - slip`.

| Supplied arguments | Short label |
|---|---|
| Neither | `2PL` |
| `guesses` | `3PL` |
| `slips` | `3PLu` |
| Both | `4PL` |

A linear model with the standard normal CDF is `2PNO`. The scaled logistic
approximation to the normal ogive is `2PLN`. A graded model with the standard
normal CDF is `Probit GRM`. For other combinations, the description names
the transformations and any supplied asymptotes.

Changing between difficulty-discrimination and slope-intercept parameters
keeps the short label and slug. The long form identifies the parameterisation.
Logarithmic storage preserves all three forms.

```@example labels
converted = reparameterize(SlopeIntercept, bank)
@assert model_description(converted; format = :slug) == "3plu_mirt_2d"
@assert model_description(LogItemBank(bank)) == model_description(bank)
model_description(converted)
```

## Inspecting a composition

A model name can include a nonlinear transformation. Here a polynomial acts
on a three-dimensional projection before applying the step thresholds.
The summary shows the predictor from its outermost transformation down to
its input.

```@example labels
projection = LinearProjection([1.0; -0.5; 0.75;;])
curve = MonotonicPolynomial([0.1], [[1.0, 0.0, 0.25]])
score = ComposedPredictor(curve, projection)
steps = ComposedPredictor(Thresholds([-0.5, 0.5]), score)
credit = GPCMItemBank(steps)
@assert model_description(credit; format = :short) == "Monopoly GPCM MIRT 3D"
FittedItemBanks.power_summary(stdout, credit)
```

For sampled banks the description identifies the grid or smoother. It
doesn't assume which model produced the tabulated values. The summary
also reports cached log probabilities and logarithmic storage.

## Custom components

A new component gets its Julia type name by default. To give a predictor
a conventional label, define [`FittedItemBanks.predictor_description`](@ref).
Return three strings. Use a lowercase slug with underscores between words.

```@example labels
struct CubicScore end
(::CubicScore)(i, θ) = θ^3
Base.length(::CubicScore) = 1
FittedItemBanks.DomainType(::CubicScore) = OneDimContinuousDomain()
FittedItemBanks.domdims(::CubicScore) = 0
FittedItemBanks.predictor_description(::CubicScore) =
    (; short = "Cubic", long = "cubic transformation", slug = "cubic")
custom = CdfItemBank(Normal(), CubicScore())
@assert model_description(custom; format = :short) == "Cubic Probit"
model_description(custom)
```

For a custom bank, distribution, response function, kernel or smoother,
specialize [`FittedItemBanks.component_description`](@ref) with the same
three fields. Keep dimensions out of the label. The bank's domain supplies
them once at the end.
