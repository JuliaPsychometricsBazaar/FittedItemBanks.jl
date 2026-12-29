# Generating dummy data

Use the bank constructor directly in place of the former `SimpleItemBankSpec`.
Pass an explicit random number generator for reproducible examples, or omit
it to use Julia's default generator.

```@example dummy
using FittedItemBanks, FittedItemBanks.DummyData
using Random: Xoshiro

rng = Xoshiro(42)
scalar = dummy_item_bank(rng, ItemBank3PL, 10)
multi = dummy_item_bank(rng, ItemBankMirt3PL, 10, 2)
graded = dummy_item_bank(rng, GRMItemBank, 10)
spec_description_short.((scalar, multi, graded))
```

The 2PL, 3PL and 4PL constructors have separate MIRT forms. For
`GRMItemBank`, `GPCMItemBank` and `NominalItemBank`, omit the dimension
count for scalar abilities or supply a positive count for vector abilities.
Passing `1` selects a vector of length one. GRM and GPCM use step thresholds.

## Generating predictors

Draw predictors separately to share the same parameters across models.
Here both models use the same projection and strictly increasing thresholds.
Each item has between two and five categories.

```@example dummy
projection = dummy_predictor(rng, LinearProjection, 10, 2)
thresholds = dummy_predictor(rng, Thresholds, 10)
steps = ComposedPredictor(thresholds, projection)
grm, gpcm = GRMItemBank(steps), GPCMItemBank(steps)
θ = [0.2, -0.5]
[resp_vec(ItemResponse(bank, 1), θ) for bank in (grm, gpcm)]
```

Predictors can also be reused across nonlinear and nominal models. The
polynomial below has degree five by default. To use a B-spline, substitute
`BSplinePredictor` for `MonotonicPolynomial`.

```@example dummy
curve = dummy_predictor(rng, MonotonicPolynomial, 10)
scores = dummy_predictor(rng, NominalScores, 10)
nonlinear = ComposedPredictor(curve, projection)
nominal = ResponseItemBank(Softmax(), ComposedPredictor(scores, nonlinear))
resp_vec(ItemResponse(nominal, 1), θ)
```

```@docs
FittedItemBanks.DummyData.dummy_item_bank
FittedItemBanks.DummyData.dummy_predictor
```
