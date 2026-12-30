# Generating dummy data

Pass a bank constructor and an item count to `dummy_item_bank` to generate
random item parameters. For reproducible draws, pass a seeded random number
generator as the first argument. Otherwise, Julia uses its default generator.

```@example dummy
using FittedItemBanks, FittedItemBanks.DummyData
using Random: Xoshiro

rng = Xoshiro(42)
scalar = dummy_item_bank(rng, ItemBank3PL, 10)
multi = dummy_item_bank(rng, ItemBank3PL, 10, 2)
graded = dummy_item_bank(rng, GRMItemBank, 10)
model_description.((scalar, multi, graded); format = :short)
```

For `ItemBank2PL`, `ItemBank3PL`, `ItemBank4PL`,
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
using FittedItemBanks: Logistic
curve = dummy_predictor(rng, MonotonicPolynomial, 10)
poly_bank = CdfItemBank(Logistic(), curve)
dummy_full(rng, poly_bank; num_testees = 5)
scores = dummy_predictor(rng, NominalScores, 10)
nonlinear = ComposedPredictor(curve, projection)
nominal = NominalItemBank(ComposedPredictor(scores, nonlinear))
resp_vec(ItemResponse(nominal, 1), θ)
```

## Simulating responses

Pass an existing bank to `dummy_full` to simulate independent standard
normal abilities and a response matrix. The returned bank is the one you
supplied. You can also pass a constructor and specify `num_questions`.
Normal draws require a continuous bank. For a discrete grid of probabilities,
wrap it in a `DichotomousSmoothedItemBank` before calling `dummy_full`.

```@example dummy
bank, abilities, answers = dummy_full(rng, grm; num_testees = 30)
binary, traits, correct = dummy_full(rng, ItemBank3PL; num_questions = 10, num_testees = 30)
@assert bank === grm
(size(abilities), size(answers), eltype(answers), size(traits), eltype(correct))
```

Rows of the response matrix are items and columns are testees. Boolean
responses are `false` or `true`. Categorical responses use each item's own
integer labels, so items can have different numbers of categories.

Use the two steps separately to compare banks on the same testees or
supply abilities from your own distribution. For scalar banks, supply a
vector with one value per testee. For vector banks, supply one column per
testee, even when there is just one dimension.

```@example dummy
shared = dummy_abilities(rng, grm, 100)
graded_answers = dummy_responses(rng, grm, shared)
credit_answers = dummy_responses(rng, gpcm, shared)
@assert size(graded_answers) == size(credit_answers) == (10, 100)
dummy_responses(rng, scalar, [-1.0, 0.0, 1.0])
```

## Reference

```@docs
FittedItemBanks.DummyData.dummy_item_bank
FittedItemBanks.DummyData.dummy_predictor
FittedItemBanks.DummyData.dummy_abilities
FittedItemBanks.DummyData.dummy_responses
FittedItemBanks.DummyData.dummy_full
```
