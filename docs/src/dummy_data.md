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

```@docs
FittedItemBanks.DummyData.dummy_item_bank
```
