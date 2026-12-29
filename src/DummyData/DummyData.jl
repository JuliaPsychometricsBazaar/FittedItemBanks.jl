module DummyData

using Distributions: Normal, Categorical
using Random
using ArraysOfArrays: VectorOfVectors
using BSplines

import ..ItemBank2PL, ..ItemBank3PL, ..ItemBank4PL
import ..ItemBankMirt2PL, ..ItemBankMirt3PL, ..ItemBankMirt4PL
import ..AbstractItemBank, ..DomainType, ..OneDimContinuousDomain, ..VectorContinuousDomain, ..domdims
import ..ResponseType, ..BooleanResponse, ..MultinomialResponse
import ..GuessAndSlipItemBank, ..CdfItemBank, ..ResponseItemBank, ..Softmax, ..std_logistic
import ..DifficultyDiscrimination, ..SlopeIntercept, ..LinearProjection, ..ComposedPredictor
import ..Thresholds, ..NominalScores, ..MonotonicPolynomial, ..BSplinePredictor
import ..ItemResponse, ..resp_vec, ..responses
import ..MonopolyItemBank, ..BSplineItemBank
import ..GRMItemBank, ..GPCMItemBank, ..NominalItemBank
import ..DichotomousPointsItemBank, ..DichotomousSmoothedItemBank, ..KernelSmoother
import ..gauss_kern, ..gridify
import ..FittedItemBanks: FittedItemBanks

export dummy_predictor, dummy_item_bank, convert_dummy_item_bank
export dummy_abilities, dummy_responses, dummy_full

const default_num_questions = 8000
const default_num_testees = 30
const std_normal = Normal()

abs_rand(rng, dist, dims...) = abs.(rand(rng, dist, dims...) .- 0.1) .+ 0.1
clamp_rand(rng, dist, dims...) = clamp.(rand(rng, dist, dims...), 0.0, 0.4)

"""
    dummy_item_bank([rng], constructor, num_items, args...)

Generate a random bank using its public constructor. Pass a dimension count
after the item count for MIRT. Categorical constructors accept either form.
For example, `dummy_item_bank(ItemBank2PL, 10)` creates ten scalar items and
`dummy_item_bank(GRMItemBank, 10, 2)` creates ten two-dimensional graded items.
"""
function dummy_item_bank(constructor::Union{Type, Function}, args...; kwargs...)
    dummy_item_bank(Random.default_rng(), constructor, args...; kwargs...)
end

"""
    dummy_predictor([rng], predictor_type, num_items, args...)

Generate an item-specific predictor. For `DifficultyDiscrimination`,
`SlopeIntercept` and `LinearProjection`, supply an optional dimension count
for vector abilities. `MonotonicPolynomial` takes an optional order parameter
`k` (default 2) and generates degree `2k + 1`. `BSplinePredictor`, `Thresholds`
and `NominalScores` take only the item count.

Use `ComposedPredictor` to combine predictors with matching item counts.
"""
function dummy_predictor(kind::Type, args...)
    dummy_predictor(Random.default_rng(), kind, args...)
end

include("./transfer_based.jl")
include("./flexible.jl")
include("./nominal.jl")
include("./simulation.jl")

end
