module DummyData

using Distributions: Normal
using Random
using ArraysOfArrays: VectorOfVectors
using BSplines

import ..ItemBank2PL, ..ItemBank3PL, ..ItemBank4PL
import ..ItemBankMirt2PL, ..ItemBankMirt3PL, ..ItemBankMirt4PL
import ..DomainType, ..OneDimContinuousDomain, ..domdims
import ..GuessAndSlipItemBank
import ..ItemResponse, ..resp
import ..MonopolyItemBank, ..BSplineItemBank
import ..GRMItemBank, ..GPCMItemBank, ..NominalItemBank
import ..DichotomousPointsItemBank, ..DichotomousSmoothedItemBank, ..KernelSmoother
import ..gauss_kern, ..gridify
import ..FittedItemBanks: FittedItemBanks

export dummy_item_bank, convert_dummy_item_bank, dummy_full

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

include("./transfer_based.jl")
include("./flexible.jl")
include("./nominal.jl")

end
