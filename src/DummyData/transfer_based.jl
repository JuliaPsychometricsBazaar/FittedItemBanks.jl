dummy_difficulties(rng, num_questions) = rand(rng, std_normal, num_questions)
dummy_discriminations(rng, n, ::Nothing) = abs_rand(rng, Normal(2.0, 0.2), n)
function dummy_discriminations(rng, n, dims::Integer)
    dims > 0 || throw(ArgumentError("the number of dimensions must be positive"))
    abs_rand(rng, Normal(2.0, 0.2), dims, n)
end
dummy_guesses(rng, num_questions) = clamp_rand(rng, Normal(0.0, 0.2), num_questions)
dummy_slips(rng, num_questions) = clamp_rand(rng, Normal(0.0, 0.2), num_questions)

function dummy_predictor(rng::AbstractRNG, ::Type{LinearProjection}, n,
        dims::Union{Nothing, Integer} = nothing)
    LinearProjection(dummy_discriminations(rng, n, dims))
end

function dummy_predictor(rng::AbstractRNG, ::Type{DifficultyDiscrimination}, n,
        dims::Union{Nothing, Integer} = nothing)
    DifficultyDiscrimination(dummy_difficulties(rng, n), dummy_discriminations(rng, n, dims))
end

function dummy_predictor(rng::AbstractRNG, ::Type{SlopeIntercept}, n,
        dims::Union{Nothing, Integer} = nothing)
    convert(SlopeIntercept, dummy_predictor(rng, DifficultyDiscrimination, n, dims))
end

function dummy_item_bank(rng::AbstractRNG, ::typeof(ItemBank2PL), n)
    CdfItemBank(std_logistic, dummy_predictor(rng, DifficultyDiscrimination, n))
end

function dummy_item_bank(rng::AbstractRNG, ::typeof(ItemBankMirt2PL), n, dims::Integer)
    CdfItemBank(std_logistic, dummy_predictor(rng, DifficultyDiscrimination, n, dims))
end

function dummy_item_bank(rng::AbstractRNG, ::typeof(ItemBank3PL), n)
    guesses = dummy_guesses(rng, n)
    GuessAndSlipItemBank(dummy_item_bank(rng, ItemBank2PL, n); guesses)
end

function dummy_item_bank(rng::AbstractRNG, ::typeof(ItemBankMirt3PL), n, dims::Integer)
    guesses = dummy_guesses(rng, n)
    GuessAndSlipItemBank(dummy_item_bank(rng, ItemBankMirt2PL, n, dims); guesses)
end

function dummy_item_bank(rng::AbstractRNG, ::typeof(ItemBank4PL), n)
    guesses, slips = dummy_guesses(rng, n), dummy_slips(rng, n)
    GuessAndSlipItemBank(dummy_item_bank(rng, ItemBank2PL, n); guesses, slips)
end

function dummy_item_bank(rng::AbstractRNG, ::typeof(ItemBankMirt4PL), n, dims::Integer)
    guesses, slips = dummy_guesses(rng, n), dummy_slips(rng, n)
    GuessAndSlipItemBank(dummy_item_bank(rng, ItemBankMirt2PL, n, dims); guesses, slips)
end
