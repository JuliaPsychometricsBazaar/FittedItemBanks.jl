"""
    ItemBank2PL(difficulties, discriminations)

Build a two-parameter logistic bank. A discrimination vector selects scalar
abilities. A matrix selects vector abilities, with one column per item, even
when the matrix has only one row.
"""
function ItemBank2PL(difficulties, discriminations::AbstractVecOrMat)
    CdfItemBank(std_logistic, DifficultyDiscrimination(difficulties, discriminations))
end

"""
    ItemBank3PL(difficulties, discriminations, guesses)

Add a lower asymptote to [`ItemBank2PL`](@ref). Supply one shared guessing
probability or a vector of per-item probabilities.
"""
function ItemBank3PL(difficulties, discriminations, guesses)
    GuessAndSlipItemBank(ItemBank2PL(difficulties, discriminations); guesses)
end

"""
    ItemBank4PL(difficulties, discriminations, guesses, slips)

Add lower and upper asymptotes to [`ItemBank2PL`](@ref). Each item has
limits `guess` and `1 - slip`. Either argument can be a scalar or a vector.
"""
function ItemBank4PL(difficulties, discriminations, guesses, slips)
    GuessAndSlipItemBank(ItemBank2PL(difficulties, discriminations); guesses, slips)
end
