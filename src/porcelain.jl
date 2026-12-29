# TODO: 1PL

"""
Convenience function to construct an item bank of the standard 2-parameter
logistic single-dimensional IRT model.
"""
function ItemBank2PL(
        difficulties,
        discriminations::AbstractVector
)
    CdfItemBank(std_logistic, DifficultyDiscrimination(difficulties, discriminations))
end

"""
Convenience function to construct an item bank of the standard 3-parameter
logistic single-dimensional IRT model.
"""
function ItemBank3PL(
        difficulties,
        discriminations,
        guesses
)
    GuessAndSlipItemBank(ItemBank2PL(difficulties, discriminations); guesses)
end

"""
Convenience function to construct an item bank of the standard 4-parameter
logistic single-dimensional IRT model.
The lower and upper asymptotes are `guess` and `1 - slip` for each item.
"""
function ItemBank4PL(
        difficulties,
        discriminations,
        guesses,
        slips
)
    GuessAndSlipItemBank(ItemBank2PL(difficulties, discriminations); guesses, slips)
end

"""
Convenience function to construct an item bank of the standard 2-parameter
logistic MIRT model.
"""
function ItemBankMirt2PL(
        difficulties,
        discriminations::AbstractMatrix
)
    CdfItemBank(std_logistic, DifficultyDiscrimination(difficulties, discriminations))
end

"""
Convenience function to construct an item bank of the standard 3-parameter
logistic MIRT model.
"""
function ItemBankMirt3PL(
        difficulties,
        discriminations,
        guesses
)
    GuessAndSlipItemBank(ItemBankMirt2PL(difficulties, discriminations); guesses)
end

"""
Convenience function to construct an item bank of the standard 4-parameter
logistic MIRT model.
The lower and upper asymptotes are `guess` and `1 - slip` for each item.
"""
function ItemBankMirt4PL(
        difficulties,
        discriminations,
        guesses,
        slips
)
    GuessAndSlipItemBank(ItemBankMirt2PL(difficulties, discriminations); guesses, slips)
end
