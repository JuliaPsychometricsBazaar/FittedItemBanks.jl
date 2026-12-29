"""
    reparameterize(form, x)

Convert every linear predictor in `x` to [`SlopeIntercept`](@ref) or
[`DifficultyDiscrimination`](@ref). This visits both parts of a
[`ComposedPredictor`](@ref) and preserves response functions, wrappers
and other predictors. Unchanged parameter arrays are shared.

For a single linear predictor, `convert(form, p)` does the same conversion.
The subtracted intercept is the difficulty times the sum of the item's
slopes. Converting back requires a nonzero slope sum for every item.
"""
function reparameterize(form::Union{Type{SlopeIntercept}, Type{DifficultyDiscrimination}}, x)
    _reparameterize(form, x)
end

_reparameterize(form, x) = x
_reparameterize(form, p::LinearPredictor) = convert(form, p)

function _reparameterize(form, p::ComposedPredictor)
    ComposedPredictor(_reparameterize(form, p.outer), _reparameterize(form, p.inner))
end

function _reparameterize(form, bank::ResponseItemBank)
    ResponseItemBank(bank.response_function, _reparameterize(form, bank.predictor))
end

function _reparameterize(form, bank::GuessAndSlipItemBank)
    GuessAndSlipItemBank(bank.guesses, bank.slips, _reparameterize(form, bank.inner_bank))
end

_reparameterize(form, bank::LogItemBank) = LogItemBank(_reparameterize(form, bank.inner))
_reparameterize(form, bank::OneDimensionItemBankAdapter) =
    OneDimensionItemBankAdapter(_reparameterize(form, bank.inner_bank))
_reparameterize(form, ir::ItemResponse) =
    ItemResponse(_reparameterize(form, ir.item_bank), ir.index)
