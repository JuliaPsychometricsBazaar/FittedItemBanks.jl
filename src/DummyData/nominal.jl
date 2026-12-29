function dummy_predictor(rng::AbstractRNG, ::Type{Thresholds}, n)
    # Use ordered steps so that the same draw works for both GRM and GPCM.
    Thresholds([sort!(unique!(randn(rng, rand(rng, 1:4)))) for _ in 1:n])
end

function dummy_predictor(rng::AbstractRNG, ::Type{NominalScores}, n)
    cuts = [randn(rng, rand(rng, 2:5)) for _ in 1:n]
    ranks = [shuffle(rng, 1:length(c)) for c in cuts]
    NominalScores(ranks, cuts)
end

function dummy_item_bank(rng::AbstractRNG, model::Union{typeof(GRMItemBank), typeof(GPCMItemBank)},
        n, dims::Union{Nothing, Integer} = nothing)
    projection = dummy_predictor(rng, LinearProjection, n, dims)
    model(ComposedPredictor(dummy_predictor(rng, Thresholds, n), projection))
end

function dummy_item_bank(rng::AbstractRNG, ::Type{NominalItemBank}, n,
        dims::Union{Nothing, Integer} = nothing)
    scores = dummy_predictor(rng, NominalScores, n)
    projection = dummy_predictor(rng, LinearProjection, n, dims)
    ResponseItemBank(Softmax(), ComposedPredictor(scores, projection))
end
