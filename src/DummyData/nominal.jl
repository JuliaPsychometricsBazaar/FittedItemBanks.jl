function dummy_item_bank(rng::AbstractRNG, model::Union{typeof(GRMItemBank), typeof(GPCMItemBank)},
        n, dims::Union{Nothing, Integer} = nothing)
    discriminations = dummy_discriminations(rng, n, dims)
    thresholds = [sort!(randn(rng, rand(rng, 1:4))) for _ in 1:n]
    model(; thresholds, discriminations)
end

function dummy_item_bank(rng::AbstractRNG, ::Type{NominalItemBank}, n,
        dims::Union{Nothing, Integer} = nothing)
    cuts = [randn(rng, rand(rng, 2:5)) for _ in 1:n]
    ranks = [shuffle(rng, 1:length(c)) for c in cuts]
    NominalItemBank(ranks, dummy_discriminations(rng, n, dims), cuts)
end
