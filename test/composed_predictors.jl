using Test, FittedItemBanks
using BSplines: BSplineBasis
using Distributions: Normal, Logistic, cdf, ccdf, logcdf, logccdf
using FittedItemBanks: subset, subset_view, convert_parameter_type, item_domain
using ForwardDiff: gradient

@testset "item-wise nonlinear projection" begin
    projection = LinearProjection([1.0 -0.5; -2.0 0.75])
    θ = [0.5, -0.75]
    @test projection(1, θ) == 2.0
    @test projection(2, θ) == -0.8125
    @test_throws DimensionMismatch projection(1, [1.0])
    @test_throws DimensionMismatch ComposedPredictor(MonotonicPolynomial([0.0], [[1.0]]), projection)
    @test_throws ArgumentError ComposedPredictor(projection, projection)

    poly = MonotonicPolynomial([0.1, -0.2], [[1.0, 0.0, 0.25], [0.5, 0.0, 1.0]])
    spline = BSplinePredictor([BSplineBasis(4, [-2.0, 2.0]) for _ in 1:2],
        [[-1.0, -0.75, 0.25, 1.0], [-2.0, 0.0, 0.5, 3.0]])
    for outer in (poly, spline), dist in (Logistic(), Normal())
        p = ComposedPredictor(outer, projection)
        bank = CdfItemBank(dist, p)
        @test length(bank) == 2
        @test domdims(bank) == 2
        @test DomainType(bank) === VectorContinuousDomain()
        for (i, projected) in enumerate((2.0, -0.8125))
            ir = ItemResponse(bank, i)
            z = outer(i, projected)
            @test p(i, θ) ≈ z
            @test resp_vec(ir, θ) ≈ [ccdf(dist, z), cdf(dist, z)]
            @test log_resp_vec(ir)(θ) ≈ [logccdf(dist, z), logcdf(dist, z)]
            @test log_resp_vec(ir, θ) ≈ log_resp_vec(ir)(θ)
            @test item_params(bank, i).inner.weights == projection.weights[:, i]
            @test item_params(bank, i).outer == item_params(outer, i)
        end
        single = convert_parameter_type(Float32, bank)
        @test eltype(resp_vec(ItemResponse(single, 1), Float32.(θ))) === Float32
        wrapped = GuessAndSlipItemBank(bank; guesses = [0.1, 0.2], slips = [0.05, 0.1])
        @test resp(ItemResponse(wrapped, 1), θ) ≈ 0.1 + 0.85 * cdf(dist, outer(1, 2.0))
        Base.get_extension(FittedItemBanks, :TestExt).test_item_bank(bank,
            [θ, -θ, zeros(2), [100.0, -100.0]]; strictly_positive = true)
    end
    p = ComposedPredictor(poly, projection)
    @test gradient(x -> p(1, x), θ) ≈ (1 + 0.75 * 2^2) .* [1.0, -2.0]
    copied = subset(p, [2, 1])
    viewed = subset_view(p, [2, 1])
    @test copied(1, θ) == viewed(1, θ) == p(2, θ)
    projection.weights[1, 2] += 1
    @test copied(1, θ) != viewed(1, θ) == p(2, θ)
    poly.xis[2] += 1
    @test viewed(1, θ) == p(2, θ)
end

@testset "projected ability domains" begin
    poly = MonotonicPolynomial([0.25], [[1.0, 0.0, 0.5]])
    projection = LinearProjection([2.0; 0.5;;])
    p = ComposedPredictor(poly, projection)
    bank = CdfItemBank(Normal(), p)
    ir = ItemResponse(bank, 1)
    lo, hi = item_domain(ir; reference_point = [-1.0, 0.5], mass = 0.1)
    @test resp(ir, lo) ≈ 0.1
    @test resp(ir, hi) ≈ 0.9
    lo, hi = item_bank_domain(bank; thresh = 0.1)
    for i in 1:2
        @test resp(ir, [j == i ? lo[i] : 0.0 for j in 1:2]) ≈ 0.1
        @test resp(ir, [j == i ? hi[i] : 0.0 for j in 1:2]) ≈ 0.9
    end
    spline = BSplinePredictor([BSplineBasis(2, [-1.0, 3.0])], [[-1.0, 2.0]])
    signed = LinearProjection([-2.0; 0.5;;])
    projected = CdfItemBank(Logistic(), ComposedPredictor(spline, signed))
    @test item_bank_domain(projected) == ([-1.5, -2.0], [0.5, 6.0])

    # The same transformation works with a scalar or an affine MIRT inner predictor.
    for a in ([2.0], [2.0;;])
        inner = SlopeIntercept([0.5], a)
        model = CdfItemBank(Logistic(), ComposedPredictor(poly, inner))
        @test DomainType(model) === DomainType(inner)
        lo, hi = item_bank_domain(model; thresh = 0.1)
        @test resp(ItemResponse(model, 1), lo) ≈ 0.1
        @test resp(ItemResponse(model, 1), hi) ≈ 0.9
    end
end
