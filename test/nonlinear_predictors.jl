using Test, FittedItemBanks
using BSplines: BSplineBasis, Spline
using Distributions: Normal, Logistic, cdf, ccdf, logcdf, logccdf
using FittedItemBanks: subset, subset_view, convert_parameter_type, VectorOfVectors

@testset "monotonic polynomial scores" begin
    p = MonotonicPolynomial([-0.5, 0.25], [[1.0, 0.0, 0.5], [2.0]])
    @test p.as == [[1.0, 0.0, 1.5], [2.0]]
    @test_throws DimensionMismatch MonotonicPolynomial([0.0], [[1.0], [1.0]])
    stored = MonotonicPolynomial(VectorOfVectors(p.as), p.xis, VectorOfVectors(p.bs))
    @test stored.xis === p.xis
    @test stored.as == p.as
    @test stored.bs == p.bs
    @test stored(1, 0.5) == p(1, 0.5)
    for dist in (Logistic(), Normal(0.1, 1.5))
        bank = CdfItemBank(dist, p)
        ir = ItemResponse(bank, 1)
        evaluate = log_resp_vec(ir)
        for θ in (-10.0, -0.5, 0.0, 0.75, 10.0)
            z = -0.5 + θ + 0.5θ^3
            @test p(1, θ) ≈ z
            @test resp_vec(ir, θ) ≈ [ccdf(dist, z), cdf(dist, z)]
            @test evaluate(θ) ≈ [logccdf(dist, z), logcdf(dist, z)]
            @test resp(ir, θ) ≈ cdf(dist, z)
        end
        lo, hi = item_bank_domain(bank; items = [1], thresh = 0.1)
        @test resp(ir, lo) ≈ 0.1
        @test resp(ir, hi) ≈ 0.9
    end
end

@testset "B-spline scores and extrapolation" begin
    basis = BSplineBasis(4, [-2.0, 0.0, 2.0])
    params = [-2.0, -0.5, 0.5, 0.75, 2.0]
    p = BSplinePredictor([basis], [params])
    reference = Spline(basis, params)
    @test_throws DimensionMismatch BSplinePredictor([basis], [params, params])
    @test_throws DimensionMismatch BSplinePredictor([basis], [params[1:4]])
    for dist in (Logistic(), Normal())
        bank = CdfItemBank(dist, p)
        ir = ItemResponse(bank, 1)
        @test item_bank_domain(bank) == (-2.0, 2.0)
        for θ in (-2.0, -1.5, 0.0, 0.75, 2.0)
            z = reference(θ)
            @test p(1, θ) ≈ z
            @test resp_vec(ir, θ) ≈ [ccdf(dist, z), cdf(dist, z)]
            @test log_resp_vec(ir)(θ) ≈ [logccdf(dist, z), logcdf(dist, z)]
            @test resp(ir, θ) ≈ cdf(dist, z)
        end
    end
    # The boundary pieces continue beyond the knots.
    linear = BSplinePredictor([BSplineBasis(2, [-1.0, 1.0])], [[-1.0, 1.0]])
    @test linear(1, -3.0) ≈ -3.0
    @test linear(1, 3.0) ≈ 3.0
    @test resp(ItemResponse(CdfItemBank(Logistic(), linear), 1), false, 40.0) > 0
end

@testset "nonlinear predictor storage" begin
    for p in (MonotonicPolynomial([0.1, 0.2], VectorOfVectors([[1.0], [2.0]])),
            BSplinePredictor([BSplineBasis(2, [-1.0, 1.0]) for _ in 1:2],
                VectorOfVectors([[-1.0, 1.0], [-1.0, 2.0]])))
        bank = CdfItemBank(Normal(), p)
        single = convert_parameter_type(Float32, bank)
        @test eltype(resp_vec(ItemResponse(single, 1), 0.1f0)) === Float32
        copied = subset(bank, [2])
        viewed = subset_view(bank, [2])
        @test item_params(copied, 1) == item_params(viewed, 1) == item_params(bank, 2)
        coefficients = p isa MonotonicPolynomial ? p.bs : p.params
        coefficients[2][1] += 0.25
        @test item_params(viewed, 1) == item_params(bank, 2)
        @test item_params(copied, 1) != item_params(bank, 2)
    end
end
