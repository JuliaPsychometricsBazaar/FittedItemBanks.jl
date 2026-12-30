using Test, FittedItemBanks
using Distributions: Normal, Logistic, cdf, ccdf, logcdf, logccdf
using FittedItemBanks: subset, subset_view, convert_parameter_type, item_domain

@testset "linear predictors and links" begin
    b = [-0.5, 0.25]
    for (a, θ, z, domain, dims) in (
            ([1.5, 0.75], 0.75, 0.375, OneDimContinuousDomain(), 0),
            ([1.5 0.75; 0.1 -0.5], [0.75, -0.25], 0.625, VectorContinuousDomain(), 2))
        p = DifficultyDiscrimination(b, a)
        q = convert(SlopeIntercept, p)
        @test p(2, θ) ≈ z
        @test q(2, θ) ≈ z
        @test convert(DifficultyDiscrimination, q).difficulties ≈ b
        @test item_params(q, 2).slope == item_params(p, 2).discrimination
        for dist in (Logistic(), Normal(0.1, 1.5))
            bank = CdfItemBank(dist, p)
            alternate = CdfItemBank(dist, q)
            @test CdfItemBank(dist; difficulties = b, discriminations = a) === bank
            @test CdfItemBank(dist; intercepts = q.intercepts, slopes = a) === alternate
            @test reparameterize(SlopeIntercept, bank).predictor.intercepts ≈ q.intercepts
            @test reparameterize(DifficultyDiscrimination, alternate).predictor.difficulties ≈ b
            @test bank.predictor.discriminations === alternate.predictor.slopes === a
            @test bank.response_function.distribution === dist
            @test !hasproperty(bank, :difficulties)
            @test !hasproperty(alternate, :slopes)
            @test all(isapprox.(item_bank_domain(bank), item_bank_domain(alternate)))
            for model in (bank, alternate)
                @test length(model) == 2
                @test DomainType(model) === domain
                @test domdims(model) == dims
                @test item_params(model, 2) == item_params(model.predictor, 2)
                ir = ItemResponse(model, 2)
                @test resp_vec(ir, θ) ≈ [ccdf(dist, z), cdf(dist, z)]
                @test log_resp_vec(ir)(θ) ≈ [logccdf(dist, z), logcdf(dist, z)]
                @test log_resp_vec(ir, θ) ≈ log_resp_vec(ir)(θ)
                @test resp(ItemResponse(GuessAndSlipItemBank(model; guesses = [0.1, 0.2]), 2), θ) ≈
                      0.2 + 0.8 * cdf(dist, z)
                single = convert_parameter_type(Float32, model)
                @test eltype(resp_vec(ItemResponse(single, 2), Float32.(θ))) === Float32
            end
        end
    end
end

@testset "CDF keyword validation" begin
    dist = Logistic()
    b, a = [0.2], [1.5]
    @test_throws ArgumentError CdfItemBank(dist)
    @test_throws ArgumentError CdfItemBank(dist; difficulties = b)
    @test_throws ArgumentError CdfItemBank(dist; slopes = a)
    @test_throws ArgumentError CdfItemBank(dist; intercepts = b, discriminations = a)
    @test_throws ArgumentError CdfItemBank(dist; difficulties = b, discriminations = a, slopes = a)
    @test_throws ArgumentError CdfItemBank(dist; difficulties = b, discriminations = a,
        intercepts = b, slopes = a)
    @test_throws DimensionMismatch CdfItemBank(dist; intercepts = b, slopes = ones(1, 2))
end

@testset "reparameterization" begin
    for slopes in ([0.0], [1.0; -1.0;;]), intercept in (0.0, 0.25)
        p = SlopeIntercept([intercept], slopes)
        @test_throws DomainError convert(DifficultyDiscrimination, p)
        @test_throws DomainError reparameterize(DifficultyDiscrimination, CdfItemBank(Normal(), p))
    end
    # A cancelling slope sum still permits the forward conversion.
    p = DifficultyDiscrimination([0.25], [1.0; -1.0;;])
    @test convert(SlopeIntercept, p).intercepts == [0.0]
    @test convert(DifficultyDiscrimination, p) === p
    @test_throws MethodError reparameterize(Float32, p)

    inner = DifficultyDiscrimination([0.25, -0.5], [2.0, 0.75])
    outer = DifficultyDiscrimination([-0.5, 0.25], [1.25, 0.8])
    bank = CdfItemBank(Normal(), ComposedPredictor(outer, inner))
    wrapped = GuessAndSlipItemBank(bank; guesses = [0.2, 0.1], slips = [0.1, 0.05])
    ir = ItemResponse(LogItemBank(wrapped), 2)
    changed = reparameterize(SlopeIntercept, ir)
    converted = changed.item_bank.inner_bank
    @test changed.index == ir.index
    @test converted.guesses === wrapped.guesses
    @test converted.slips === wrapped.slips
    @test converted.inner_bank.response_function === bank.response_function
    @test converted.inner_bank.predictor.outer isa SlopeIntercept
    @test converted.inner_bank.predictor.inner isa SlopeIntercept
    @test reparameterize(SlopeIntercept, changed) === changed
    restored = reparameterize(DifficultyDiscrimination, changed)
    for θ in (-10.0, 0.0, 0.75, 10.0)
        @test log_resp_vec(changed, θ) ≈ log_resp_vec(ir, θ)
        @test log_resp_vec(restored, θ) ≈ log_resp_vec(ir, θ)
    end
end

@testset "predictor storage and views" begin
    for form in (DifficultyDiscrimination, SlopeIntercept)
        @test_throws DimensionMismatch form([0.0], [1.0, 2.0])
        @test_throws DimensionMismatch form([0.0], ones(2, 2))
        for a in ([1.0, 2.0], [1.0 2.0; 0.5 0.5])
            b = [0.0, 1.0]
            bank = CdfItemBank(Logistic(), form(b, a))
            copied = subset(bank, [2, 1])
            viewed = subset_view(bank, [2, 1])
            @test item_params(copied, 1) == item_params(viewed, 1) == item_params(bank, 2)
            b[2] = 0.25
            a[end] = -1.0
            @test item_params(viewed, 1) == item_params(bank, 2)
            @test item_params(copied, 1) != item_params(bank, 2)
        end
    end
    # A one-row matrix takes a one-element ability vector.
    mirt = CdfItemBank(Logistic(), DifficultyDiscrimination([0.5], ones(1, 1)))
    @test domdims(mirt) == 1
    @test resp(ItemResponse(mirt, 1), [0.5]) == 0.5
end

@testset "MIRT projection and descriptions" begin
    bank = ItemBank2PL([0.5], [2.0; 1.0;;])
    alternate = reparameterize(SlopeIntercept, bank)
    @test model_description(bank) == model_description(bank; format = :long)
    @test_throws ArgumentError model_description(bank; format = :unknown)
    @test model_description(bank; format = :short) == "2PL MIRT 2D"
    @test model_description(alternate; format = :slug) == "2pl_mirt_2d"
    withenv("LANG" => "C.UTF-8") do
        description = model_description(alternate; format = :long)
        @test startswith(description, "Two-parameter")
        @test occursin("slope-intercept", description)
    end
    @test model_description(GuessAndSlipItemBank(alternate; guesses = [0.2]); format = :short) == "3PL MIRT 2D"
    for model in (bank, alternate)
        ir = ItemResponse(model, 1)
        lo, hi = item_domain(ir; reference_point = [0.0, 0.0], mass = 0.1)
        @test resp(ir, lo) ≈ 0.1
        @test resp(ir, hi) ≈ 0.9
    end
end

struct CubicPredictor
    centers::Vector{Float64}
end
(p::CubicPredictor)(i, θ) = (θ - p.centers[i])^3
Base.length(p::CubicPredictor) = length(p.centers)
FittedItemBanks.DomainType(::CubicPredictor) = OneDimContinuousDomain()
FittedItemBanks.domdims(::CubicPredictor) = 0
FittedItemBanks.item_params(p::CubicPredictor, i) = (; center = p.centers[i])

@testset "custom nonlinear predictor" begin
    bank = CdfItemBank(Normal(), CubicPredictor([0.5]))
    @test item_params(bank, 1) == (; center = 0.5)
    ir = ItemResponse(bank, 1)
    @test resp(ir, 1.0) ≈ cdf(Normal(), 0.125)
    @test log_resp_vec(ir)(1.0) ≈ log_resp_vec(ir, 1.0)
    Base.get_extension(FittedItemBanks, :TestExt).test_item_bank(bank, [-10.0, 0.5, 10.0];
        strictly_positive = true)
end
