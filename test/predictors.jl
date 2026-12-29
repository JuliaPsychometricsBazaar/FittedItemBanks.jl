using Test, FittedItemBanks
using Distributions: Normal, Logistic, cdf, ccdf, logcdf, logccdf
using FittedItemBanks: subset, subset_view, convert_parameter_type, item_domain

@testset "linear predictors and links" begin
    b = [-0.5, 0.25]
    for (a, θ, z, domain, dims, classical, si) in (
            ([1.5, 0.75], 0.75, 0.375, OneDimContinuousDomain(), 0,
                TransferItemBank, SlopeInterceptTransferItemBank),
            ([1.5 0.75; 0.1 -0.5], [0.75, -0.25], 0.625, VectorContinuousDomain(), 2,
                CdfMirtItemBank, SlopeInterceptMirtItemBank))
        p = DifficultyDiscrimination(b, a)
        q = SlopeIntercept(p)
        @test p(2, θ) ≈ z
        @test q(2, θ) ≈ z
        @test DifficultyDiscrimination(q).difficulties ≈ b
        @test item_params(q, 2).slope == item_params(p, 2).discrimination
        for dist in (Logistic(), Normal(0.1, 1.5))
            bank = CdfItemBank(dist, p)
            alternate = CdfItemBank(dist, q)
            @test bank isa classical
            @test alternate isa si
            @test classical(dist, b, a) === bank
            @test si(dist, q.intercepts, a) === alternate
            @test si(bank).intercepts ≈ q.intercepts
            @test classical(alternate).difficulties ≈ b
            @test bank.discriminations === alternate.slopes === a
            @test hasproperty(bank, :difficulties)
            @test hasproperty(alternate, :slopes)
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
                @test resp(ItemResponse(GuessItemBank([0.1, 0.2], model), 2), θ) ≈
                      0.2 + 0.8 * cdf(dist, z)
                single = convert_parameter_type(Float32, model)
                @test eltype(resp_vec(ItemResponse(single, 2), Float32.(θ))) === Float32
            end
        end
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
    dist = Logistic()
    @test TransferItemBank{typeof(dist), Vector{Float64}}(dist, [0], [1]) isa TransferItemBank
    @test SlopeInterceptTransferItemBank{typeof(dist)}(dist, [0.0], [1.0]) isa SlopeInterceptTransferItemBank
    # A one-row matrix still accepts a vector-valued ability.
    mirt = CdfItemBank(Logistic(), DifficultyDiscrimination([0.5], ones(1, 1)))
    @test domdims(mirt) == 1
    @test resp(ItemResponse(OneDimensionItemBankAdapter(mirt), 1), 0.5) == 0.5
end

@testset "MIRT projection and descriptions" begin
    bank = ItemBankMirt2PL([0.5], [2.0; 1.0;;])
    alternate = SlopeInterceptMirtItemBank(bank)
    @test spec_description_short(bank) == "2PL MIRT 2D"
    @test spec_description_slug(alternate) == "2pl_mirt_2d"
    withenv("LANG" => "C.UTF-8") do
        description = spec_description_long(alternate)
        @test startswith(description, "Two parameter")
        @test occursin("slope-intercept", description)
    end
    @test spec_description_short(GuessItemBank([0.2], alternate)) == "3PL MIRT 2D"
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
