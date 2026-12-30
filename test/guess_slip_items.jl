using Distributions: Logistic
using FittedItemBanks
using FittedItemBanks: convert_parameter_type, item_params, params_per_item
using FittedItemBanks: subset, subset_view, Fill

@testset "fixed, per-item and omitted asymptotes" begin
    b, a = [0.0, -0.5], [1.5, 0.75]
    for (inner, θ) in ((ItemBank2PL(b, a), 0.5), (ItemBank2PL(b, [a'; 0.1 0.2]), [0.5, -0.3]))
        for guesses in (nothing, 0.25f0, Float32[0.1, 0.2]), slips in (nothing, 0.05, [0.1, 0.15])
            bank = GuessAndSlipItemBank(inner; guesses, slips)
            @test bank.inner_bank === inner
            @test params_per_item(bank) == 2 + !isnothing(guesses) + !isnothing(slips)
            if guesses isa Real
                @test bank.guesses isa Fill
            end
            if slips isa Real
                @test bank.slips isa Fill
            end
            for i in eachindex(bank)
                g = isnothing(guesses) ? 0 : guesses isa Real ? guesses : guesses[i]
                s = isnothing(slips) ? 0 : slips isa Real ? slips : slips[i]
                params = item_params(bank, i)
                @test haskey(params, :guess) == !isnothing(guesses)
                @test haskey(params, :slip) == !isnothing(slips)
                @test get(params, :guess, 0) == g
                @test get(params, :slip, 0) == s
                ir = ItemResponse(bank, i)
                p = g + (1 - g - s) * resp(ItemResponse(inner, i), θ)
                @test resp_vec(ir, θ) ≈ [1 - p, p] rtol = 1e-6
                @test log_resp_vec(ir)(θ) ≈ log.([1 - p, p]) rtol = 1e-6
            end
        end
    end
    base = ItemBank2PL(b, a)
    @test item_params(GuessAndSlipItemBank(base), 1) == item_params(base, 1)
    @test params_per_item(GuessAndSlipItemBank(base; guesses = 0.0, slips = zeros(2))) == 4
    single = convert_parameter_type(Float32, base)
    plain = ItemResponse(single, 1)
    omitted = ItemResponse(GuessAndSlipItemBank(single), 1)
    @test log_resp(omitted, 0.2f0) === log_resp(plain, 0.2f0)
    @test log_resp_vec(omitted, 0.2f0) === log_resp_vec(plain, 0.2f0)
    @test log_resp_vec(omitted)(0.2f0) === log_resp_vec(plain)(0.2f0)
    @test_throws DimensionMismatch GuessAndSlipItemBank(base; guesses = [0.2])
    @test_throws DimensionMismatch GuessAndSlipItemBank(base; slips = zeros(3))
    @test_throws ArgumentError GuessAndSlipItemBank(GRMItemBank(Thresholds([0.0])); guesses = 0.1)
end

@testset "guess and slip storage" begin
    base = ItemBank2PL([0.0, -0.5], [1.5, 0.75])
    slips = [0.05, 0.1]
    bank = GuessAndSlipItemBank(base; guesses = 0.25f0, slips)
    @test eltype(bank.guesses) === eltype(bank.slips) === Float64
    @test bank.slips === slips
    @test !applicable(GuessAndSlipItemBank, 0.25f0, slips, base)
    copied = subset(bank, [2, 1])
    viewed = subset_view(bank, [2, 1])
    slips[2] = 0.2
    @test item_params(viewed, 1) == item_params(bank, 2)
    @test item_params(copied, 1).slip == 0.1
    @test viewed.guesses isa Fill
    @test reparameterize(SlopeIntercept, bank).guesses === bank.guesses
    replacement = reparameterize(SlopeIntercept, base)
    rebuilt = FittedItemBanks.ConstructionBase.setproperties(bank; inner_bank = replacement)
    @test rebuilt.inner_bank === replacement
    @test rebuilt.slips === bank.slips
    @test rebuilt.guesses === bank.guesses
    for select in (subset, subset_view)
        sub = select(GuessAndSlipItemBank(base; guesses = 0.2), [2])
        @test haskey(item_params(sub, 1), :guess)
        @test !haskey(item_params(sub, 1), :slip)
    end
end

@testset "4PL asymptotes" begin
    guesses, slips = [0.2], [0.1]
    for (name, bank, abilities) in (
            ("unidimensional", ItemBank4PL([0.0], [1.5], guesses, slips),
                (-1000.0, 0.0, 1000.0)),
            ("MIRT", ItemBank4PL([0.0], [1.5; 0.5;;], guesses, slips),
                ([-1000.0, -1000.0], [0.0, 0.0], [1000.0, 1000.0])))
        @testset "$name" begin
            ir = ItemResponse(bank, 1)
            for (θ, p) in zip(abilities, (0.2, 0.55, 0.9))
                @test resp(ir, θ) ≈ p
                @test resp_vec(ir, θ) ≈ [1 - p, p]
                @test log_resp_vec(ir, θ) ≈ [log1p(-p), log(p)]
            end
            @test params_per_item(bank) == 4
        end
    end

    mixed = ItemBank4PL([0.0], [1.5], Float32[0.25], [0.1])
    @test resp(ItemResponse(mixed, 1), 0.0) ≈ 0.575

    for a in ([1.5], [1.5;;], [1.5; 0.5;;])
        @test ItemBank3PL([0.0], a, 0.2).guesses isa Fill
        bank = ItemBank4PL([0.0], a, 0.2, [0.1])
        @test bank.inner_bank isa CdfItemBank
        @test item_params(bank, 1).guess == 0.2
        @test item_params(bank, 1).slip == 0.1
    end

    for (g, s) in ((0.2, 0.1), (0.2f0, 0.1f0), (big"0.2", big"0.1"), (0.2f0, 0.1))
        fixed = GuessAndSlipItemBank(ItemBank2PL([0.0], [1.5]); guesses = g, slips = s)
        @test eltype(fixed.guesses) === eltype(fixed.slips) === promote_type(typeof(g), typeof(s))
        @test resp(ItemResponse(fixed, 1), 0.0) ≈ (g + (1 - s)) / 2
    end
end

@testset "Guess/slip parameter conversion" begin
    inner = CdfItemBank(Logistic(); difficulties = [-0.5, 0.25], discriminations = [1.0, 1.5])
    guesses = [0.2, 0.15]
    slips = [0.1, 0.05]
    banks = (
        ("guess and slip", GuessAndSlipItemBank(inner; guesses, slips)),
        ("guess only", GuessAndSlipItemBank(inner; guesses)),
        ("slip only", GuessAndSlipItemBank(inner; slips)),
        ("fixed guess", GuessAndSlipItemBank(inner; guesses = 0.2)),
        ("fixed slip", GuessAndSlipItemBank(inner; slips = 0.1)),
    )

    for (name, bank) in banks, T in (Float32, Float64, BigFloat)
        @testset "$name to $T" begin
            converted = convert_parameter_type(T, bank)
            @test eltype(converted.guesses) === T
            @test eltype(converted.slips) === T
            @test converted.guesses == T.(bank.guesses)
            @test converted.slips == T.(bank.slips)
            @test eltype(converted.inner_bank.predictor.difficulties) === T
            @test eltype(converted.inner_bank.predictor.discriminations) === T
            @test converted.inner_bank.response_function.distribution isa Logistic{T}
            @test params_per_item(converted) == params_per_item(bank)

            atol = 8 * max(eps(Float64), eps(T))
            for idx in eachindex(bank)
                @test keys(item_params(converted, idx)) == keys(item_params(bank, idx))
                for ability in (-3.0, 0.0, 2.0), outcome in (false, true)
                    expected = resp(ItemResponse(bank, idx), outcome, ability)
                    actual = resp(ItemResponse(converted, idx), outcome, T(ability))
                    @test isapprox(actual, expected; atol, rtol = 0)
                end
            end
        end
    end
end

@testset "Typed guess/slip constructors" begin
    inner = CdfItemBank(Logistic(); difficulties = [0.0, 0.5], discriminations = [1.0, 1.5])
    for T in (Float32, BigFloat)
        guesses = T[0.2, 0.15]
        slips = T[0.1, 0.05]
        for (bank, expected_guesses, expected_slips) in (
            (GuessAndSlipItemBank(inner; guesses), guesses, zeros(T, 2)),
            (GuessAndSlipItemBank(inner; slips), zeros(T, 2), slips),
            (GuessAndSlipItemBank(inner; guesses = guesses[1]), fill(guesses[1], 2), zeros(T, 2)),
            (GuessAndSlipItemBank(inner; slips = slips[1]), zeros(T, 2), fill(slips[1], 2)),
        )
            @test eltype(bank.guesses) === T
            @test eltype(bank.slips) === T
            @test bank.guesses == expected_guesses
            @test bank.slips == expected_slips
        end
    end
end
