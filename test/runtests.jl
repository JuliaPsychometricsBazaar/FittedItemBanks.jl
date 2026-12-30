using Test

@testset "aqua" begin
    include("./aqua.jl")
end

@testset "jet" begin
    include("./jet.jl")
end

@testset "structs" begin
    using CheckConcreteStructs
    using FittedItemBanks: FittedItemBanks
    @test all_concrete(FittedItemBanks)
end

@testset "CDF predictors" begin
    include("./predictors.jl")
    include("./nonlinear_predictors.jl")
    include("./composed_predictors.jl")
end

@testset "model descriptions" begin
    include("./descriptions.jl")
end

@testset "basic" begin
    include("./dummy_predictors.jl")
    include("./basic.jl")
end

@testset "dummy simulation" begin
    include("./dummy_simulation.jl")
end

@testset "categorical response functions" begin
    include("./categorical.jl")
end

@testset "nominal probabilities" begin
    include("./nominal.jl")
end

@testset "item domains" begin
    include("./domains.jl")
end

@testset "Gaussian smoothing" begin
    include("./gaussian_smoothing.jl")
end

@testset "invariants" begin
    include("./invariants.jl")
end

@testset "LogItemBank" begin
    include("./logitembank.jl")
end

@testset "DichotomousPointsWithLogsItemBank" begin
    include("./points_with_logs_itembank.jl")
end

@testset "stable ordinary response pairs" begin
    include("./response_pairs.jl")
end

@testset "guess/slip item banks" begin
    include("./guess_slip_items.jl")
end

@testset "log_response_pairs" begin
    include("./log_response_pairs.jl")
end

@testset "item information" begin
    include("./information.jl")
end
