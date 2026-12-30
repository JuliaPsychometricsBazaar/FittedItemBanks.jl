using FittedItemBanks
using Documenter
using Documenter.Remotes: GitHub

format = Documenter.HTML(
    prettyurls=get(ENV, "CI", "false") == "true",
    canonical="https://JuliaPsychometricsBazaar.github.io/FittedItemBanks.jl",
)

makedocs(;
    modules=[FittedItemBanks],
    authors="Frankie Robertson",
    repo = GitHub("JuliaPsychometricsBazaar", "FittedItemBanks.jl"),
    sitename="FittedItemBanks.jl",
    format=format,
    checkdocs=:public,
    pages=[
        "Home" => "index.md",
        "Generating dummy data" => "dummy_data.md",
        "Model descriptions" => "descriptions.md",
        "Reference" => ["interface.md", "parametric.md", "non_parametric.md"]
    ],
)

deploydocs(;
    repo="github.com/JuliaPsychometricsBazaar/FittedItemBanks.jl",
    devbranch="main",
)
