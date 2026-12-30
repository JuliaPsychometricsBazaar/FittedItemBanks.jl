"""
    model_description(bank; format = :long)

Describe an item bank. Choose `:long` for a human-readable description,
`:short` for a compact label or `:slug` for a lowercase model identifier.
"""
function model_description(bank::AbstractItemBank; format = :long)
    format isa Symbol && format in (:long, :short, :slug) ||
        throw(ArgumentError("expected format to be :long, :short or :slug"))
    label = _model_label(bank)
    source, _ = _metadata_sources(bank)
    if applicable(DomainType, source) && DomainType(source) isa VectorContinuousDomain &&
            applicable(domdims, source)
        n = domdims(source)
        dims = spelled_out(n; lang = :en)
        label = _label("$(label.short) MIRT $(n)D",
            "$(label.long) ($dims-dimensional vector ability)", "$(label.slug)_mirt_$(n)d")
    end
    getproperty(label, format)
end

# Check optional metadata at the point where it is defined. A forwarding
# method on a wrapper can exist even when a custom component lacks a trait.
_metadata_sources(bank) = (bank, bank)
_metadata_sources(bank::Union{GuessAndSlipItemBank, LogItemBank}) = _metadata_sources(bank.inner_bank)
_metadata_sources(bank::ResponseItemBank) = (_input_predictor(bank.predictor), bank.response_function)
_input_predictor(p) = p
_input_predictor(p::ComposedPredictor) = _input_predictor(p.inner)

_slug(s) = strip(replace(lowercase(s), r"[^\p{L}\p{N}]+" => "_"), '_')
_label(short, long, slug = _slug(short)) = (; short, long, slug = String(slug))

# Use the actual link, including the distinction between a normal ogive and
# the logistic approximation to it. Never infer a model from fitted slopes.
_normal_scaled(::Any) = false
function _normal_scaled(dist::Logistic)
    location, scale = params(dist)
    iszero(location) && scale == oftype(scale, last(params(normal_scaled_logistic)))
end

function _link_label(dist)
    dist == std_logistic && return _label("Logistic", "standard logistic")
    _normal_scaled(dist) && return _label("Normal-scaled logistic", "normal-scaled logistic")
    dist == Normal() && return _label("Probit", "standard normal")
    component_description(dist)
end

_parameterisation(::DifficultyDiscrimination) = "difficulty-discrimination"
_parameterisation(::SlopeIntercept) = "slope-intercept"

function _asymptote_text(guess, slip)
    guess && slip && return "guessing and slipping"
    guess && return "guessing"
    slip && return "slipping"
    ""
end

function _with_asymptotes(label, guess, slip)
    !guess && !slip && return label
    suffix = _asymptote_text(guess, slip)
    short = label.short * (guess ? " + guessing" : "") * (slip ? " + slipping" : "")
    _label(short, "$(label.long) with $suffix",
        label.slug * (guess ? "_guessing" : "") * (slip ? "_slipping" : ""))
end

function _model_label(bank::LinearCdfItemBank, guess = false, slip = false)
    dist = bank.response_function.distribution
    variant = _parameterisation(bank.predictor)
    if dist == std_logistic
        short = guess ? (slip ? "4PL" : "3PL") : (slip ? "3PLu" : "2PL")
        number = uppercasefirst(spelled_out(2 + guess + slip; lang = :en))
        suffix = guess || slip ? " with $(_asymptote_text(guess, slip))" : ""
        return _label(short, "$number-parameter logistic model$suffix, $variant parameterisation")
    end
    link = _link_label(dist)
    short, slug = if dist == Normal()
        ("2PNO", "2pno")
    elseif _normal_scaled(dist)
        ("2PLN", "2pln")
    else
        ("Linear $(link.short)", "linear_$(link.slug)")
    end
    label = _label(short, "Two-parameter model with $(link.long) CDF, $variant parameterisation", slug)
    _with_asymptotes(label, guess, slip)
end

"""
    component_description(x)

Return a named tuple of strings with fields `short`, `long` and `slug`.
Specialize this function for a custom bank, distribution, response function
or smoother. The default uses the unparameterized type name.
"""
function component_description(x)
    name = string(nameof(typeof(x)))
    _label(name, name)
end

"""
    predictor_description(p)

Describe a predictor using the same fields as [`component_description`](@ref).
Overload this for a custom score transformation to label it wherever it occurs
in a composed predictor.
"""
predictor_description(p) = component_description(p)
predictor_description(::LinearProjection) = _label("Linear", "linear projection")
predictor_description(::MonotonicPolynomial) = _label("Monopoly", "monotonic polynomial")
predictor_description(::BSplinePredictor) = _label("B-spline", "B-spline")
predictor_description(::Thresholds) = _label("Thresholds", "thresholds")
predictor_description(::CumulativeScores) = _label("Cumulative scores", "cumulative scores")
predictor_description(::NominalScores) = _label("Nominal scores", "nominal scores")
predictor_description(p::LinearPredictor) = _label("Linear", "linear score ($(_parameterisation(p)))")

function predictor_description(p::ComposedPredictor)
    outer, inner = predictor_description(p.outer), predictor_description(p.inner)
    long = "$(outer.long) applied to $(inner.long)"
    # A final projection onto a scalar is implicit in a compact model name.
    p.inner isa LinearProjection && return _label(outer.short, long, outer.slug)
    _label("$(outer.short) ∘ $(inner.short)", long, "$(outer.slug)_of_$(inner.slug)")
end

function component_description(r::BinaryCdf)
    link = _link_label(r.distribution)
    _label(link.short, "$(link.long) CDF", link.slug)
end
function component_description(r::CumulativeCdf)
    link = _link_label(r.distribution)
    _label("Cumulative $(link.short)", "cumulative $(link.long) CDF", "cumulative_$(link.slug)")
end
component_description(::Softmax) = _label("Softmax", "softmax")

_model_label(bank::AbstractItemBank) = component_description(bank)

function _model_label(bank::ResponseItemBank)
    response = component_description(bank.response_function)
    score = predictor_description(bank.predictor)
    _label("$(score.short) $(response.short)", "$(uppercasefirst(response.long)) applied to $(score.long)",
        "$(score.slug)_$(response.slug)")
end

# The category transformation itself is already named by the model.
# Retain any score transformation that precedes it.
_category_label(model, ::Union{Thresholds, NominalScores}) = model
function _category_label(model, p::ComposedPredictor)
    score = predictor_description(p.inner)
    long = "$(model.long) using $(score.long)"
    p.inner isa LinearProjection && return _label(model.short, long, model.slug)
    _label("$(score.short) $(model.short)", long, "$(score.slug)_$(model.slug)")
end

function _model_label(bank::GradedBank)
    dist = bank.response_function.distribution
    link = _link_label(dist)
    model = dist == std_logistic ? _label("GRM", "Graded response model with standard logistic CDF") :
        _label("$(link.short) GRM", "Graded response model with $(link.long) CDF", "$(link.slug)_grm")
    _category_label(model, bank.predictor)
end

_model_label(bank::PartialCreditBank) =
    _category_label(_label("GPCM", "Generalized partial credit model"), bank.predictor.inner)
_model_label(bank::NominalScoreBank) =
    _category_label(_label("Nominal", "Nominal response model"), bank.predictor)

# Logarithmic storage preserves the underlying model name.
_model_label(bank::LogItemBank) = _model_label(bank.inner_bank)
_model_label(bank::LogItemBank, guess, slip) = _model_label(bank.inner_bank, guess, slip)
_model_label(bank::AbstractItemBank, guess, slip) =
    _with_asymptotes(_model_label(bank), guess, slip)

function _model_label(bank::GuessAndSlipItemBank)
    omitted = _omitted_asymptotes(bank)
    _model_label(bank.inner_bank, !omitted.guesses, !omitted.slips)
end

_model_label(::DichotomousPointsItemBank) =
    _label("Sampled binary", "Binary response probabilities sampled on a shared grid")
_model_label(::MultiGridDichotomousPointsItemBank) =
    _label("Multi-grid sampled binary", "Binary response probabilities sampled on per-item grids")
_model_label(bank::DichotomousPointsWithLogsItemBank) = _model_label(bank.inner_bank)

component_description(::NearestNeighborSmoother) = _label("Nearest-neighbor", "nearest-neighbor")
component_description(::typeof(gauss_kern)) = _label("Gaussian", "Gaussian")
component_description(::typeof(uni_kern)) = _label("Uniform", "uniform")
component_description(::typeof(quad_kern)) = _label("Quadratic", "quadratic")
function component_description(s::KernelSmoother)
    kernel = component_description(s.kernel)
    _label("$(kernel.short) kernel", "$(kernel.long) kernel", "$(kernel.slug)_kernel")
end

function _model_label(bank::DichotomousSmoothedItemBank)
    smoother = component_description(bank.smoother)
    _label("$(smoother.short) binary", "Binary response model with $(smoother.long) smoothing",
        "$(smoother.slug)_binary")
end

_domain_name(::OneDimContinuousDomain) = "Scalar continuous"
_domain_name(::VectorContinuousDomain) = "Vector continuous"
_domain_name(::DiscreteIndexableDomain) = "Discrete, indexable"
_domain_name(::DiscreteIterableDomain) = "Discrete, iterable"
_domain_name(domain) = string(nameof(typeof(domain)))

_response_name(::BooleanResponse) = "Boolean/dichotomous"
_response_name(::MultinomialResponse) = "Multinomial"
_response_name(response) = string(nameof(typeof(response)))

# Return the indentation for the input to this transformation. This also
# handles compositions whose outer predictor is itself a composition.
function _print_predictor(io, p)
    println(io, uppercasefirst(predictor_description(p).long))
    indent(io, 2)
end
function _print_predictor(io, p::ComposedPredictor)
    _print_predictor(_print_predictor(io, p.outer), p.inner)
end

_print_components(io, bank) = nothing
function _print_components(io, bank::ResponseItemBank)
    println(io, "Response function: ", uppercasefirst(component_description(bank.response_function).long))
    println(io, "Predictor:")
    _print_predictor(indent(io, 2), bank.predictor)
end

function _print_components(io, bank::GuessAndSlipItemBank)
    omitted = _omitted_asymptotes(bank)
    omitted.guesses || println(io, "Guessing: ", bank.guesses isa Fill ? "shared" : "per item")
    omitted.slips || println(io, "Slipping: ", bank.slips isa Fill ? "shared" : "per item")
    _print_components(io, bank.inner_bank)
end

function _print_components(io, bank::LogItemBank)
    println(io, "Probability representation: logarithmic")
    _print_components(io, bank.inner_bank)
end

function _print_components(io, bank::DichotomousPointsWithLogsItemBank)
    println(io, "Cached log probabilities: yes")
end

function _print_components(io, bank::DichotomousSmoothedItemBank)
    println(io, "Grid: ", _model_label(bank.inner_bank).long)
    println(io, "Smoother: ", component_description(bank.smoother).short)
    _print_components(io, bank.inner_bank)
end

function power_summary(io::IO, bank::AbstractItemBank; kwargs...)
    println(io, model_description(bank))
    details = indent(io, 2)
    source, response_source = _metadata_sources(bank)
    n = applicable(length, source) ? length(source) : nothing
    isnothing(n) || println(details, "Number of items: ", n)
    if applicable(DomainType, source)
        domain = DomainType(source)
        println(details, "Domain type: ", _domain_name(domain))
        if domain isa VectorContinuousDomain && applicable(domdims, source)
            println(details, "Domain dimensions: ", domdims(source))
        end
    end
    if applicable(ResponseType, response_source)
        response = ResponseType(response_source)
        println(details, "Response type: ", _response_name(response))
        if response isa MultinomialResponse && !isnothing(n) && n > 0 &&
                applicable(num_response_categories, ItemResponse(bank, 1))
            lo, hi = extrema(i -> num_response_categories(ItemResponse(bank, i)), eachindex(bank))
            println(details, "Number of response categories: ", lo == hi ? string(lo) : "$(lo)–$(hi)")
        end
    end
    _print_components(details, bank)
    nothing
end
