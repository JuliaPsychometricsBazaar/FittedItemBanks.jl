"""
    model_description(bank; format = :long)

Describe an item bank. Choose `:long` for a human-readable description,
`:short` for a compact label or `:slug` for a lowercase model identifier.
"""
function model_description(bank::AbstractItemBank; format = :long)
    format isa Symbol && format in (:long, :short, :slug) ||
        throw(ArgumentError("expected format to be :long, :short or :slug"))
    label = _model_label(bank)
    if applicable(DomainType, bank) && DomainType(bank) isa VectorContinuousDomain
        n = domdims(bank)
        dims = spelled_out(n; lang = :en)
        label = _label("$(label.short) MIRT $(n)D",
            "$(label.long) ($dims-dimensional vector ability)", "$(label.slug)_mirt_$(n)d")
    end
    getproperty(label, format)
end

_slug(s) = strip(replace(lowercase(s), r"[^\p{L}\p{N}]+" => "_"), '_')
_label(short, long, slug = _slug(short)) = (; short, long, slug = String(slug))

# Use the actual link, including the distinction between a normal ogive and
# the logistic approximation to it. Never infer a model from fitted slopes.
function _link_label(dist)
    dist == std_logistic && return _label("Logistic", "standard logistic")
    dist == normal_scaled_logistic && return _label("Normal-scaled logistic", "normal-scaled logistic")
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
    short = dist == Normal() ? "2PNO" : dist == normal_scaled_logistic ? "2PLN" : "Linear $(link.short)"
    label = _label(short, "Two-parameter model with $(link.long) CDF, $variant parameterisation")
    _with_asymptotes(label, guess, slip)
end

function _model_label(bank::GuessAndSlipItemBank{<:LinearCdfItemBank})
    omitted = _omitted_asymptotes(bank)
    _model_label(bank.inner_bank, !omitted.guesses, !omitted.slips)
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

function power_summary(io::IO, obj::AbstractItemBank; kwargs...)
    if applicable(_model_label, obj)
        println(io, model_description(obj))
        indent_io = indent(io, 2)
        nitems = length(obj)
        println(indent_io, "Number of items: $nitems")
        dt = DomainType(obj)
        if dt isa OneDimContinuousDomain
            domtype = "One-dimensional continuous"
        elseif dt isa VectorContinuousDomain
            domtype = "Multi-dimensional continuous"
        elseif dt isa DiscreteIndexableDomain
            domtype = "Discrete, indexable"
        elseif dt isa DiscreteIterableDomain
            domtype = "Discrete, iterable"
        else
            domtype = "Unknown domain type"
        end
        println(indent_io, "Domain type: $domtype")
        if dt isa VectorContinuousDomain
            ndims_desc = domdims(obj)
            println(indent_io, "Domain dimensions: $ndims_desc")
        end
        rt = ResponseType(obj)
        if rt isa BooleanResponse
            restype = "Boolean/dichotomous"
        elseif rt isa MultinomialResponse
            restype = "Multinomial"
        else
            restype = "Unknown response type"
        end
        println(indent_io, "Response type: $restype")
        if rt isa MultinomialResponse && nitems > 0
            lo, hi = extrema(i -> num_response_categories(ItemResponse(obj, i)), eachindex(obj))
            nresp = lo == hi ? string(lo) : "$(lo)–$hi"
            println(indent_io, "Number of response categories: $nresp")
        end
    else
        # Fallback to show(...)
        invoke(show, Tuple{IO, MIME"text/plain", Any}, io, MIME("text/plain"), obj)
    end
end
