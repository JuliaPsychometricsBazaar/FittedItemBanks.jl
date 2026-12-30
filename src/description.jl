"""
    model_description(bank; format = :long)

Describe an item bank. Choose `:long` for a human-readable description,
`:short` for a compact label or `:slug` for a lowercase model identifier.
"""
function model_description(bank::AbstractItemBank; format = :long)
    format in (:long, :short, :slug) ||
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
    name = string(nameof(typeof(dist)))
    _label(name, name)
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

function _model_label(bank::GradedBank)
    dist = bank.response_function.distribution
    link = _link_label(dist)
    short = dist == std_logistic ? "GRM" : "$(link.short) GRM"
    _label(short, "Graded response model with $(link.long) CDF")
end

_model_label(::PartialCreditBank) = _label("GPCM", "Generalized partial credit model")
_model_label(::NominalScoreBank) = _label("Nominal", "Nominal response model")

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
