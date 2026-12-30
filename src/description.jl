"""
    model_description(bank; format = :long)

Describe an item bank. Choose `:long` for a human-readable description,
`:short` for a compact label or `:slug` for a lowercase model identifier.
"""
function model_description(bank::AbstractItemBank; format = :long)
    format in (:long, :short, :slug) ||
        throw(ArgumentError("expected format to be :long, :short or :slug"))
    _model_description(bank; level = format)
end

function power_summary(io::IO, obj::AbstractItemBank; kwargs...)
    if applicable(_model_description, obj)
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

function transfer_function_description(distribution::Distribution)
    if distribution == std_logistic
        return "standard logistic transfer function"
    elseif distribution == normal_scaled_logistic
        return "normal scaled logistic transfer function"
    else
        return "transfer function based on " * power_summary(distribution)
    end
end

function _short_model_name(ppi, distribution)
    result = "$(ppi)p"
    if distribution == std_logistic
        result *= "l"
    elseif distribution == normal_scaled_logistic
        result *= "ln"
    end
    return result
end

variant_description(::DifficultyDiscrimination) = "classical parameterization"
variant_description(::SlopeIntercept) = "slope-intercept parameterization"

function _model_description(bank::LinearCdfItemBank; level = :long, ppi = 2)
    scalar = DomainType(bank) isa OneDimContinuousDomain
    if level != :long
        model = _short_model_name(ppi, bank.response_function.distribution)
        parts = scalar ? (model,) : (model, "mirt", "$(domdims(bank))d")
        return level == :short ? uppercase(join(parts, " ")) : join(parts, "_")
    end
    params = uppercasefirst(spelled_out(ppi; lang = :en))
    domain = scalar ? "unidimensional" : "$(domdims(bank))-dimensional"
    variant = variant_description(bank.predictor)
    tf_desc = transfer_function_description(bank.response_function.distribution)
    return "$params parameter $domain item bank, $variant, with $tf_desc"
end

_category_model(::GradedBank) = ("GRM", "Graded response model")
_category_model(::PartialCreditBank) = ("GPCM", "Generalized partial credit model")
_category_model(::NominalScoreBank) = ("Nominal", "Nominal response model")

function _model_description(bank::ProjectedCategoryBank; level = :long)
    name, description = _category_model(bank)
    scalar = DomainType(bank) isa OneDimContinuousDomain
    if level == :long
        return scalar ? description : "$description with a $(domdims(bank))-dimensional latent trait"
    end
    short = scalar ? name : "$name MIRT $(domdims(bank))D"
    level == :short ? short : lowercase(replace(short, ' ' => '_'))
end
