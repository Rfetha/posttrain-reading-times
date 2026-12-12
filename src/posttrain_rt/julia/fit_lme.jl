#!/usr/bin/env julia
"""Stateless Julia MixedModels.jl Arrow IPC batch worker for Wave 2 LME/GLMM CV."""

using Arrow
using DataFrames
using Distributions
using GLM
using JSON3
using MixedModels
using Statistics
using StatsModels

const OK_STATUSES = (:SUCCESS, :FTOL_REACHED, :XTOL_REACHED, :STOPVAL_REACHED)
const PROJECT_ROOT = normpath(joinpath(@__DIR__, "..", "..", ".."))
const UNIX_HOME_RE = r"/(?:home|Users)/[^\s'\":;,)\]>]+"
const WIN_USER_RE = r"(?:[A-Za-z]:|/mnt/[A-Za-z])(?:\\|/)Users(?:\\|/)[^\s'\":;,)\]>]+"


function parse_cli_args(args::Vector{String})
    data_path = ""
    jobs_path = ""
    out_dir = ""
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag == "--data" && i < length(args)
            data_path = args[i + 1]
            i += 2
        elseif flag == "--jobs" && i < length(args)
            jobs_path = args[i + 1]
            i += 2
        elseif flag == "--out-dir" && i < length(args)
            out_dir = args[i + 1]
            i += 2
        else
            error("Unknown or incomplete CLI argument: $(flag)")
        end
    end
    if isempty(data_path) || isempty(jobs_path) || isempty(out_dir)
        error("Usage: fit_lme.jl --data <frame.arrow> --jobs <jobs.json> --out-dir <out_dir>")
    end
    return data_path, jobs_path, out_dir
end


function sanitize_error_text(text::AbstractString)::String
    isempty(text) && return ""
    out = String(text)

    root_candidates = unique([rstrip(PROJECT_ROOT, ['/', '\\']), rstrip(realpath_safe(PROJECT_ROOT), ['/', '\\'])])
    sort!(root_candidates; by=length, rev=true)
    for root_str in root_candidates
        isempty(root_str) && continue
        pat = Regex(escape_regex(root_str) * "(?:[/\\\\]+([^\\s'\":;,\\)\\]>]*)|(?=\$|[\\s'\":;,\\)\\]>]))")
        parts = IOBuffer()
        last_idx = 1
        for m in eachmatch(pat, out)
            if m.offset > last_idx
                print(parts, SubString(out, last_idx, prevind(out, m.offset)))
            end
            rel = m.captures[1]
            if rel !== nothing && !isempty(rel)
                print(parts, replace(rel, "\\" => "/"))
            else
                print(parts, "<project_root>")
            end
            last_idx = m.offset + ncodeunits(m.match)
        end
        if last_idx <= ncodeunits(out)
            print(parts, SubString(out, last_idx))
        end
        out = String(take!(parts))
    end

    home_str = rstrip(homedir(), ['/', '\\'])
    if !isempty(home_str) && home_str != "/"
        home_pat = Regex(escape_regex(home_str) * "(?:[/\\\\][^\\s'\":;,\\)\\]>]*)?")
        out = replace(out, home_pat => "<path>")
    end
    out = replace(out, UNIX_HOME_RE => "<path>")
    out = replace(out, WIN_USER_RE => "<path>")
    if length(out) > 1000
        out = first(out, 1000) * "..."
    end
    return out
end


function realpath_safe(p::AbstractString)::String
    try
        return realpath(p)
    catch
        return String(p)
    end
end


function escape_regex(s::AbstractString)::String
    return replace(String(s), r"([.^$|()\[\]{}*+?\\])" => s"\\\1")
end


@inline function safe_json_num(x::Real)
    v = Float64(x)
    return isfinite(v) ? v : nothing
end


@inline function logistic_stable(eta::Float64)::Float64
    if eta >= 0.0
        return 1.0 / (1.0 + exp(-eta))
    else
        e = exp(eta)
        return e / (1.0 + e)
    end
end


function strip_quad_base(col::AbstractString)::String
    s = chopsuffix(col, "_sq")
    return String(chopprefix(s, "z_"))
end


function parse_random_spec(spec::AbstractString)
    clauses = Tuple{Vector{String}, String, Bool}[]
    for m in eachmatch(r"\(([^()]+)\)", spec)
        inner = strip(m.captures[1])
        is_zc = occursin("||", inner)
        parts = is_zc ? split(inner, "||") : split(inner, "|")
        if length(parts) != 2
            throw(ArgumentError("Invalid random-effects clause in random_spec: ($inner)"))
        end
        lhs_tokens = [String(strip(tok)) for tok in split(parts[1], "+") if !isempty(strip(tok))]
        isempty(lhs_tokens) && throw(ArgumentError("Empty random-effects LHS in ($inner)"))
        grp_name = String(strip(parts[2]))
        isempty(grp_name) && throw(ArgumentError("Empty random-effects grouping variable in ($inner)"))
        push!(clauses, (lhs_tokens, grp_name, is_zc))
    end
    isempty(clauses) && throw(ArgumentError("Invalid random_spec with no ( ... | ... ) clauses: $spec"))
    return clauses
end


function resolve_raw_col(tok::AbstractString, available_cols::Set{String})::String
    if tok in available_cols
        return String(tok)
    elseif startswith(tok, "z_")
        base = String(chopprefix(tok, "z_"))
        if base in available_cols
            return base
        end
    end
    throw(ArgumentError("Missing required column '$tok' in frame.arrow"))
end


function standardize_pair!(
    train_df::DataFrame,
    test_df::DataFrame,
    raw_col::String,
)::Symbol
    sym = Symbol(raw_col)
    z_sym = Symbol("z_" * raw_col)
    tr_v = Float64.(train_df[!, sym])
    te_v = Float64.(test_df[!, sym])
    if !all(isfinite, tr_v) || !all(isfinite, te_v)
        throw(ArgumentError("Non-finite values in standardize column '$raw_col'"))
    end
    mu = mean(tr_v)
    sd = std(tr_v; corrected=false)
    if !isfinite(sd) || sd <= 0.0
        sd = 1.0
    end
    train_df[!, z_sym] = (tr_v .- mu) ./ sd
    test_df[!, z_sym] = (te_v .- mu) ./ sd
    return z_sym
end


function build_formula_and_frames(df::DataFrame, job::Dict{String, Any})
    available_cols = Set{String}(names(df))
    fold_col = String(job["fold_col"])
    test_fold = Int(job["test_fold"])
    family = String(job["family"])
    cv_type = String(job["cv_type"])

    for req in ("row_uid", "subject_id", "group_id", "y", fold_col)
        req in available_cols || throw(ArgumentError("Missing required frame column '$req'"))
    end
    family in ("gaussian", "binomial") || throw(ArgumentError("Unsupported family '$family'"))
    cv_type in ("group", "subject") || throw(ArgumentError("Unsupported cv_type '$cv_type'"))

    fixed_cols = [String(c) for c in get(job, "fixed_cols", String[])]
    quad_cols = [String(c) for c in get(job, "quad_cols", String[])]
    std_cols = [String(c) for c in get(job, "standardize_cols", String[])]
    random_spec = String(job["random_spec"])
    re_clauses = parse_random_spec(random_spec)

    needed_raw = Set{String}(["row_uid", "subject_id", "group_id", "y"])
    for c in std_cols
        c in available_cols || throw(ArgumentError("Missing standardize_col '$c' in frame.arrow"))
        push!(needed_raw, c)
    end
    for c in fixed_cols
        if endswith(c, "_sq") && !(c in available_cols)
            base = strip_quad_base(c)
            push!(needed_raw, resolve_raw_col(base, available_cols))
        else
            push!(needed_raw, resolve_raw_col(c, available_cols))
        end
    end
    for q in quad_cols
        base = strip_quad_base(q)
        push!(needed_raw, resolve_raw_col(base, available_cols))
    end
    for (lhs_tokens, grp_name, _) in re_clauses
        grp_name in available_cols || throw(ArgumentError("Missing grouping column '$grp_name' in frame.arrow"))
        push!(needed_raw, grp_name)
        for tok in lhs_tokens
            (tok == "1" || tok == "0") && continue
            push!(needed_raw, resolve_raw_col(tok, available_cols))
        end
    end

    fold_vals = df[!, Symbol(fold_col)]
    train_mask = [(!ismissing(v) && Int(v) == test_fold) ? false : !ismissing(v) for v in fold_vals]
    test_mask = [(!ismissing(v) && Int(v) == test_fold) for v in fold_vals]

    needed_syms = [Symbol(c) for c in sort!(collect(needed_raw))]
    train_df = df[train_mask, needed_syms]
    test_df = df[test_mask, needed_syms]
    (nrow(train_df) > 0 && nrow(test_df) > 0) || throw(
        ArgumentError("Empty train ($(nrow(train_df))) or test ($(nrow(test_df))) fold for test_fold=$test_fold")
    )

    disallowmissing!(train_df)
    disallowmissing!(test_df)

    train_df[!, :row_uid] = Int64.(train_df[!, :row_uid])
    test_df[!, :row_uid] = Int64.(test_df[!, :row_uid])
    train_df[!, :subject_id] = String.(train_df[!, :subject_id])
    test_df[!, :subject_id] = String.(test_df[!, :subject_id])
    train_df[!, :group_id] = String.(train_df[!, :group_id])
    test_df[!, :group_id] = String.(test_df[!, :group_id])
    train_df[!, :y] = Float64.(train_df[!, :y])
    test_df[!, :y] = Float64.(test_df[!, :y])

    if !all(isfinite, train_df[!, :y]) || !all(isfinite, test_df[!, :y])
        throw(ArgumentError("Target column 'y' contains non-finite values"))
    end
    if family == "binomial"
        if !all(v -> v == 0.0 || v == 1.0, train_df[!, :y]) || !all(v -> v == 0.0 || v == 1.0, test_df[!, :y])
            throw(ArgumentError("Binomial family requires target 'y' values in {0, 1}"))
        end
    end

    col_map = Dict{String, Symbol}()
    for c in std_cols
        z_sym = standardize_pair!(train_df, test_df, c)
        col_map[c] = z_sym
        col_map["z_" * c] = z_sym
    end

    for q in quad_cols
        base = strip_quad_base(q)
        if !haskey(col_map, base)
            z_sym = standardize_pair!(train_df, test_df, base)
            col_map[base] = z_sym
            col_map["z_" * base] = z_sym
        end
        z_sym = col_map[base]
        z_sq_sym = Symbol("z_" * base * "_sq")
        train_df[!, z_sq_sym] = train_df[!, z_sym] .^ 2
        test_df[!, z_sq_sym] = test_df[!, z_sym] .^ 2
        col_map[String(z_sq_sym)] = z_sq_sym
        col_map[base * "_sq"] = z_sq_sym
    end

    fe_syms = Symbol[]
    seen_fe = Set{Symbol}()
    for c in fixed_cols
        if haskey(col_map, c)
            sym = col_map[c]
        else
            sym = Symbol(c)
            if eltype(train_df[!, sym]) <: Real
                tr_v = Float64.(train_df[!, sym])
                te_v = Float64.(test_df[!, sym])
                if !all(isfinite, tr_v) || !all(isfinite, te_v)
                    throw(ArgumentError("Non-finite values in predictor '$c'"))
                end
                train_df[!, sym] = tr_v
                test_df[!, sym] = te_v
            end
            col_map[c] = sym
        end
        if !(sym in seen_fe)
            push!(fe_syms, sym)
            push!(seen_fe, sym)
        end
    end
    for q in quad_cols
        base = strip_quad_base(q)
        z_sq_sym = Symbol("z_" * base * "_sq")
        if !(z_sq_sym in seen_fe)
            push!(fe_syms, z_sq_sym)
            push!(seen_fe, z_sq_sym)
        end
    end

    fe_terms = Any[term(1); [term(s) for s in fe_syms]]
    re_terms = Any[]
    for (lhs_tokens, grp_name, is_zc) in re_clauses
        grp_sym = Symbol(grp_name)
        train_df[!, grp_sym] = String.(train_df[!, grp_sym])
        test_df[!, grp_sym] = String.(test_df[!, grp_sym])
        lhs_parts = Any[]
        for tok in lhs_tokens
            if tok == "1"
                push!(lhs_parts, term(1))
            elseif tok == "0"
                push!(lhs_parts, term(0))
            else
                s = haskey(col_map, tok) ? col_map[tok] : Symbol(tok)
                if !hasproperty(train_df, s)
                    throw(ArgumentError("Random-effects slope '$tok' could not be resolved"))
                end
                tr_v = Float64.(train_df[!, s])
                te_v = Float64.(test_df[!, s])
                if !all(isfinite, tr_v) || !all(isfinite, te_v)
                    throw(ArgumentError("Non-finite values in random slope '$tok'"))
                end
                train_df[!, s] = tr_v
                test_df[!, s] = te_v
                push!(lhs_parts, term(s))
            end
        end
        re_lhs = length(lhs_parts) == 1 ? lhs_parts[1] : tuple(lhs_parts...)
        re_t = is_zc ? zerocorr(re_lhs, term(grp_sym)) : (re_lhs | term(grp_sym))
        push!(re_terms, re_t)
    end

    rhs_term = tuple(fe_terms..., re_terms...)
    formula = term(:y) ~ rhs_term
    return formula, train_df, test_df
end


function compute_ranef_contrib(model, test_df::DataFrame, unseen_sym::Symbol)::Vector{Float64}
    n_test = nrow(test_df)
    re_contrib = zeros(Float64, n_test)
    rt = raneftables(model)
    for grp_sym in keys(rt)
        grp_sym == unseen_sym && continue
        tbl = rt[grp_sym]
        lvl_col = getproperty(tbl, grp_sym)
        lvl_map = Dict{String, Int}()
        sizehint!(lvl_map, length(lvl_col))
        for idx in eachindex(lvl_col)
            lvl_map[string(lvl_col[idx])] = idx
        end

        test_lvls = test_df[!, grp_sym]
        pnames = propertynames(tbl)
        for pname in pnames
            pname == grp_sym && continue
            vals = getproperty(tbl, pname)
            if pname == Symbol("(Intercept)")
                for i in 1:n_test
                    r_idx = get(lvl_map, string(test_lvls[i]), 0)
                    if r_idx > 0
                        re_contrib[i] += Float64(vals[r_idx])
                    end
                end
            else
                slope_vals = Float64.(test_df[!, pname])
                for i in 1:n_test
                    r_idx = get(lvl_map, string(test_lvls[i]), 0)
                    if r_idx > 0
                        re_contrib[i] += Float64(vals[r_idx]) * slope_vals[i]
                    end
                end
            end
        end
    end
    return re_contrib
end


function extract_unseen_sigma(model, unseen_sym::Symbol)::Float64
    sigmas = model.σs
    if haskey(sigmas, unseen_sym)
        grp_tuple = sigmas[unseen_sym]
        intercept_sym = Symbol("(Intercept)")
        if haskey(grp_tuple, intercept_sym)
            v = Float64(grp_tuple[intercept_sym])
            return isfinite(v) ? v : 0.0
        end
    end
    return 0.0
end


function extract_variance_components(model, sigma_resid::Float64)::Dict{String, Any}
    vc = Dict{String, Any}()
    if isfinite(sigma_resid)
        vc["resid"] = safe_json_num(sigma_resid)
        vc["resid_var"] = safe_json_num(sigma_resid^2)
    end
    sigmas = model.σs
    for grp_sym in keys(sigmas)
        grp_tuple = sigmas[grp_sym]
        for term_sym in keys(grp_tuple)
            sd = Float64(grp_tuple[term_sym])
            vc["$(grp_sym)_$(term_sym)_sd"] = safe_json_num(sd)
            vc["$(grp_sym)_$(term_sym)_var"] = safe_json_num(sd^2)
        end
    end
    return vc
end


function extract_fixed_effects(model)::Dict{String, Any}
    fe = Dict{String, Any}()
    names_vec = coefnames(model.formula.rhs[1])
    vals = Float64.(fixef(model))
    for (name, val) in zip(names_vec, vals)
        fe[String(name)] = safe_json_num(val)
    end
    return fe
end


function run_single_job(df::DataFrame, job::Dict{String, Any})
    t0 = time_ns()
    job_id = String(job["job_id"])
    model_code = String(get(job, "model_code", ""))
    cv_type = String(get(job, "cv_type", "group"))
    test_fold = Int(get(job, "test_fold", -1))

    try
        formula, train_df, test_df = build_formula_and_frames(df, job)
        family = String(job["family"])
        n_train = nrow(train_df)
        n_test = nrow(test_df)
        unseen_sym = cv_type == "group" ? :group_id : :subject_id

        if family == "gaussian"
            m = LinearMixedModel(formula, train_df)
            m.optsum.optimizer = :LN_BOBYQA
            m.optsum.maxfeval = 10000
            fit!(m; REML=false, progress=false)
            ret = m.optsum.returnvalue
            converged = ret in OK_STATUSES
            is_sing = issingular(m)
            sigma_resid = Float64(m.σ)
            sigma_unseen = extract_unseen_sigma(m, unseen_sym)

            X_te = modelcols(m.formula.rhs[1], test_df)
            beta = Float64.(fixef(m))
            eta_fixed = vec(X_te * beta)
            re_contrib = compute_ranef_contrib(m, test_df, unseen_sym)
            y_hat = eta_fixed .+ re_contrib
            var_pred = max(sigma_resid^2 + sigma_unseen^2, 1e-12)
            y_te = Float64.(test_df[!, :y])
            ll = @. -0.5 * log(2.0 * pi * var_pred) - 0.5 * ((y_te - y_hat)^2) / var_pred
            vc = extract_variance_components(m, sigma_resid)
            fe = extract_fixed_effects(m)
        else
            m = GeneralizedLinearMixedModel(formula, train_df, Bernoulli(), LogitLink())
            m.optsum.optimizer = :LN_BOBYQA
            m.optsum.maxfeval = 10000
            fit!(m; fast=true, progress=false)
            ret = m.optsum.returnvalue
            converged = ret in OK_STATUSES
            is_sing = issingular(m)
            sigma_resid = NaN
            sigma_unseen = extract_unseen_sigma(m, unseen_sym)

            X_te = modelcols(m.formula.rhs[1], test_df)
            beta = Float64.(fixef(m))
            re_contrib = compute_ranef_contrib(m, test_df, unseen_sym)
            eta = vec(X_te * beta) .+ re_contrib
            p = clamp.(logistic_stable.(eta), 1e-12, 1.0 - 1e-12)
            y_te = Float64.(test_df[!, :y])
            ll = @. y_te * log(p) + (1.0 - y_te) * log(1.0 - p)
            vc = extract_variance_components(m, sigma_resid)
            fe = extract_fixed_effects(m)
        end

        elapsed = (time_ns() - t0) / 1e9
        all_finite = all(isfinite, ll)
        if !converged || !all_finite
            err = !converged ? "Optimizer did not converge ($(ret))" : "Non-finite out-of-sample log-likelihood values"
            res = Dict{String, Any}(
                "job_id" => job_id,
                "fold_id" => test_fold,
                "model_code" => model_code,
                "cv_type" => cv_type,
                "converged" => false,
                "is_singular" => is_sing,
                "n_train" => n_train,
                "n_test" => n_test,
                "mean_loglik" => nothing,
                "sum_loglik" => nothing,
                "sigma_resid" => safe_json_num(sigma_resid),
                "sigma_unseen" => safe_json_num(sigma_unseen),
                "variance_components" => vc,
                "fixed_effects" => fe,
                "elapsed_sec" => round(elapsed; digits=6),
                "error_msg" => sanitize_error_text(err),
            )
            return res, nothing
        end

        mean_ll = mean(ll)
        sum_ll = sum(ll)
        res = Dict{String, Any}(
            "job_id" => job_id,
            "fold_id" => test_fold,
            "model_code" => model_code,
            "cv_type" => cv_type,
            "converged" => true,
            "is_singular" => is_sing,
            "n_train" => n_train,
            "n_test" => n_test,
            "mean_loglik" => safe_json_num(mean_ll),
            "sum_loglik" => safe_json_num(sum_ll),
            "sigma_resid" => safe_json_num(sigma_resid),
            "sigma_unseen" => safe_json_num(sigma_unseen),
            "variance_components" => vc,
            "fixed_effects" => fe,
            "elapsed_sec" => round(elapsed; digits=6),
            "error_msg" => "",
        )
        obs = (
            row_uid = Int64.(test_df[!, :row_uid]),
            job_id = fill(job_id, n_test),
            loglik = Float64.(ll),
        )
        return res, obs
    catch err
        elapsed = (time_ns() - t0) / 1e9
        msg = sanitize_error_text(sprint(showerror, err))
        res = Dict{String, Any}(
            "job_id" => job_id,
            "fold_id" => test_fold,
            "model_code" => model_code,
            "cv_type" => cv_type,
            "converged" => false,
            "is_singular" => false,
            "n_train" => 0,
            "n_test" => 0,
            "mean_loglik" => nothing,
            "sum_loglik" => nothing,
            "sigma_resid" => nothing,
            "sigma_unseen" => nothing,
            "variance_components" => Dict{String, Any}(),
            "fixed_effects" => Dict{String, Any}(),
            "elapsed_sec" => round(elapsed; digits=6),
            "error_msg" => msg,
        )
        return res, nothing
    end
end


function write_json_atomic(path::String, payload)
    tmp = path * ".tmp"
    rm(tmp; force=true)
    try
        open(tmp, "w") do io
            JSON3.pretty(io, payload)
            write(io, "\n")
        end
        mv(tmp, path; force=true)
    catch
        rm(tmp; force=true)
        rethrow()
    end
end


function write_arrow_atomic(path::String, tbl_df::DataFrame)
    tmp = path * ".tmp"
    rm(tmp; force=true)
    try
        Arrow.write(tmp, tbl_df)
        mv(tmp, path; force=true)
    catch
        rm(tmp; force=true)
        rethrow()
    end
end


function main()
    data_path, jobs_path, out_dir = parse_cli_args(ARGS)
    mkpath(out_dir)

    df = DataFrame(Arrow.Table(data_path); copycols=true)
    jobs_parsed = JSON3.read(read(jobs_path, String))
    jobs = [Dict{String, Any}(string(k) => v for (k, v) in pairs(j)) for j in jobs_parsed]

    n_jobs = length(jobs)
    results_slots = Vector{Dict{String, Any}}(undef, n_jobs)
    obs_slots = Vector{Any}(fill(nothing, n_jobs))

    Threads.@threads for idx in 1:n_jobs
        res, obs = run_single_job(df, jobs[idx])
        results_slots[idx] = res
        obs_slots[idx] = obs
    end

    row_uids = Int64[]
    job_ids = String[]
    logliks = Float64[]
    for obs in obs_slots
        obs === nothing && continue
        append!(row_uids, obs.row_uid)
        append!(job_ids, obs.job_id)
        append!(logliks, obs.loglik)
    end
    obs_df = DataFrame(row_uid=row_uids, job_id=job_ids, loglik=logliks)

    write_json_atomic(joinpath(out_dir, "job_results.json"), results_slots)
    write_arrow_atomic(joinpath(out_dir, "obs_loglik.arrow"), obs_df)
end


if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
