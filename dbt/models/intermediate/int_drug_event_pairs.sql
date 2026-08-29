-- One row per (case, ingredient, reaction PT), suspect drugs only.
-- Ingredient comes from prod_ai with combination products decomposed on
-- the FAERS backslash separator; free-text drugname is the fallback.
-- This is the SQL mirror of the Python flat table: the two paths must
-- produce the same case counts, which the pipeline's tests exercise.

with suspect_drugs as (
    select
        primaryid,
        unnest(string_split(coalesce(prod_ai, drugname), '\')) as ingredient_raw
    from {{ ref('stg_faers_drug') }}
    where role_cod in ('PS', 'SS')
),

ingredients as (
    select distinct
        primaryid,
        trim(ingredient_raw) as ingredient
    from suspect_drugs
    where trim(ingredient_raw) != ''
)

select distinct
    cases.caseid,
    cases.primaryid,
    cases.quarter,
    cases.age_years,
    cases.sex,
    ingredients.ingredient,
    reac.pt,
    reac.soc_name
from {{ ref('int_deduplicated_cases') }} as cases
inner join ingredients
    on cases.primaryid = ingredients.primaryid
inner join {{ ref('stg_faers_reac') }} as reac
    on cases.primaryid = reac.primaryid
