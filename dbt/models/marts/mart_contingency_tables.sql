-- 2x2 contingency cells for every drug-event pair with at least 3
-- co-reporting cases. Case-level counting throughout: a case mentioning
-- a pair twice counts once.
--
--   a = cases with drug and event        b = drug total - a
--   c = event total - a                  d = all cases - a - b - c

with pairs as (
    select
        ingredient,
        pt,
        count(distinct caseid) as a
    from {{ ref('int_drug_event_pairs') }}
    group by ingredient, pt
    having count(distinct caseid) >= 3
),

drug_totals as (
    select ingredient, count(distinct caseid) as n_drug
    from {{ ref('int_drug_event_pairs') }}
    group by ingredient
),

event_totals as (
    select pt, count(distinct caseid) as n_event
    from {{ ref('int_drug_event_pairs') }}
    group by pt
),

total as (
    select count(distinct caseid) as n_total
    from {{ ref('int_drug_event_pairs') }}
)

select
    pairs.ingredient,
    pairs.pt,
    pairs.a,
    drug_totals.n_drug - pairs.a as b,
    event_totals.n_event - pairs.a as c,
    total.n_total - drug_totals.n_drug - event_totals.n_event + pairs.a as d,
    total.n_total as n,
    drug_totals.n_drug * event_totals.n_event / cast(total.n_total as double) as expected
from pairs
inner join drug_totals using (ingredient)
inner join event_totals using (pt)
cross join total
