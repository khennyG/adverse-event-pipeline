-- Latest version of each case across every loaded quarter.
-- caseversion ranks first; primaryid breaks ties (highest submission id
-- is the most recent), which also covers legacy quarters where every
-- version shares caseversion 0.

with ranked as (
    select
        *,
        row_number() over (
            partition by caseid
            order by coalesce(caseversion, 0) desc, try_cast(primaryid as bigint) desc
        ) as version_rank
    from {{ ref('stg_faers_demo') }}
)

select
    primaryid,
    caseid,
    caseversion,
    quarter,
    event_dt,
    fda_dt,
    sex,
    reporter_country,
    case
        when age_years between 0 and 120 then age_years
        else null
    end as age_years
from ranked
where version_rank = 1
