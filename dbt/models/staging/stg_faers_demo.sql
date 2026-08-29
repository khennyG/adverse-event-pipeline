-- Typed view over the raw DEMO partitions the Python stager registers.
-- Age is converted to years here once so every downstream model shares
-- the same conversion (DEC = decades, MON = months, DY = days).

with raw as (
    select * from raw_demo
),

typed as (
    select
        primaryid,
        caseid,
        try_cast(caseversion as integer) as caseversion,
        quarter,
        event_dt,
        fda_dt,
        try_cast(age as double) as age_raw,
        upper(coalesce(age_cod, 'YR')) as age_cod,
        upper(sex) as sex,
        upper(reporter_country) as reporter_country,
        occp_cod
    from raw
)

select
    *,
    case age_cod
        when 'DEC' then age_raw * 10
        when 'MON' then age_raw / 12
        when 'DY' then age_raw / 365
        else age_raw
    end as age_years
from typed
