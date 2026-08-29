-- Deduplicated case volume and completeness per quarter, the data
-- quality trend the dashboard's status view reads.

select
    quarter,
    count(distinct caseid) as cases,
    avg(case when age_years is not null then 1.0 else 0.0 end) as age_completeness,
    avg(case when sex in ('M', 'F') then 1.0 else 0.0 end) as sex_completeness,
    avg(case when reporter_country is not null then 1.0 else 0.0 end) as country_completeness
from {{ ref('int_deduplicated_cases') }}
group by quarter
order by quarter
