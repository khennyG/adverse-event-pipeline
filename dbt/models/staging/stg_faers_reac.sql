-- Typed view over raw REAC partitions, joined to the curated MedDRA
-- seed for system organ class rollup.

with reac as (
    select
        primaryid,
        caseid,
        upper(trim(pt)) as pt,
        quarter
    from raw_reac
    where pt is not null
),

soc as (
    select upper(pt_name) as pt, soc_name
    from {{ ref('meddra_pt_soc') }}
)

select
    reac.primaryid,
    reac.caseid,
    reac.pt,
    soc.soc_name,
    reac.quarter
from reac
left join soc on reac.pt = soc.pt
