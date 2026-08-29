-- Typed view over raw DRUG partitions. prod_ai is the FDA's own active
-- ingredient string; it is the primary normalization source for modern
-- quarters, so it is uppercased and null-trimmed here.

select
    primaryid,
    caseid,
    try_cast(drug_seq as integer) as drug_seq,
    upper(role_cod) as role_cod,
    upper(trim(drugname)) as drugname,
    nullif(upper(trim(prod_ai)), '') as prod_ai,
    route,
    quarter
from raw_drug
