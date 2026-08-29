-- FAERS signal detection: PostgreSQL schema for the Docker Compose
-- deployment path. The default local/CI path stages to Parquet + DuckDB
-- instead; this DDL exists so the same pipeline can land in a warehouse.

create schema if not exists staging;
create schema if not exists marts;

-- Raw FAERS staging tables (populated by src.extract.stager.stage_to_postgres)

create table if not exists staging.demo (
    primaryid        text not null,
    caseid           text not null,
    caseversion      text,
    i_f_code         text,
    event_dt         text,
    fda_dt           text,
    rept_cod         text,
    age              text,
    age_cod          text,
    sex              text,
    reporter_country text,
    occr_country     text,
    occp_cod         text,
    quarter          text not null,
    loaded_at        timestamptz default now()
);

create index if not exists idx_demo_caseid on staging.demo (caseid);
create index if not exists idx_demo_primaryid on staging.demo (primaryid);

create table if not exists staging.drug (
    primaryid  text not null,
    caseid     text,
    drug_seq   text,
    role_cod   text,
    drugname   text,
    prod_ai    text,
    route      text,
    quarter    text not null,
    loaded_at  timestamptz default now()
);

create index if not exists idx_drug_primaryid on staging.drug (primaryid);
create index if not exists idx_drug_role on staging.drug (role_cod);

create table if not exists staging.reac (
    primaryid  text not null,
    caseid     text,
    pt         text,
    quarter    text not null,
    loaded_at  timestamptz default now()
);

create index if not exists idx_reac_primaryid on staging.reac (primaryid);
create index if not exists idx_reac_pt on staging.reac (pt);

create table if not exists staging.outc (
    primaryid  text not null,
    caseid     text,
    outc_cod   text,
    quarter    text not null,
    loaded_at  timestamptz default now()
);

create table if not exists staging.indi (
    primaryid   text not null,
    caseid      text,
    indi_pt     text,
    quarter     text not null,
    loaded_at   timestamptz default now()
);

create table if not exists staging.ther (
    primaryid   text not null,
    caseid      text,
    start_dt    text,
    end_dt      text,
    quarter     text not null,
    loaded_at   timestamptz default now()
);

-- Scored signal results (mirror of results/signals.parquet)

create table if not exists marts.signals (
    drug             text not null,
    event            text not null,
    soc_name         text,
    a                integer not null,
    b                integer not null,
    c                integer not null,
    d                integer not null,
    n_reports        integer not null,
    expected         double precision,
    prr              double precision,
    prr_lower        double precision,
    prr_upper        double precision,
    chi2             double precision,
    p_value          double precision,
    p_adjusted       double precision,
    ror              double precision,
    ror_lower        double precision,
    ror_upper        double precision,
    ic               double precision,
    ic025            double precision,
    ic975            double precision,
    ebgm             double precision,
    eb05             double precision,
    eb95             double precision,
    signal_prr       boolean,
    signal_ror       boolean,
    signal_ic        boolean,
    signal_ebgm      boolean,
    n_methods_signal smallint,
    fdr_significant  boolean,
    scored_at        timestamptz default now(),
    primary key (drug, event)
);

create index if not exists idx_signals_ebgm on marts.signals (ebgm desc);
create index if not exists idx_signals_soc on marts.signals (soc_name);
