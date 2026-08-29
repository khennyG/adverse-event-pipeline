"""Tests for FAERS parsing: modern format, legacy renames, quarter discovery."""

import zipfile

import pytest

from src.extract.faers_parser import FAERSParser, merge_demo_drug_reac

MODERN_DEMO = (
    "primaryid$caseid$caseversion$i_f_code$event_dt$age$age_cod$sex$wt$wt_cod$reporter_country\n"
    "1001$100$1$I$20240101$65$YR$F$70$KG$US\n"
    "1002$100$2$F$20240101$65$YR$F$70$KG$US\n"
    "2001$200$1$I$20240215$8$YR$M$$$GB\n"
)
MODERN_DRUG = (
    "primaryid$caseid$drug_seq$role_cod$drugname$prod_ai\n"
    "1001$100$1$PS$WARFARIN$WARFARIN SODIUM\n"
    "2001$200$1$PS$OZEMPIC$SEMAGLUTIDE\n"
)
MODERN_REAC = (
    "primaryid$caseid$pt$drug_rec_act\n"
    "1001$100$Gastrointestinal haemorrhage$\n"
    "2001$200$Nausea$\n"
)
MODERN_OUTC = "primaryid$caseid$outc_cod\n1001$100$HO\n"

# Legacy AERS: ISR/CASE keys, gndr_cod for sex
LEGACY_DEMO = (
    "ISR$CASE$FOLL_SEQ$EVENT_DT$AGE$AGE_COD$GNDR_COD$REPORTER_COUNTRY\n"
    "555$50$$20100101$45$YR$M$FRANCE\n"
)


@pytest.fixture
def modern_zip(tmp_path):
    tmp_path = tmp_path / "modern"
    tmp_path.mkdir()
    path = tmp_path / "faers_ascii_2024Q1.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ASCII/DEMO24Q1.txt", MODERN_DEMO)
        zf.writestr("ASCII/DRUG24Q1.txt", MODERN_DRUG)
        zf.writestr("ASCII/REAC24Q1.txt", MODERN_REAC)
        zf.writestr("ASCII/OUTC24Q1.txt", MODERN_OUTC)
    return tmp_path


@pytest.fixture
def legacy_zip(tmp_path):
    tmp_path = tmp_path / "legacy"
    tmp_path.mkdir()
    path = tmp_path / "aers_ascii_2010q1.zip"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("ascii/DEMO10Q1.TXT", LEGACY_DEMO)
    return tmp_path


class TestDiscovery:
    def test_discover_from_zip_names(self, modern_zip, legacy_zip):
        assert FAERSParser(modern_zip).discover_quarters() == ["2024Q1"]
        assert FAERSParser(legacy_zip).discover_quarters() == ["2010Q1"]

    def test_empty_dir(self, tmp_path):
        assert FAERSParser(tmp_path).discover_quarters() == []


class TestModernParsing:
    def test_tables_parsed(self, modern_zip):
        tables = FAERSParser(modern_zip).parse_quarter("2024Q1")
        assert len(tables["demo"]) == 3
        assert len(tables["drug"]) == 2
        assert list(tables["reac"]["pt"]) == ["Gastrointestinal haemorrhage", "Nausea"]

    def test_missing_table_is_empty(self, modern_zip):
        tables = FAERSParser(modern_zip).parse_quarter("2024Q1", tables=["DEMO", "INDI"])
        assert tables["indi"].empty
        assert not tables["demo"].empty

    def test_all_values_are_strings(self, modern_zip):
        import pandas as pd

        demo = FAERSParser(modern_zip).parse_quarter("2024Q1")["demo"]
        # object under pandas 2, StringDtype under pandas 3; both are strings
        assert pd.api.types.is_string_dtype(demo["primaryid"]) or demo["primaryid"].dtype == object


class TestLegacyParsing:
    def test_legacy_renames(self, legacy_zip):
        demo = FAERSParser(legacy_zip).parse_quarter("2010Q1", tables=["DEMO"])["demo"]
        assert "primaryid" in demo.columns
        assert "caseid" in demo.columns
        assert "sex" in demo.columns
        assert demo.iloc[0]["sex"] == "M"
        assert demo.iloc[0]["primaryid"] == "555"


class TestMerge:
    def test_flat_merge(self, modern_zip):
        tables = FAERSParser(modern_zip).parse_quarter("2024Q1")
        flat = merge_demo_drug_reac(tables["demo"], tables["drug"], tables["reac"])
        # One drug x one reaction per report here
        assert len(flat) == 2
        assert "age" in flat.columns
        assert "drugname" in flat.columns

    def test_merge_respects_dedup(self, modern_zip):
        tables = FAERSParser(modern_zip).parse_quarter("2024Q1")
        demo = tables["demo"]
        deduped = demo[demo["primaryid"] != "1001"]  # keep only version 2 of case 100
        flat = merge_demo_drug_reac(deduped, tables["drug"], tables["reac"])
        # Drug/reac rows for primaryid 1001 must not survive
        assert "1001" not in set(flat["primaryid"])
