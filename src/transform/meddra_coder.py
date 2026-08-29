"""Map FAERS reaction terms to MedDRA (Medical Dictionary for Regulatory Activities).

MedDRA is the standard medical terminology used internationally for regulatory
communication and evaluation of data pertaining to medicinal products. Its
hierarchy has five levels:

  SOC  → System Organ Class (e.g., "Cardiac disorders")
  HLGT → High Level Group Term
  HLT  → High Level Term
  PT   → Preferred Term (e.g., "Myocardial infarction")
  LLT  → Lowest Level Term

FAERS reports reactions at the PT level, but the raw text can contain
misspellings, abbreviations, or non-standard terms. This module:
  1. Loads a MedDRA vocabulary (PT-to-SOC hierarchy)
  2. Performs exact and fuzzy matching of FAERS reaction terms to PTs
  3. Enriches matched terms with the full hierarchy (PT -> HLT -> HLGT -> SOC)
  4. Flags unmatched terms for manual review

In production, MedDRA is a licensed vocabulary. This module is structured to
work with either the full licensed data or a subset provided for development.
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import pandas as pd
from loguru import logger
from rapidfuzz import fuzz, process

# Curated PT -> SOC seed shipped with the repo. MedDRA itself is a licensed
# vocabulary, so this seed covers the most frequently reported PTs (which
# dominate mention-weighted coverage); everything else stays at PT level
# with soc_name null, and the coding rate is reported honestly.
DEFAULT_SEED = Path(__file__).resolve().parents[2] / "dbt" / "seeds" / "meddra_pt_soc.csv"


class MedDRAMatch(NamedTuple):
    """Result of a MedDRA coding attempt."""
    pt_code: int | None
    pt_name: str
    soc_name: str | None
    hlgt_name: str | None
    hlt_name: str | None
    score: float
    source: str  # "exact", "fuzzy", "none"


class MedDRACoder:
    """Map free-text reaction terms to MedDRA Preferred Terms."""

    def __init__(self):
        self._pt_lookup: dict[str, dict] = {}  # uppercase PT -> full record
        self._pt_names: list[str] = []           # for fuzzy matching

    @classmethod
    def from_seed(cls, seed_path: Path | str = DEFAULT_SEED) -> MedDRACoder:
        """Build a coder from the curated PT->SOC seed shipped with the repo."""
        coder = cls()
        seed_path = Path(seed_path)
        if seed_path.exists():
            coder.load_vocabulary(pt_file=seed_path)
        else:
            logger.warning(f"MedDRA seed not found at {seed_path}; coding disabled")
        return coder

    def load_vocabulary(
        self,
        pt_file: Path | str | None = None,
        hierarchy_df: pd.DataFrame | None = None,
    ) -> None:
        """Load MedDRA vocabulary from file or DataFrame.

        Expects a DataFrame (or CSV) with at minimum: pt_code, pt_name, soc_name.
        Optional columns: hlt_name, hlgt_name.

        Parameters
        ----------
        pt_file : path to a CSV with MedDRA PT hierarchy
        hierarchy_df : alternative direct DataFrame input
        """
        if hierarchy_df is not None:
            df = hierarchy_df
        elif pt_file is not None:
            df = pd.read_csv(pt_file, dtype=str)
        else:
            logger.warning("No MedDRA vocabulary provided; coding will fall back to raw terms")
            return

        required_cols = {"pt_code", "pt_name", "soc_name"}
        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"MedDRA vocabulary missing columns: {missing}")

        for _, row in df.iterrows():
            pt_upper = str(row["pt_name"]).strip().upper()
            self._pt_lookup[pt_upper] = {
                "pt_code": int(row["pt_code"]) if pd.notna(row["pt_code"]) else None,
                "pt_name": str(row["pt_name"]).strip(),
                "soc_name": str(row.get("soc_name", "")).strip() or None,
                "hlgt_name": str(row.get("hlgt_name", "")).strip() or None,
                "hlt_name": str(row.get("hlt_name", "")).strip() or None,
            }

        self._pt_names = list(self._pt_lookup.keys())
        logger.info(f"Loaded {len(self._pt_names)} MedDRA Preferred Terms")

    def code(self, reaction_term: str, fuzzy_threshold: float = 85.0) -> MedDRAMatch:
        """Map a single reaction term to a MedDRA PT.

        Parameters
        ----------
        reaction_term : raw reaction text from FAERS
        fuzzy_threshold : minimum score (0-100) for fuzzy match acceptance

        Returns
        -------
        MedDRAMatch with coding result
        """
        if not reaction_term or not isinstance(reaction_term, str):
            return MedDRAMatch(
                pt_code=None, pt_name=reaction_term or "",
                soc_name=None, hlgt_name=None, hlt_name=None,
                score=0.0, source="none",
            )

        cleaned = reaction_term.strip().upper()

        # Exact match
        if cleaned in self._pt_lookup:
            rec = self._pt_lookup[cleaned]
            return MedDRAMatch(
                pt_code=rec["pt_code"], pt_name=rec["pt_name"],
                soc_name=rec["soc_name"], hlgt_name=rec["hlgt_name"],
                hlt_name=rec["hlt_name"],
                score=100.0, source="exact",
            )

        # Fuzzy match
        if self._pt_names:
            result = process.extractOne(
                cleaned, self._pt_names, scorer=fuzz.WRatio, score_cutoff=fuzzy_threshold
            )
            if result:
                matched_pt, score, _ = result
                rec = self._pt_lookup[matched_pt]
                return MedDRAMatch(
                    pt_code=rec["pt_code"], pt_name=rec["pt_name"],
                    soc_name=rec["soc_name"], hlgt_name=rec["hlgt_name"],
                    hlt_name=rec["hlt_name"],
                    score=score, source="fuzzy",
                )

        # No match
        return MedDRAMatch(
            pt_code=None, pt_name=reaction_term.strip(),
            soc_name=None, hlgt_name=None, hlt_name=None,
            score=0.0, source="none",
        )

    def code_batch(
        self,
        terms: list[str],
        fuzzy_threshold: float = 85.0,
        progress_interval: int = 1000,
    ) -> dict[str, MedDRAMatch]:
        """Code a batch of reaction terms, deduplicating lookups.

        Returns a dict mapping original term -> MedDRAMatch.
        """
        unique_terms = list({t for t in terms if t and isinstance(t, str)})
        results: dict[str, MedDRAMatch] = {}

        for i, term in enumerate(unique_terms):
            results[term] = self.code(term, fuzzy_threshold=fuzzy_threshold)
            if (i + 1) % progress_interval == 0:
                logger.info(f"Coded {i + 1}/{len(unique_terms)} unique reaction terms")

        # Map back to original list
        return {term: results.get(term, self.code("")) for term in terms}

    def coding_summary(self, results: dict[str, MedDRAMatch]) -> pd.DataFrame:
        """Summarize coding results by match source.

        Returns a DataFrame with counts by source type and average score.
        """
        records = [
            {"term": k, "source": v.source, "score": v.score, "pt_name": v.pt_name}
            for k, v in results.items()
        ]
        df = pd.DataFrame(records)
        if df.empty:
            return df

        summary = df.groupby("source").agg(
            count=("term", "count"),
            avg_score=("score", "mean"),
        ).reset_index()

        return summary
