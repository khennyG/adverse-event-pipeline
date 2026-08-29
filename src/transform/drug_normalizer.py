"""Normalize free-text FAERS drug names to RxNorm ingredients.

FAERS drug names are reported as free text by manufacturers, clinicians,
and consumers: brand names, generics, misspellings, dose and formulation
noise, and combination products all land in the same column. Signal
detection needs one stable identity per active ingredient, so every name
is resolved through this waterfall:

  1. prod_ai      - modern FAERS carries the FDA's own active-ingredient
                    string for most rows; when present it is authoritative
                    and free, so it is used first
  2. cache        - a persistent JSON cache of previous RxNorm resolutions,
                    so repeated pipeline runs cost zero API calls for names
                    already seen
  3. rxnorm       - exact match (findRxcuiByString) then approximate match
                    (approximateTerm) against the NIH RxNav API; the matched
                    concept is walked to its ingredient(s) via the RxNorm
                    IN/MIN relationships, which resolves brands to generics
                    and decomposes combination products
  4. fuzzy        - RapidFuzz match against every name already resolved,
                    catching misspellings of known names without an API call
  5. unmapped     - the cleaned string is kept as-is and counted against
                    coverage

The RxNav API is free but rate-limited, so API calls are spent by
frequency: names are resolved most-reported-first until the configured
budget runs out. In FAERS the name frequency distribution is extremely
skewed - a few thousand unique names cover the vast majority of mentions -
so a modest budget yields high mention-weighted coverage, which is the
coverage that matters for counting.

Combination products (prod_ai like "FLUTICASONE PROPIONATE\\SALMETEROL
XINAFOATE") are decomposed into one row per constituent ingredient, so
each ingredient participates in signal detection independently.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import NamedTuple

import httpx
import pandas as pd
from loguru import logger
from rapidfuzz import fuzz, process

# prod_ai and free-text combination separators
_COMBO_SPLIT_RE = re.compile(r"\s*(?:\\|;|\s\+\s|/(?=[A-Z]))\s*")

# Compound units must precede their prefixes or "5 MG/ML" leaves "/ML" behind
_DOSE_RE = re.compile(
    r"\b\d+\.?\d*\s*(MG/ML|MCG/ML|MG/G|MEQ|MMOL|MCG|MG|UG|KG|G|ML|L|IU|UNITS?|%)\b"
)
_NOISE_WORDS = [
    "TABLET", "TABLETS", "CAPSULE", "CAPSULES", "INJECTION", "ORAL", "TOPICAL",
    "SOLUTION", "SUSPENSION", "CREAM", "OINTMENT", "PATCH", "GEL", "SPRAY",
    "INTRAVENOUS", "SUBCUTANEOUS", "INTRAMUSCULAR",
    "EXTENDED RELEASE", "DELAYED RELEASE", "FILM COATED", "CHEWABLE",
    "NOS", "UNKNOWN", "UNSPECIFIED", "BLINDED", "GENERIC",
]
_NOISE_RE = re.compile(r"\b(" + "|".join(_NOISE_WORDS) + r")\b")


class RxNormMatch(NamedTuple):
    """Result of a drug name resolution."""

    rxcui: str | None
    name: str            # resolved ingredient name(s), joined with " + " for combos
    ingredients: tuple[str, ...]
    score: float         # 0-100 confidence
    source: str          # "prod_ai", "cache", "exact", "approximate", "fuzzy", "none"


def clean_drug_name(raw: str) -> str:
    """Strip dose, form, and route noise from a raw FAERS drug name."""
    if not raw or not isinstance(raw, str):
        return ""
    name = raw.upper().strip()
    name = re.sub(r"\(.*?\)", " ", name)      # parenthetical annotations
    name = _DOSE_RE.sub(" ", name)
    name = _NOISE_RE.sub(" ", name)
    name = re.sub(r"\s+", " ", name).strip().rstrip(".,;:-/\\")
    return name


# Ionic salt and hydrate suffixes stripped from ingredient identities.
# FAERS prod_ai keeps salt forms, so WARFARIN and WARFARIN SODIUM would
# otherwise count as two different drugs and split one drug's reports
# across two identities. Only unambiguous ionic salts and hydrates are
# stripped: ester suffixes (PROPIONATE, FUROATE, ...) distinguish
# genuinely different actives and are left alone.
_SALT_SUFFIXES = (
    "SODIUM", "DISODIUM", "POTASSIUM", "DIPOTASSIUM", "CALCIUM", "MAGNESIUM",
    "HYDROCHLORIDE", "DIHYDROCHLORIDE", "HCL", "HYDROBROMIDE",
    "SULFATE", "SULPHATE", "BISULFATE", "PHOSPHATE", "DIPHOSPHATE",
    "MESYLATE", "MESILATE", "MALEATE", "TARTRATE", "BITARTRATE",
    "CITRATE", "FUMARATE", "SUCCINATE", "OXALATE", "BESYLATE", "TOSYLATE",
    "LACTATE", "GLUCONATE",
    "ANHYDROUS", "MONOHYDRATE", "DIHYDRATE", "HEMIHYDRATE", "TRIHYDRATE",
)
_SALT_RE = re.compile(r"\s+(?:" + "|".join(_SALT_SUFFIXES) + r")$")


def strip_salt_form(ingredient: str) -> str:
    """Reduce an ingredient to its base identity by removing trailing
    ionic salt/hydrate words (repeatedly, for 'X SODIUM MONOHYDRATE').
    Never strips down to nothing: a bare salt like CALCIUM stays itself."""
    name = ingredient.strip()
    while True:
        stripped = _SALT_RE.sub("", name)
        if stripped == name or not stripped:
            return name
        name = stripped


def split_combination(ingredient_string: str) -> tuple[str, ...]:
    """Split a combination ingredient string into its constituents,
    each reduced to its base (salt-stripped) identity."""
    parts = [
        strip_salt_form(p) for p in _COMBO_SPLIT_RE.split(ingredient_string) if p.strip()
    ]
    parts = [p for p in parts if p]
    return tuple(dict.fromkeys(parts)) or (ingredient_string.strip(),)


class DrugNormalizer:
    """Resolve FAERS drug names to RxNorm ingredients with caching."""

    def __init__(
        self,
        api_base: str = "https://rxnav.nlm.nih.gov/REST",
        cache_path: Path | str | None = None,
        rate_limit_rps: float = 15.0,
        approximate_min_score: float = 60.0,
        fuzzy_min_score: float = 90.0,
    ):
        self.api_base = api_base.rstrip("/")
        self.cache_path = Path(cache_path) if cache_path else None
        self.approximate_min_score = approximate_min_score
        self.fuzzy_min_score = fuzzy_min_score
        self._min_interval = 1.0 / rate_limit_rps
        self._last_request_time = 0.0
        self._client = httpx.Client(timeout=15.0)
        self._api_calls = 0

        # cleaned name -> serialized match
        self._cache: dict[str, dict] = {}
        if self.cache_path and self.cache_path.exists():
            self._cache = json.loads(self.cache_path.read_text())
            logger.info(f"Loaded {len(self._cache):,} cached RxNorm resolutions")

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def normalize_frame(
        self,
        drug: pd.DataFrame,
        api_budget: int = 2000,
        name_col: str = "drugname",
        prod_ai_col: str = "prod_ai",
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Normalize a raw FAERS DRUG table.

        Returns
        -------
        (normalized, coverage)
          normalized : the input frame with one row per constituent
                       ingredient, plus `ingredient` and `match_source`
                       columns
          coverage   : one row per resolution source with unique-name and
                       mention-weighted coverage rates
        """
        drug = drug.copy()
        drug["_clean"] = drug[name_col].map(clean_drug_name)

        # --- Step 1: prod_ai wins wherever the FDA supplied it -----------
        has_ai = pd.Series(False, index=drug.index)
        if prod_ai_col in drug.columns:
            ai = drug[prod_ai_col].fillna("").str.strip().str.upper()
            has_ai = ai != ""
            drug.loc[has_ai, "_resolved"] = ai[has_ai]
            drug.loc[has_ai, "_source"] = "prod_ai"

        # --- Steps 2-4: resolve remaining unique names by frequency ------
        remaining = drug.loc[~has_ai, "_clean"]
        counts = remaining.value_counts()
        matches = self._resolve_names(counts, api_budget)

        unresolved_mask = ~has_ai
        drug.loc[unresolved_mask, "_resolved"] = remaining.map(
            lambda n: " + ".join(matches[n].ingredients) if n in matches and matches[n].ingredients else n
        )
        drug.loc[unresolved_mask, "_source"] = remaining.map(
            lambda n: matches[n].source if n in matches else "none"
        )

        # --- Explode combinations into one row per ingredient ------------
        drug["_ingredients"] = drug["_resolved"].fillna("").map(split_combination)
        normalized = drug.explode("_ingredients").rename(
            columns={"_ingredients": "ingredient", "_source": "match_source"}
        )
        normalized["ingredient"] = normalized["ingredient"].str.strip().str.upper()
        normalized = normalized[normalized["ingredient"] != ""]
        normalized = normalized.drop(columns=["_clean", "_resolved"])

        coverage = self._coverage_report(drug)
        self.save_cache()
        return normalized, coverage

    def normalize(self, raw_name: str) -> RxNormMatch:
        """Resolve a single drug name through cache -> RxNorm -> none."""
        cleaned = clean_drug_name(raw_name)
        if not cleaned:
            return RxNormMatch(None, raw_name or "", (), 0.0, "none")
        if cleaned in self._cache:
            return self._from_cache(cleaned)
        match = self._resolve_via_api(cleaned)
        self._store(cleaned, match)
        return match

    def save_cache(self) -> None:
        if self.cache_path and self._cache:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(json.dumps(self._cache))
            logger.info(
                f"RxNorm cache saved: {len(self._cache):,} names "
                f"({self._api_calls} API calls this run)"
            )

    # ------------------------------------------------------------------
    # Resolution internals
    # ------------------------------------------------------------------

    def _resolve_names(
        self, counts: pd.Series, api_budget: int
    ) -> dict[str, RxNormMatch]:
        """Resolve unique names most-frequent-first within the API budget."""
        results: dict[str, RxNormMatch] = {}
        api_spent = 0

        for name in counts.index:
            if not name:
                continue
            if name in self._cache:
                results[name] = self._from_cache(name)
                continue
            if api_spent < api_budget:
                match = self._resolve_via_api(name)
                self._store(name, match)
                results[name] = match
                api_spent += 1
            # names beyond the budget fall through to the fuzzy pass

        # Fuzzy pass: match budget-exhausted names against resolved ones
        known = {
            n: m for n, m in results.items() if m.source in ("cache", "exact", "approximate")
        }
        known_names = list(known.keys())
        fuzzy_hits = 0
        for name in counts.index:
            if not name or name in results:
                continue
            if known_names:
                hit = process.extractOne(
                    name, known_names, scorer=fuzz.WRatio, score_cutoff=self.fuzzy_min_score
                )
                if hit:
                    src = known[hit[0]]
                    results[name] = RxNormMatch(
                        src.rxcui, src.name, src.ingredients, float(hit[1]), "fuzzy"
                    )
                    fuzzy_hits += 1
                    continue
            results[name] = RxNormMatch(None, name, (name,) if name else (), 0.0, "none")

        resolved = sum(1 for m in results.values() if m.source != "none")
        logger.info(
            f"Name resolution: {len(results):,} unique names, {resolved:,} resolved "
            f"({api_spent} API lookups, {fuzzy_hits} fuzzy matches)"
        )
        return results

    def _resolve_via_api(self, cleaned: str) -> RxNormMatch:
        """Exact then approximate RxNorm lookup, walked to ingredients."""
        rxcui = self._exact_rxcui(cleaned)
        source, score = "exact", 100.0
        if rxcui is None:
            rxcui, score = self._approximate_rxcui(cleaned)
            source = "approximate"
        if rxcui is None:
            return RxNormMatch(None, cleaned, (cleaned,), 0.0, "none")

        ingredients = self._ingredients_of(rxcui)
        if not ingredients:
            ingredients = (cleaned,)
        return RxNormMatch(rxcui, " + ".join(ingredients), ingredients, score, source)

    def _exact_rxcui(self, name: str) -> str | None:
        data = self._get("/rxcui.json", {"name": name, "search": 1})
        ids = (data or {}).get("idGroup", {}).get("rxnormId", [])
        return ids[0] if ids else None

    def _approximate_rxcui(self, name: str) -> tuple[str | None, float]:
        data = self._get("/approximateTerm.json", {"term": name, "maxEntries": 1})
        candidates = (data or {}).get("approximateGroup", {}).get("candidate", [])
        if candidates:
            best = candidates[0]
            score = float(best.get("score", 0))
            if score >= self.approximate_min_score:
                return best.get("rxcui"), score
        return None, 0.0

    def _ingredients_of(self, rxcui: str) -> tuple[str, ...]:
        """Walk a concept to its ingredient(s) via RxNorm relationships.

        tty=IN returns single ingredients; a brand or combination concept
        returns every constituent, which is exactly the decomposition
        signal detection needs.
        """
        data = self._get(f"/rxcui/{rxcui}/related.json", {"tty": "IN"})
        groups = (data or {}).get("relatedGroup", {}).get("conceptGroup", [])
        names = [
            props["name"].upper()
            for g in groups
            for props in g.get("conceptProperties", []) or []
            if props.get("name")
        ]
        return tuple(dict.fromkeys(names))

    def _get(self, path: str, params: dict) -> dict | None:
        self._rate_limit()
        self._api_calls += 1
        try:
            resp = self._client.get(f"{self.api_base}{path}", params=params)
            resp.raise_for_status()
            return resp.json()
        except (httpx.HTTPError, ValueError) as e:
            logger.debug(f"RxNorm request {path} failed: {e}")
            return None

    def _rate_limit(self) -> None:
        elapsed = time.time() - self._last_request_time
        if elapsed < self._min_interval:
            time.sleep(self._min_interval - elapsed)
        self._last_request_time = time.time()

    # ------------------------------------------------------------------
    # Cache plumbing
    # ------------------------------------------------------------------

    def _store(self, cleaned: str, match: RxNormMatch) -> None:
        self._cache[cleaned] = {
            "rxcui": match.rxcui,
            "name": match.name,
            "ingredients": list(match.ingredients),
            "score": match.score,
            "source": match.source,
        }

    def _from_cache(self, cleaned: str) -> RxNormMatch:
        rec = self._cache[cleaned]
        return RxNormMatch(
            rec["rxcui"], rec["name"], tuple(rec["ingredients"]), rec["score"], "cache"
        )

    @staticmethod
    def _coverage_report(drug: pd.DataFrame) -> pd.DataFrame:
        """Coverage by source: unique names and mention-weighted rates."""
        by_source = drug.groupby("_source", dropna=False).agg(
            mentions=("_clean", "size"),
            unique_names=("_clean", "nunique"),
        )
        by_source["mention_share"] = by_source["mentions"] / by_source["mentions"].sum()
        return by_source.reset_index().rename(columns={"_source": "source"})

    def close(self) -> None:
        self._client.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.save_cache()
        self.close()
