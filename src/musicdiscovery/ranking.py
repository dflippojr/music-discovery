"""Content-based baseline ranker and the interface other rankers share."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd

from musicdiscovery.catalog import Catalog
from musicdiscovery.preference import AXES, Preference

PCA_DIMENSIONS = 20
SIMILARITY_WEIGHT = 1.0
AXIS_WEIGHT = 0.05  # per standard deviation, z clipped to +/-3
GENRE_WEIGHT = 0.15
TAG_WEIGHT = 0.10
Z_CLIP = 3.0
_FEATURE_CLIP = 5.0
MAX_EXPLANATIONS = 3  # score terms named in one explanation


@dataclass(frozen=True)
class ScoreTerm:
    """One additive part of a score, with the words that describe it."""

    name: str
    value: float
    text: str


@dataclass(frozen=True)
class Recommendation:
    track_id: int
    title: str
    artist: str
    score: float
    terms: tuple[ScoreTerm, ...]
    explanations: tuple[str, ...]


def _shown(value, fallback: str) -> str:
    """`value` as text, or `fallback` when it is missing or blank.

    `Catalog.load` does not check the title and artist cells, so `value` can be
    anything a parquet file holds. `pd.isna` answers a list with an array.
    """
    missing = pd.api.types.is_scalar(value) and pd.isna(value)
    text = "" if missing else str(value)
    return text if text.strip() else fallback


def display_title(frame, row: int, track_id: int) -> str:
    """The title, or `Track <id>` as the demo shows when it is missing or blank."""
    title = frame["title"].iat[row] if "title" in frame else None
    return _shown(title, f"Track {track_id}")


def display_artist(frame, row: int) -> str:
    """The artist, or `Unknown artist` as the demo shows when missing or blank."""
    return _shown(frame["artist"].iat[row], "Unknown artist")


class Ranker(Protocol):
    """Anything that turns a preference and a catalog into ranked tracks."""

    def rank(
        self, preference: Preference, catalog: Catalog
    ) -> list[Recommendation]: ...


class Fit:
    """Standardised features and their PCA projection, fit on one catalog."""

    def __init__(self, catalog: Catalog, dimensions: int):
        x = catalog.features
        mean = x.mean(axis=0)
        std = x.std(axis=0)
        # A constant column standardises to exactly zero; its float mean can be
        # off by rounding, which would scale that error up to a unit of noise.
        constant = (x == x[:1]).all(axis=0)
        if len(x):
            mean[constant] = x[0, constant]
        std[constant] = 1.0
        self.z = np.clip((x - mean) / std, -_FEATURE_CLIP, _FEATURE_CLIP)
        self.columns = {c: i for i, c in enumerate(catalog.feature_columns)}
        dims = min(dimensions, *self.z.shape)
        if dims > 0:
            cov = self.z.T @ self.z / max(len(self.z) - 1, 1)
            values, vectors = np.linalg.eigh(cov)
            basis = vectors[:, np.argsort(values)[::-1][:dims]]
            flip = np.sign(basis[np.abs(basis).argmax(axis=0), range(dims)])
            flip[flip == 0] = 1.0
            self.projected = self.z @ (basis * flip)
        else:
            self.projected = self.z
        norms = np.linalg.norm(self.projected, axis=1)
        norms[norms == 0] = 1.0
        self.unit = self.projected / norms[:, None]


def allowed_rows(preference: Preference, catalog: Catalog) -> np.ndarray:
    """Which rows a ranker may show: not a seed, nor a seed's artist if excluded."""
    seed_rows = [catalog.position[s] for s in preference.seeds]
    allowed = np.ones(len(catalog), dtype=bool)
    allowed[seed_rows] = False
    if preference.exclude_seed_artist:
        artists = catalog.frame["artist"]
        allowed &= ~artists.isin(artists.iloc[seed_rows]).to_numpy()
    return allowed


def top_k(
    scores: np.ndarray, allowed: np.ndarray, catalog: Catalog, k: int | None
) -> np.ndarray:
    """The rows of the `k` highest-scoring allowed tracks, best first.

    `allowed` is a boolean mask over the catalog's rows. Ties go to the lower
    track id, so the order does not depend on row order. `k` of None keeps every
    allowed row.
    """
    candidates = np.flatnonzero(allowed)
    order = np.lexsort((catalog.track_ids[candidates], -scores[candidates]))
    return candidates[order[:k]]


def quality_terms(
    preference: Preference, catalog: Catalog, fit: Fit
) -> list[tuple[str, str, np.ndarray]]:
    """Fixed-weight terms for each liked and disliked axis, genre and tag."""
    terms: list[tuple[str, str, np.ndarray]] = []
    for quality, sign in preference.signed_qualities():
        if quality.kind == "axis":
            axis = AXES[quality.name]
            z = np.clip(fit.z[:, fit.columns[axis.column]], -Z_CLIP, Z_CLIP)
            up = quality.direction > 0
            terms.append(
                (
                    f"axis:{quality.name}{'+' if up else '-'}",
                    f"{axis.up if up else axis.down}, as asked",
                    AXIS_WEIGHT * quality.direction * z,
                )
            )
        elif quality.kind == "genre":
            terms.append(
                (
                    f"genre:{quality.name}",
                    f"same genre: {quality.name}",
                    sign * GENRE_WEIGHT * catalog.has_genre(quality.name),
                )
            )
        else:
            terms.append(
                (
                    f"tag:{quality.name}",
                    f"tagged {quality.name}",
                    sign * TAG_WEIGHT * catalog.has_tag(quality.name),
                )
            )
    return terms


class BaselineRanker:
    """Cosine similarity to the seeds, plus fixed-weight axis, genre and tag terms."""

    def __init__(self, dimensions: int = PCA_DIMENSIONS):
        self.dimensions = dimensions
        self._fit_catalog: Catalog | None = None
        self._fit: Fit | None = None

    def fit(self, catalog: Catalog) -> Fit:
        """The features fit on `catalog`, kept until another catalog is passed."""
        if self._fit is None or self._fit_catalog is not catalog:
            self._fit = Fit(catalog, self.dimensions)
            self._fit_catalog = catalog
        return self._fit

    def rank(self, preference: Preference, catalog: Catalog) -> list[Recommendation]:
        terms, scores, allowed = self.score_terms(preference, catalog)
        if len(terms) == 1 and not terms[0][2].any():
            # The seeds' features say nothing (they sit at the catalog mean)
            # and nothing is liked or disliked: return nothing, not the lowest ids.
            return []
        chosen = top_k(scores, allowed, catalog, preference.k)
        return [self.build(catalog, int(row), terms) for row in chosen]

    def score_terms(
        self, preference: Preference, catalog: Catalog
    ) -> tuple[list[tuple[str, str, np.ndarray]], np.ndarray, np.ndarray]:
        """Each score term per track, their sum, and which tracks may be shown."""
        preference.validate(catalog)
        fit = self.fit(catalog)
        seed_rows = [catalog.position[s] for s in preference.seeds]

        centre = fit.projected[seed_rows].mean(axis=0)
        norm = np.linalg.norm(centre)
        similarity = fit.unit @ (centre / norm) if norm else np.zeros(len(catalog))
        terms: list[tuple[str, str, np.ndarray]] = [
            ("similarity", "similar sound to the seed", SIMILARITY_WEIGHT * similarity)
        ]

        terms += quality_terms(preference, catalog, fit)
        scores = np.sum([values for _, _, values in terms], axis=0)
        return terms, scores, allowed_rows(preference, catalog)

    @staticmethod
    def build(catalog: Catalog, row: int, terms) -> Recommendation:
        parts = tuple(
            ScoreTerm(name, float(values[row]), text) for name, text, values in terms
        )
        ordered = sorted(parts, key=lambda t: -t.value)
        # Only terms that raised the score explain it; a track that nothing in
        # the query favours gets no explanation rather than an untrue one.
        explained = [t for t in ordered if t.value > 0][:MAX_EXPLANATIONS]
        frame = catalog.frame
        track_id = int(catalog.track_ids[row])
        return Recommendation(
            track_id=track_id,
            title=display_title(frame, row, track_id),
            artist=display_artist(frame, row),
            score=float(sum(t.value for t in parts)),
            terms=parts,
            explanations=tuple(t.text for t in explained),
        )
