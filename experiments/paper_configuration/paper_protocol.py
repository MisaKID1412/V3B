"""Evaluation protocol for appearance, admission, and material evidence."""

from abc import abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Protocol, Sequence


@dataclass(frozen=True)
class RoomAppearanceScore:
    room_id: str
    method: str
    metric: Literal["PSNR", "SSIM", "LPIPS", "MAE", "Dispersion"]
    value: float


@dataclass(frozen=True)
class AdmissionScore:
    room_id: str
    tier: Literal["mask", "depth", "surface", "full"]
    contamination: float
    coverage: float
    miss_rejection: float | None


@dataclass(frozen=True)
class MaterialPair:
    backend: str
    room_id: str
    instance_id: str
    trace_back_spi: float
    atlas_spi: float


@dataclass(frozen=True)
class PrototypeTrial:
    seed: int
    coefficient_multipliers: Mapping[str, float]
    source_by_instance: Mapping[str, str]
    paired_gain_by_instance: Mapping[str, float]


@dataclass(frozen=True)
class SurfaceScore:
    room_id: str
    surface_id: str
    surface_type: Literal["wall", "floor", "ceiling"]
    annotated_material_count: int
    predicted_material_count: int
    unordered_area_tv: float


class PaperEvaluationProtocol(Protocol):
    @abstractmethod
    def evaluate_directional_appearance(
        self, room_manifest: Path, prediction_manifest: Path, reference_manifest: Path
    ) -> Sequence[RoomAppearanceScore]:
        """Match each method's directional renderings to empty-room references.

        Use paired views and the prescribed scoring domain and render settings.
        Compute PSNR, SSIM, LPIPS, and RGB MAE per room. For methods with
        repeated estimates along the same rays, also report RGB dispersion.
        Weight rooms equally when aggregating the scores.
        """
        ...

    @abstractmethod
    def evaluate_admission(
        self, room_manifest: Path, observation_manifest: Path, threshold_settings: Path
    ) -> Sequence[AdmissionScore]:
        """Evaluate successive evidence tiers on one fixed set of rooms.

        Apply mask, depth, and surface tests in order before full admission.
        For height-normalized settings, scale length tolerances by the estimated
        room height and preserve the relative depth coefficient. Score retained
        atlas coverage, contamination, and rejection of mask-missed furniture.
        """
        ...

    @abstractmethod
    def select_material_cohort(
        self, instance_manifest: Path, prediction_manifest: Path, reference_manifest: Path
    ) -> Sequence[str]:
        """Keep instances with an independent reference for every strategy and estimator.

        Freeze predictions and references. Exclude the original source
        photograph and its aliases for each output, then intersect eligibility
        across the compared strategies and estimators.
        """
        ...

    @abstractmethod
    def compare_trace_back_with_atlas(
        self, cohort_manifest: Path, prediction_manifest: Path, reference_manifest: Path
    ) -> Sequence[MaterialPair]:
        """Pair fixed Atlas and Trace-Back outputs by material instance and backend.

        Resolve original exposure IDs for each Trace-Back source and the photos
        contributing to each Atlas crop. Exclude a prediction's sources from
        its references. Compute phase-insensitive similarity on the remaining
        references with equal photo weights. Average repeats, then source views.
        Use paired instance differences for wins and room means.
        """
        ...

    @abstractmethod
    def evaluate_coefficient_perturbations(
        self, candidate_manifest: Path, nominal_settings: Path, perturbation_schedule: Path,
        raw_prediction_manifest: Path, reference_manifest: Path
    ) -> Sequence[PrototypeTrial]:
        """Vary the 14 coefficients jointly according to the perturbation schedule.

        Rank the qualified candidates by appearance and detail. Apply the
        artifact replacement tests and obtain a prediction for the chosen
        source. Use the same reference protocol to pair each score with Raw.
        Record the selected sources and paired gains for every trial so the
        trial mean range and the per-instance bootstrap interval can be derived.
        """
        ...

    @abstractmethod
    def evaluate_surface_composition(
        self, surface_manifest: Path, prediction_manifest: Path, annotation_manifest: Path
    ) -> Sequence[SurfaceScore]:
        """Count labels and compare material areas inside the valid surface domain.

        Use frozen predictions and measured annotations. Match material area
        fractions without depending on label order. Report a surface's type
        from its geometry entry and keep each surface as one scoring unit.
        To evaluate purity sensitivity, hold the surface cohort fixed across
        runs and track which single-material walls split at every threshold.
        """
        ...
