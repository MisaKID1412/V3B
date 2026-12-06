from abc import abstractmethod
from dataclasses import dataclass
from random import Random
from typing import Iterable, Optional, Protocol, Sequence, TypeVar


RoomEvidence = TypeVar("RoomEvidence", contravariant=True)


@dataclass(frozen=True)
class RoomCandidate:
    room_id: str
    design_id: str
    room_type: Optional[str]
    corner_count: int
    floor_area_m2: float
    floor_vertices: tuple[tuple[float, float, float], ...]


@dataclass(frozen=True)
class CoverageRequirements:
    named_type_cumulative_fraction: float = 0.5
    require_another_named_type: bool = True
    corner_bin_upper_bounds: tuple[int, int] = (4, 8)
    floor_area_quantiles: tuple[float, float] = (1 / 3, 2 / 3)
    minimum_designs: int = 10
    require_same_design_pair: bool = True


class RoomSelectionProtocol(Protocol[RoomEvidence]):
    @abstractmethod
    def validate_paired_rgb_semantics_pose_and_enclosing_planes(
        self, evidence: RoomEvidence
    ) -> bool:
        ...

    @abstractmethod
    def describe_validated_floor_polygon(self, evidence: RoomEvidence) -> RoomCandidate:
        ...

    @abstractmethod
    def select_rooms(
        self,
        evidence: Iterable[RoomEvidence],
        rng: Random,
        coverage: CoverageRequirements = CoverageRequirements(),
    ) -> Sequence[str]:
        """Validate the evidence and derive area and corner count from each floor polygon.

        Order candidates by CAD geometry and room type independently of identifiers.
        Determine frequent types by cumulative label frequency within the
        eligible pool. Cover their types, an additional named type, and
        each corner and area bin. Rooms without a type label are eligible.

        Draw uniform subsets at the coverage lower bound without replacement
        and return the first subset that meets every coverage requirement.
        """
        ...
