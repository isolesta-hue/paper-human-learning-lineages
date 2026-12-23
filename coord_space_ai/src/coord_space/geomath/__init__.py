r"""Step 5.7: 순수 좌표계 기하 수학·과학 사고 엔진 (`coord_space.geomath`).

0% Attention · 0% Softmax · 0% 외부 계산기(`eval`/`sympy` 미사용) · 100% 연속 좌표계 + 무한 오선지 로그-위상 입자 + 자율 과학 시뮬레이션 월드.
"""

from .coord_table_and_lift import (
    CoordTableBoard,
    FeynmanSpecialProbeSolver,
    SolidGeometryArchimedesSolver,
    ThetaLiftWordSolver,
    normalize_korean_flat_powers,
)
from .geo_particles_and_board import (
    ContinuousGoBoard,
    GeoBoardSnapshot,
    GeoExprNode,
    InfiniteStaffParticle,
    geo_abs_distance,
    geo_area_scale,
    geo_power_rotor,
    geo_translate,
    geo_unit_circle,
    parse_geo_expr,
)
from .dream_play_lab import DiscoveredLaw, HelixDreamPlayLab, VerifiedSchemaEntry
from .euclidean_and_college_math_board import EuclideanAndCollegeMathBoard
from .helix_geo_math_reasoner import GeoMathResult, HelixGeoMathReasoner
from .hole_decomposer import CoordinateLogosRealizer, HelixHoleDecomposer, HoleBox, HoleDecompositionTrace
from .universal_math_prose_parser import UniversalMathProseEncoder
from .helix_science_world import (
    ChemistryKineticsWorld,
    CircuitRelaxationWorld,
    DiffusionCAWorld,
    HelixScienceWorld,
    MechanicsPhaseWorld,
    ScienceWorldResult,
    WaveOpticsWorld,
    WorldParticle,
    compute_formula_molar_mass,
    parse_chemical_formula_counts,
)

__all__ = [
    "InfiniteStaffParticle",
    "GeoExprNode",
    "GeoBoardSnapshot",
    "ContinuousGoBoard",
    "CoordTableBoard",
    "ThetaLiftWordSolver",
    "FeynmanSpecialProbeSolver",
    "SolidGeometryArchimedesSolver",
    "normalize_korean_flat_powers",
    "GeoMathResult",
    "HelixGeoMathReasoner",
    "EuclideanAndCollegeMathBoard",
    "HoleBox",
    "HoleDecompositionTrace",
    "CoordinateLogosRealizer",
    "HelixHoleDecomposer",
    "UniversalMathProseEncoder",
    "DiscoveredLaw",
    "VerifiedSchemaEntry",
    "HelixDreamPlayLab",
    "WorldParticle",
    "ScienceWorldResult",
    "MechanicsPhaseWorld",
    "CircuitRelaxationWorld",
    "DiffusionCAWorld",
    "ChemistryKineticsWorld",
    "WaveOpticsWorld",
    "HelixScienceWorld",
    "parse_chemical_formula_counts",
    "compute_formula_molar_mass",
    "geo_translate",
    "geo_area_scale",
    "geo_power_rotor",
    "geo_abs_distance",
    "geo_unit_circle",
    "parse_geo_expr",
]
