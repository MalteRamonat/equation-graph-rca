"""OpenModelica interface via OMPython ZMQ session.

Reused from Sim2DBN/src/ompython_interface.py with import paths updated to
the new package structure.  Only OMC is supported — FMU backends fail on
fluid model IF97 initialisation.

Variable extraction strategy
-----------------------------
All scalar variable metadata (including parameters) comes from parsing the
dumpXMLDAE XML, which contains three variable groups:

  orderedVariables  — unknowns: continuousState, continuous, discrete
  knownVariables    — parameters (variability=parameter), constants,
                      and calculated medium properties
  aliasVariables    — aliases not used for graph construction

Equation adjacency
------------------
dumpXMLDAE equation elements contain the raw equation text.  Variable names
are identified by regex-searching the text against the known variable list.
The matchingAlgorithm/solvedIn entries record which variable is the designated
"solved" output of each equation.
"""
from __future__ import annotations

import logging
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import pandas as pd

logger = logging.getLogger(__name__)

try:
    from OMPython import OMCSessionZMQ
except ImportError:
    OMCSessionZMQ = None  # type: ignore[assignment,misc]

if TYPE_CHECKING:
    from OMPython import OMCSessionZMQ as _OMCSessionZMQ


@dataclass
class OMCVariable:
    """Metadata for one scalar variable from the dumpXMLDAE variable sections."""

    name: str
    variability: str     # 'parameter', 'constant', 'continuous', 'discrete'
    direction: str       # 'none', 'input', 'output'
    type_name: str       # 'Real', 'Integer', 'Boolean', etc.
    initial_value: Optional[str]
    comment: str


@dataclass
class OMCEquation:
    """One equation entry from dumpXMLDAE, with its participating variable names."""

    eq_id: int
    variable_names: list[str]
    text: str = ""
    solved_var: Optional[str] = None


@dataclass
class AdjacencyData:
    """Bipartite adjacency between variables and equations."""

    var_to_equations: dict[str, list[int]] = field(default_factory=dict)
    equation_to_vars: dict[int, list[str]] = field(default_factory=dict)


@dataclass
class OMCData:
    """Aggregated output from the full OMC extraction pipeline."""

    variables: list[OMCVariable]
    equations: list[OMCEquation]
    adjacency: AdjacencyData
    var_by_name: dict[str, OMCVariable] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.var_by_name:
            self.var_by_name = {v.name: v for v in self.variables}


@dataclass
class OMCSimulationResult:
    """Result of an OMC simulate() call."""

    success: bool
    data: Optional[pd.DataFrame]
    messages: str


# ---------------------------------------------------------------------------
# Session management
# ---------------------------------------------------------------------------

def create_omc_session() -> Optional["_OMCSessionZMQ"]:
    """Start an OMC ZMQ session.

    Tries OPENMODELICAHOME env var first; falls back to D:\\Modelica.

    Returns:
        Active OMCSessionZMQ, or None if OMC cannot be started.
    """
    if OMCSessionZMQ is None:
        logger.warning("OMPython not installed — OMC unavailable")
        return None

    try:
        return OMCSessionZMQ()
    except Exception:
        pass

    if not os.environ.get("OPENMODELICAHOME"):
        os.environ["OPENMODELICAHOME"] = r"D:\Modelica"
    try:
        return OMCSessionZMQ()
    except Exception:
        logger.error("Could not start OMC session")
        return None


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_model(session: "_OMCSessionZMQ", mo_path: Path) -> bool:
    """Load Modelica Standard Library then the .mo file.

    Args:
        session: Active OMCSessionZMQ.
        mo_path: Absolute path to the .mo model file.

    Returns:
        True on success.
    """
    session.sendExpression("loadModel(Modelica)")
    errors = session.sendExpression("getErrorString()")
    if errors and "Error" in str(errors):
        logger.error("MSL load error: %s", errors)
        return False

    mo_str = str(mo_path).replace("\\", "/")
    ok = session.sendExpression(f'loadFile("{mo_str}")')
    errors = session.sendExpression("getErrorString()")
    if errors and "Error" in str(errors):
        logger.error("Model load error: %s", errors)
        return False
    return bool(ok)


# ---------------------------------------------------------------------------
# dumpXMLDAE call
# ---------------------------------------------------------------------------

def extract_dae_xml(
    session: "_OMCSessionZMQ",
    model_name: str,
    output_dir: Path,
) -> Optional[Path]:
    """Call dumpXMLDAE and return the path to the generated XML file.

    Args:
        session: Active OMCSessionZMQ with model loaded.
        model_name: Unqualified class name.
        output_dir: Directory used as OMC working dir (XML lands here).

    Returns:
        Absolute Path to the XML file, or None on failure.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_str = str(output_dir).replace("\\", "/")
    session.sendExpression(f'cd("{out_str}")')

    result = session.sendExpression(
        f"dumpXMLDAE({model_name}, addSolvingInfo=true)",
        parsed=False,
    )
    errors = session.sendExpression("getErrorString()")
    if errors and "Error" in str(errors):
        logger.error("dumpXMLDAE error: %s", errors)
        return None

    result_str = str(result)
    m = re.search(r'"([^"]+\.xml)"', result_str)
    if m:
        xml_path = Path(m.group(1))
        if xml_path.exists():
            return xml_path

    xml_path_str = result_str.strip().strip("()").split(",")[-1].strip().strip('"').strip("'")
    xml_path = Path(xml_path_str)
    if xml_path.exists():
        return xml_path

    candidate = output_dir / xml_path.name
    if candidate.exists():
        return candidate

    return None


# ---------------------------------------------------------------------------
# XML parsing — variables + equations + adjacency
# ---------------------------------------------------------------------------

_VAR_VARIABILITY_MAP = {
    "continuousState": "continuous",
    "continuous":      "continuous",
    "discrete":        "discrete",
    "parameter":       "parameter",
    "constant":        "constant",
}


def _vars_in_text(eq_text: str, sorted_names: list[str]) -> list[str]:
    """Return variable names from sorted_names that appear in eq_text.

    Names checked longest-first to avoid short prefixes shadowing longer names.
    """
    found = []
    for name in sorted_names:
        pattern = r"(?<![.\w])" + re.escape(name) + r"(?![.\w\[])"
        if re.search(pattern, eq_text):
            found.append(name)
    return found


def parse_dae_xml(xml_path: Path) -> tuple[list[OMCVariable], list[OMCEquation], AdjacencyData]:
    """Parse a dumpXMLDAE XML file into variables, equations, and adjacency.

    Args:
        xml_path: Path to the XML produced by dumpXMLDAE.

    Returns:
        Tuple of (variables, equations, adjacency_data).
    """
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    variables: list[OMCVariable] = []
    var_id_to_name: dict[int, str] = {}

    for group_tag in ("orderedVariables", "knownVariables"):
        for sv in root.findall(f".//{group_tag}/variablesList/variable"):
            vid = sv.get("id")
            name = sv.get("name", "")
            if not name:
                continue
            raw_varb = sv.get("variability", "")
            variability = _VAR_VARIABILITY_MAP.get(raw_varb, "continuous")
            direction = sv.get("direction", "none") or "none"
            type_name = sv.get("type", "Real") or "Real"
            comment = sv.get("comment", "") or ""

            # Extract parameter value from <bindExpression string="..."/> child
            initial_value: Optional[str] = None
            bind_elem = sv.find("bindExpression")
            if bind_elem is not None:
                initial_value = bind_elem.get("string") or None
            # Also check direct attribute (older OMC versions)
            if initial_value is None:
                initial_value = sv.get("initialValue") or sv.get("start") or None

            variables.append(OMCVariable(
                name=name,
                variability=variability,
                direction=direction,
                type_name=type_name,
                initial_value=initial_value,
                comment=comment,
            ))
            if vid:
                var_id_to_name[int(vid)] = name

    all_names_sorted = sorted((v.name for v in variables), key=lambda x: -len(x))

    eq_id_to_solved_var: dict[int, str] = {}
    for si in root.findall(".//matchingAlgorithm/solvedIn"):
        vid_str = si.get("variableId")
        eid_str = si.get("equationId")
        if vid_str and eid_str:
            vid = int(vid_str)
            eid = int(eid_str)
            if vid in var_id_to_name:
                eq_id_to_solved_var[eid] = var_id_to_name[vid]

    equations: list[OMCEquation] = []
    adjacency = AdjacencyData()

    def _process_eq_section(section_tag: str) -> None:
        section = root.find(section_tag)
        if section is None:
            return
        for eq_elem in section:
            eid_str = eq_elem.get("id")
            if not eid_str:
                continue
            try:
                eq_id = int(eid_str)
            except ValueError:
                continue
            eq_text = (eq_elem.text or "").strip()
            var_names = _vars_in_text(eq_text, all_names_sorted)
            eq = OMCEquation(
                eq_id=eq_id,
                variable_names=var_names,
                text=eq_text,
                solved_var=eq_id_to_solved_var.get(eq_id),
            )
            equations.append(eq)
            adjacency.equation_to_vars[eq_id] = var_names
            for vn in var_names:
                adjacency.var_to_equations.setdefault(vn, []).append(eq_id)

    _process_eq_section("equations")
    _process_eq_section("simpleEquations")

    return variables, equations, adjacency


# ---------------------------------------------------------------------------
# Top-level entry point
# ---------------------------------------------------------------------------

def get_omc_data(
    mo_path: Path,
    model_name: str,
    output_dir: Path,
) -> Optional[OMCData]:
    """Full OMPython pipeline: session → load → dumpXMLDAE → parse.

    Args:
        mo_path: Path to the .mo model file.
        model_name: Unqualified Modelica class name.
        output_dir: Directory for intermediate XML output.

    Returns:
        OMCData on success, None if any step fails.
    """
    session = create_omc_session()
    if session is None:
        return None

    try:
        if not load_model(session, mo_path):
            return None
        xml_path = extract_dae_xml(session, model_name, output_dir)
        if xml_path is None:
            return None
        variables, equations, adjacency = parse_dae_xml(xml_path)
        if not variables:
            return None
        return OMCData(variables=variables, equations=equations, adjacency=adjacency)
    except Exception:
        logger.exception("get_omc_data failed")
        return None
    finally:
        try:
            session.sendExpression("quit()")
        except Exception:
            pass


# ---------------------------------------------------------------------------
# OMC simulation
# ---------------------------------------------------------------------------

def simulate_model(
    session: "_OMCSessionZMQ",
    model_name: str,
    output_dir: Path,
    start_time: float = 0.0,
    stop_time: float = 200.0,
    number_of_intervals: int = 400,
    tolerance: float = 1e-5,
    start_values: Optional[dict[str, float]] = None,
) -> OMCSimulationResult:
    """Run an OMC simulation and return results as a time-indexed DataFrame.

    Args:
        session: Active OMCSessionZMQ with the model already loaded.
        model_name: Unqualified Modelica class name.
        output_dir: Directory where the result CSV will be written.
        start_time: Simulation start time in seconds.
        stop_time: Simulation stop time in seconds.
        number_of_intervals: Number of output intervals.
        tolerance: ODE solver tolerance.
        start_values: Optional parameter overrides, e.g. {"pipe1.diameter": 0.05}.

    Returns:
        OMCSimulationResult with success flag, DataFrame, and raw messages.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    out_str = str(output_dir).replace("\\", "/")
    session.sendExpression(f'cd("{out_str}")')

    sim_expr = (
        f"simulate({model_name}"
        f", startTime={start_time}"
        f", stopTime={stop_time}"
        f", numberOfIntervals={number_of_intervals}"
        f", tolerance={tolerance}"
        f', outputFormat="csv"'
    )
    if start_values:
        override_str = ",".join(f"{k}={v}" for k, v in start_values.items())
        sim_expr += f', simflags="-override={override_str}"'
    sim_expr += ")"

    result = session.sendExpression(sim_expr, parsed=False)
    messages = str(session.sendExpression("getErrorString()") or "")

    if "Error" in messages:
        return OMCSimulationResult(success=False, data=None, messages=messages)

    result_str = str(result)
    m = re.search(r'resultFile\s*=\s*"([^"]+)"', result_str)
    if not m:
        return OMCSimulationResult(success=False, data=None, messages=messages)

    csv_path = Path(m.group(1))
    if not csv_path.exists():
        csv_path = output_dir / csv_path.name
    if not csv_path.exists():
        return OMCSimulationResult(success=False, data=None, messages=messages)

    try:
        df = pd.read_csv(str(csv_path)).set_index("time")
    except Exception as exc:
        return OMCSimulationResult(success=False, data=None, messages=str(exc))

    return OMCSimulationResult(success=True, data=df, messages=messages)


def run_simulation(
    mo_path: Path,
    model_name: str,
    output_dir: Path,
    start_time: float = 0.0,
    stop_time: float = 200.0,
    number_of_intervals: int = 400,
    tolerance: float = 1e-5,
    start_values: Optional[dict[str, float]] = None,
) -> OMCSimulationResult:
    """Convenience wrapper: open session, load, simulate, quit.

    Args:
        mo_path: Path to the .mo model file.
        model_name: Unqualified Modelica class name.
        output_dir: Output directory for CSV results.
        start_time: Simulation start time.
        stop_time: Simulation stop time.
        number_of_intervals: Number of output intervals.
        tolerance: ODE solver tolerance.
        start_values: Optional parameter overrides.

    Returns:
        OMCSimulationResult.
    """
    session = create_omc_session()
    if session is None:
        return OMCSimulationResult(success=False, data=None, messages="OMC session unavailable")

    try:
        if not load_model(session, mo_path):
            return OMCSimulationResult(success=False, data=None, messages="Model load failed")
        return simulate_model(
            session, model_name, output_dir,
            start_time=start_time,
            stop_time=stop_time,
            number_of_intervals=number_of_intervals,
            tolerance=tolerance,
            start_values=start_values,
        )
    finally:
        try:
            session.sendExpression("quit()")
        except Exception:
            pass
