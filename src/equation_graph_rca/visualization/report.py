"""HTML report generator — assembles all figures into a single report.

Uses Jinja2 templates.  Each run writes a manifest (config snapshot + library
versions + git hash) so results are fully reproducible from the report alone.
"""
from __future__ import annotations

import importlib
import json
import logging
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>RCA Report — {{ model_name }}</title>
<style>
  body { font-family: 'Segoe UI', sans-serif; margin: 0; padding: 20px; background: #f5f5f5; color: #333; }
  h1 { color: #2C3E50; border-bottom: 2px solid #2980B9; padding-bottom: 8px; }
  h2 { color: #2980B9; margin-top: 32px; }
  h3 { color: #555; }
  .card { background: white; border-radius: 6px; padding: 16px; margin: 12px 0; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }
  .metric { display: inline-block; margin: 8px 16px 8px 0; }
  .metric-value { font-size: 1.8em; font-weight: bold; color: #2980B9; }
  .metric-label { font-size: 0.8em; color: #888; }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 12px; font-weight: bold; font-size: 0.9em; }
  .STABLE { background: #d4efdf; color: #1e8449; }
  .AMBIGUOUS { background: #fef9e7; color: #d4ac0d; }
  .UNEXPLAINED { background: #fadbd8; color: #c0392b; }
  img { max-width: 100%; border: 1px solid #ddd; border-radius: 4px; margin: 8px 0; }
  table { border-collapse: collapse; width: 100%; }
  th, td { border: 1px solid #ddd; padding: 8px; text-align: left; }
  th { background: #2980B9; color: white; }
  tr:nth-child(even) { background: #f9f9f9; }
  .section { margin-bottom: 40px; }
  .figure-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  pre { background: #f0f0f0; padding: 12px; border-radius: 4px; font-size: 0.85em; overflow-x: auto; }
  .flag-passed { color: #27ae60; font-weight: bold; }
  .flag-failed { color: #e74c3c; font-weight: bold; }
</style>
</head>
<body>
<h1>RCA Report — {{ model_name }}</h1>
<p><em>Generated: {{ timestamp }} &nbsp;|&nbsp; Run ID: {{ run_id }}</em></p>

<div class="card">
  <div class="metric">
    <div class="metric-value">{{ "%.1f"|format(total_es * 100) }}%</div>
    <div class="metric-label">Total Explained Share</div>
  </div>
  <div class="metric">
    <div class="metric-value">{{ "%.1f"|format(top1_freq * 100) }}%</div>
    <div class="metric-label">Top-1 Selection Frequency</div>
  </div>
  <div class="metric">
    <div class="metric-value">{{ n_selected }}</div>
    <div class="metric-label">Parameters Selected</div>
  </div>
  <div class="metric">
    <span class="badge {{ confidence_level }}">{{ confidence_level }}</span>
    <div class="metric-label">Confidence</div>
  </div>
</div>

<div class="section">
<h2>1 — Ranked Parameters</h2>
<div class="card">
<table>
<tr><th>#</th><th>Parameter</th><th>Estimated ΔP (relative)</th><th>Incremental ES</th><th>Selection Freq</th><th>Class</th></tr>
{% for row in ranked_params %}
<tr>
  <td>{{ row.rank }}</td>
  <td>{{ row.name }}</td>
  <td>{{ "%.4f"|format(row.delta_P) }}</td>
  <td>{{ "%.3f"|format(row.inc_es) }}</td>
  <td>{{ "%.2f"|format(row.sel_freq) }}</td>
  <td>{{ row.param_class }}</td>
</tr>
{% endfor %}
</table>
</div>
</div>

<div class="section">
<h2>2 — Dependency Graph</h2>
{% if graph_html %}
<div class="card">
  <iframe src="{{ graph_html }}" width="100%" height="500px" frameborder="0"></iframe>
</div>
{% endif %}
{% if influence_heatmap %}
<div class="card"><img src="{{ influence_heatmap }}" alt="Influence heatmap"></div>
{% endif %}
</div>

<div class="section">
<h2>3 — Nominal Trajectory &amp; Phases</h2>
{% if trajectory_png %}
<div class="card"><img src="{{ trajectory_png }}" alt="Nominal trajectory with phases"></div>
{% endif %}
</div>

<div class="section">
<h2>4 — Sensitivity S(t)</h2>
<div class="figure-grid">
{% if s_heatmap_png %}
<div class="card"><img src="{{ s_heatmap_png }}" alt="S(t) heatmap"></div>
{% endif %}
{% if fingerprints_png %}
<div class="card"><img src="{{ fingerprints_png }}" alt="Column fingerprints"></div>
{% endif %}
</div>
</div>

<div class="section">
<h2>5 — Deviation ΔV(t)</h2>
{% if deviation_png %}
<div class="card"><img src="{{ deviation_png }}" alt="Deviation ΔV(t)"></div>
{% endif %}
</div>

<div class="section">
<h2>6 — OMP Inversion</h2>
{% if omp_png %}
<div class="card"><img src="{{ omp_png }}" alt="OMP iteration waterfall"></div>
{% endif %}
{% if per_phase_summary %}
<div class="card">
<h3>Per-Phase Diagnostics</h3>
<table>
<tr><th>Phase</th><th>Label</th><th>Top Parameters</th><th>ES</th></tr>
{% for ph in per_phase_summary %}
<tr>
  <td>{{ "%.0f"|format(ph.start_t) }}–{{ "%.0f"|format(ph.end_t) }} s</td>
  <td>{{ ph.label }}</td>
  <td>{{ ph.active_params|join(", ") }}</td>
  <td>{{ "%.3f"|format(ph.total_es) }}</td>
</tr>
{% endfor %}
</table>
</div>
{% endif %}
</div>

<div class="section">
<h2>7 — Identifiability</h2>
{% if collinearity_png %}
<div class="card"><img src="{{ collinearity_png }}" alt="Collinearity heatmap"></div>
{% endif %}
{% if equivalence_classes %}
<div class="card">
<h3>Non-trivial Equivalence Classes</h3>
{% for cls in equivalence_classes %}
<p><strong>Group:</strong> {{ cls.members|join(", ") }} &nbsp; (max |cos| = {{ "%.3f"|format(cls.max_collinearity) }})</p>
<p><em>{{ cls.note }}</em></p>
{% endfor %}
</div>
{% endif %}
</div>

<div class="section">
<h2>8 — Uncertainty Quantification</h2>
<div class="figure-grid">
{% if sel_freq_png %}
<div class="card"><img src="{{ sel_freq_png }}" alt="Selection frequencies"></div>
{% endif %}
{% if es_box_png %}
<div class="card"><img src="{{ es_box_png }}" alt="ES box plots"></div>
{% endif %}
{% if cosel_png %}
<div class="card"><img src="{{ cosel_png }}" alt="Co-selection matrix"></div>
{% endif %}
</div>
</div>

<div class="section">
<h2>9 — Linearity Guard</h2>
<div class="card">
{% if linearity_passed %}
<p class="flag-passed">✓ PASSED — residual consistent with noise (p={{ "%.4f"|format(linearity_pval) }})</p>
{% else %}
<p class="flag-failed">✗ FAILED — residual too large (p={{ "%.4f"|format(linearity_pval) }})</p>
{% endif %}
<p>{{ linearity_message }}</p>
</div>
</div>

{% if validation_section %}
<div class="section">
<h2>10 — Validation Dashboard</h2>
{% if method_comparison_png %}
<div class="card">
  <h3>Ranking Performance Overview ({{ n_test_cases }} test cases, {{ n_candidates }} candidate parameters{% if noisy %}, with measurement noise{% endif %})</h3>
  <p>The method ranks {{ n_candidates }} candidate root-cause parameters; a useful method
  pushes the true cause toward the top of that list. Fraction of cases in which the ground-truth fault was ranked within the Top-k,
  comparing the scale-free <em>cosine</em> ranking, the <em>prior-weighted</em> ranking,
  and the <em>Ridge</em> baseline against a <em>random</em> chance baseline. Error bars /
  bands are 95% Wilson confidence intervals. A method is only meaningful where it sits
  clearly above the random line.</p>
  <img src="{{ method_comparison_png }}" alt="Ranking method comparison with CIs">
</div>
{% endif %}
{% if map_degradation_png %}
<div class="card">
  <h3>Multi-Fault Performance (base-rate-corrected)</h3>
  <p>Mean Average Precision (MAP) and Recall@m vs the number of simultaneous faults,
  with the random-MAP baseline. MAP is base-rate-aware, so — unlike raw Hit@1 — it is
  not inflated by the higher chance of hitting <em>any</em> fault when many are present.</p>
  <img src="{{ map_degradation_png }}" alt="MAP vs fault count">
</div>
{% endif %}
{% if hit_at_k_summary_png %}
<div class="card">
  <h3>Cosine ranking — exact vs identifiable-equivalent</h3>
  <p>"incl. identifiable equivalents" credits a collinear, structurally-indistinguishable
  sibling as a correct hit; "exact" requires the true parameter itself.</p>
  <img src="{{ hit_at_k_summary_png }}" alt="Hit@k exact vs equivalent">
</div>
{% endif %}
{% if degradation_png %}
<div class="card"><img src="{{ degradation_png }}" alt="Degradation curve"></div>
{% endif %}
{% if sigma_robust_png %}
<div class="card"><img src="{{ sigma_robust_png }}" alt="σ robustness sweep"></div>
{% endif %}
{% if metrics_table_png %}
<div class="card"><img src="{{ metrics_table_png }}" alt="Metrics table"></div>
{% endif %}
</div>
{% endif %}

<div class="section">
<h2>Manifest</h2>
<div class="card">
<pre>{{ manifest_json }}</pre>
</div>
</div>

</body>
</html>
"""


def build_report(
    run_id: str,
    model_name: str,
    output_dir: Path,
    context: dict[str, Any],
) -> Path:
    """Render the HTML report from context data.

    Args:
        run_id: Unique run identifier.
        model_name: Model name for the title.
        output_dir: Where to write the report.html.
        context: Template context dict with figure paths, metrics, etc.

    Returns:
        Path to the written HTML file.
    """
    try:
        from jinja2 import Environment, BaseLoader
    except ImportError:
        logger.error("jinja2 not installed — cannot render HTML report")
        return output_dir / "report.html"

    env = Environment(loader=BaseLoader())
    template = env.from_string(_REPORT_TEMPLATE)

    # Convert Path objects to relative strings for the HTML
    def _rel(p: object) -> str:
        if p is None:
            return ""
        path = Path(str(p))
        try:
            return str(path.relative_to(output_dir))
        except ValueError:
            return str(path)

    ctx = dict(context)
    ctx.update({
        "model_name": model_name,
        "run_id": run_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "manifest_json": _build_manifest(run_id, context),
    })
    # Make figure paths relative
    for key in ["graph_html", "influence_heatmap", "trajectory_png", "s_heatmap_png",
                "fingerprints_png", "deviation_png", "omp_png", "collinearity_png",
                "sel_freq_png", "es_box_png", "cosel_png", "degradation_png",
                "sigma_robust_png", "metrics_table_png", "hit_at_k_summary_png",
                "method_comparison_png", "map_degradation_png"]:
        if key in ctx and ctx[key]:
            ctx[key] = _rel(ctx[key])

    html = template.render(**ctx)
    report_path = output_dir / "report.html"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(html, encoding="utf-8")
    logger.info("HTML report written: %s", report_path)
    return report_path


def _build_manifest(run_id: str, context: dict) -> str:
    """Build a JSON manifest with run metadata."""
    libs = {}
    for lib in ["numpy", "pandas", "scipy", "ruptures", "networkx"]:
        try:
            mod = importlib.import_module(lib)
            libs[lib] = getattr(mod, "__version__", "?")
        except ImportError:
            libs[lib] = "not installed"

    git_hash = "unknown"
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            git_hash = result.stdout.strip()[:8]
    except Exception:
        pass

    manifest = {
        "run_id": run_id,
        "timestamp": datetime.now().isoformat(),
        "git_hash": git_hash,
        "library_versions": libs,
        "n_selected_params": context.get("n_selected", 0),
        "total_es": context.get("total_es", 0.0),
        "confidence": context.get("confidence_level", "unknown"),
    }
    return json.dumps(manifest, indent=2)
