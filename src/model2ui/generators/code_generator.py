"""
Code Generator
----------------
Takes the ModelInfo from the inspector and a chosen template, fills in
the Jinja2 placeholders with real data (feature names, model name), and
writes out a ready-to-run project folder: a React frontend + FastAPI backend.
"""

from pathlib import Path
import shutil
from jinja2 import Environment

from model2ui.introspection.model_inspector import ModelInfo

# JSX already uses {{ }} and { } natively for JS expressions, which collides
# with Jinja2's default syntax. So for .jsx files we use a custom Jinja2
# environment with different delimiters: [[ ]] instead of {{ }}, and
# [% %] instead of {% %}. Python files keep Jinja2's normal {{ }} syntax
# since .py files don't use curly braces the same way.
JSX_ENV = Environment(
    variable_start_string="[[",
    variable_end_string="]]",
    block_start_string="[%",
    block_end_string="%]",
)
PY_ENV = Environment()

TEMPLATES_DIR = Path(__file__).parent.parent / "templates"


def generate_app(model_info: ModelInfo, model_path: str, output_dir: str, model_name: str = "My Model"):
    """
    Generate a full app folder (frontend + backend) for the given model.

    model_info: the result of inspect_model()
    model_path: path to the original .pkl model file (gets copied into the output)
    output_dir: where to write the generated app
    model_name: a display name shown in the generated UI
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Only the classifier template exists in v1 -- regression/text/image
    # templates follow the same pattern and get added later.
    template_dir = TEMPLATES_DIR / "classifier_template"

    context = {
        "model_name": model_name,
        "feature_names": model_info.feature_names,
        "model_filename": Path(model_path).name,
    }

    # --- Generate frontend (uses JSX_ENV: [[ ]] delimiters, safe inside JSX) ---
    frontend_src = template_dir / "frontend" / "src" / "App.jsx"
    frontend_out_dir = output_path / "frontend" / "src"
    frontend_out_dir.mkdir(parents=True, exist_ok=True)
    _render_template_file(frontend_src, frontend_out_dir / "App.jsx", context, JSX_ENV)

    # --- Generate backend (uses normal Jinja2 {{ }} delimiters) ---
    backend_src = template_dir / "backend" / "main.py.j2"
    backend_out_dir = output_path / "backend"
    backend_out_dir.mkdir(parents=True, exist_ok=True)
    _render_template_file(backend_src, backend_out_dir / "main.py", context, PY_ENV)

    # Copy the actual trained model file into the backend folder so it can load it
    shutil.copy(model_path, backend_out_dir / Path(model_path).name)

    print(f"Generated app at: {output_path.resolve()}")
    print(f"  Frontend: {output_path}/frontend/src/App.jsx")
    print(f"  Backend:  {output_path}/backend/main.py")


def _render_template_file(template_path: Path, output_path: Path, context: dict, env: Environment):
    """Read a template file, fill in placeholders using the given Jinja2
    environment (different delimiters for .jsx vs .py files), write the result."""
    raw_text = template_path.read_text()
    rendered = env.from_string(raw_text).render(**context)
    output_path.write_text(rendered)
