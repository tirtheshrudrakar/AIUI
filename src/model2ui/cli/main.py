"""
CLI entry point for model2ui.

Usage:
    model2ui generate --model path/to/model.pkl --output my-app --name "Cancer Detector"
"""

import typer
from model2ui.introspection.model_inspector import inspect_model
from model2ui.generators.code_generator import generate_app

app = typer.Typer(help="Turn a trained ML model into a ready-to-run web app UI.")


@app.command()
def generate(
    model: str = typer.Option(..., "--model", "-m", help="Path to your trained .pkl model file"),
    output: str = typer.Option("generated-app", "--output", "-o", help="Folder to write the generated app into"),
    name: str = typer.Option("My Model", "--name", "-n", help="Display name shown in the generated UI"),
):
    """Generate a frontend + backend app from a trained model file."""
    typer.echo(f"Inspecting model: {model}")
    model_info = inspect_model(model)
    typer.echo(f"Detected: {model_info.model_type} with {model_info.num_features} features")

    if model_info.model_type != "classifier":
        typer.echo("Only classifier models are supported in v1. Regression support coming soon.")
        raise typer.Exit(code=1)

    generate_app(model_info, model_path=model, output_dir=output, model_name=name)
    typer.echo("Done! cd into the output folder to run your generated app.")


if __name__ == "__main__":
    app()
