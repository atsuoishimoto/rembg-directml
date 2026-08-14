import click

from ..bg import download_models


@click.command(  # type: ignore
    name="d",
    help="download models",
)
@click.option(
    "--winml-compile",
    is_flag=True,
    help="compile models for Windows ML after download (one-time, may take minutes per model)",
)
@click.argument("models", nargs=-1)
def d_command(models: tuple[str, ...], winml_compile: bool) -> None:
    """
    Download models
    """
    download_models(models, winml_compile=winml_compile)
