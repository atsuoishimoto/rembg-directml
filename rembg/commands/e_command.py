import sys

import click

from ..winml import download_eps, epcatalog_available, list_eps


@click.command(  # type: ignore
    name="e",
    help="manage Windows ML execution providers",
)
@click.option(
    "--list",
    "list_only",
    is_flag=True,
    help="list execution providers without downloading",
)
def e_command(list_only: bool) -> None:
    """
    Download or list Windows ML execution providers
    """
    if not epcatalog_available() or list_eps() is None:
        print(
            "The Windows ML execution provider catalog is not available.",
            file=sys.stderr,
        )
        print("Please install rembg with Windows ML support:", file=sys.stderr)
        print(file=sys.stderr)
        print('    pip install "rembg[winml,cli]"', file=sys.stderr)
        sys.exit(1)

    if not list_only:
        download_eps()

    for name, version, ready_state in list_eps():
        version = f" v{version}" if version else ""
        print(f"{name}{version}: {ready_state}")
