import functools
import importlib.metadata
import os
import sys

import onnxruntime as ort

try:
    from windowsml import EpCatalog, EpReadyState

    _winml_available = True
except ImportError:
    _winml_available = False


@functools.cache
def winml_ort_installed() -> bool:
    """Whether onnxruntime-windowsml (a separate package from windowsml) is installed."""
    try:
        importlib.metadata.distribution("onnxruntime-windowsml")
        return True
    except importlib.metadata.PackageNotFoundError:
        return False

_winml_eps_registered = False

def register_eps() -> None:
    """Register installed Windows ML execution providers with onnxruntime.

    Only providers already installed on the device are registered; downloading
    missing ones can take minutes, so it only happens on explicit request (see
    download_eps).
    """

    global _winml_eps_registered
    if _winml_eps_registered:
        return

    _winml_eps_registered = True

    if not _winml_available:
        return

    with EpCatalog() as catalog:
        for ep in catalog.find_all_providers():
            if ep.ready_state == EpReadyState.NotPresent:
                continue
            # Registration can fail, e.g. WebGPU reports a relative library
            # path that onnxruntime cannot resolve. Skip such providers.
            try:
                ep.ensure_ready()
                if os.path.isabs(ep.library_path):
                    ort.register_execution_provider_library(ep.name, ep.library_path)
            except Exception as e:
                print(
                    f"Skipping execution provider {ep.name}: {e}",
                    file=sys.stderr,
                )


def list_eps():
    """List Windows ML execution providers available to this device.

    Returns a list of (name, version, ready_state) tuples, or None if the
    windowsml package is not installed.
    """
    if not _winml_available:
        return None

    with EpCatalog() as catalog:
        return [
            (ep.name, ep.version, ep.ready_state.name)
            for ep in catalog.find_all_providers()
        ]


def download_eps() -> None:
    """Download Windows ML execution providers that are not yet installed."""
    if not _winml_available:
        return

    with EpCatalog() as catalog:
        for ep in catalog.find_all_providers():
            if ep.ready_state != EpReadyState.NotPresent:
                continue
            print(f"Downloading {ep.name} ...")
            try:
                ep.ensure_ready()
                print(f"Downloading {ep.name} ... done")
            except OSError as e:
                print(f"Downloading {ep.name} ... failed: {e}")
