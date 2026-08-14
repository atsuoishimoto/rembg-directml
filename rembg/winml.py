import functools
import glob
import hashlib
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

# (name, version) of the providers register_eps() actually registered; the
# compiled-model cache key is derived from this set.
_registered_eps: list[tuple[str, str]] = []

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
                    _registered_eps.append((ep.name, ep.version))
            except Exception as e:
                print(
                    f"Skipping execution provider {ep.name}: {e}",
                    file=sys.stderr,
                )


def get_compiled_model(model_path: str) -> str:
    """Return a version of model_path compiled for the registered EPs.

    Some execution providers (e.g. NVIDIA TensorRT-RTX) compile the model on
    every session creation, which can take minutes for large models. This
    compiles the model once with the same MAX_PERFORMANCE selection policy the
    runtime uses and caches the result next to the model, keyed by the set of
    registered providers so a provider update triggers a recompile. The cache
    is machine specific (it depends on the installed providers and drivers).

    Returns the original path when Windows ML is unavailable, no providers are
    registered, or compilation fails or produces nothing for the selected
    provider; the last case is remembered in a marker file so it is not
    retried on every process start.
    """
    if not (_winml_available and winml_ort_installed()):
        return model_path

    register_eps()
    if not _registered_eps:
        return model_path

    key = hashlib.sha256(
        "\n".join(f"{name}={version}" for name, version in sorted(_registered_eps)).encode()
    ).hexdigest()[:16]

    root, _ = os.path.splitext(model_path)
    compiled_path = f"{root}.compiled-{key}.onnx"
    skip_path = f"{root}.compiled-{key}.skip"

    if os.path.exists(compiled_path):
        return compiled_path
    if os.path.exists(skip_path):
        return model_path

    # The provider set changed; caches for the old set can never be used again.
    for old in glob.glob(f"{glob.escape(root)}.compiled-*"):
        try:
            os.remove(old)
        except OSError:
            pass

    print(
        f"Compiling {os.path.basename(model_path)} for Windows ML"
        " (one-time, may take minutes) ...",
        file=sys.stderr,
    )
    tmp_path = compiled_path + ".tmp"
    try:
        sess_opts = ort.SessionOptions()
        sess_opts.set_provider_selection_policy(
            ort.OrtExecutionProviderDevicePolicy.MAX_PERFORMANCE
        )
        compiler = ort.ModelCompiler(
            sess_opts,
            model_path,
            embed_compiled_data_into_model=True,
            flags=ort.OrtCompileApiFlags.ERROR_IF_NO_NODES_COMPILED,
        )
        compiler.compile_to_file(tmp_path)
        os.replace(tmp_path, compiled_path)
        return compiled_path
    except Exception as e:
        print(f"Compilation failed, using the model as-is: {e}", file=sys.stderr)
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        try:
            with open(skip_path, "w") as f:
                f.write(f"{e}\n")
        except OSError:
            pass
        return model_path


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
