import sys
from contextlib import redirect_stdout

from typer import Typer

from sglang_omni.utils.gpu_compat import apply_compile_cache_env_defaults

# note (0xtoward): Pin SGLang 1.0 compile cache defaults including SGLANG_JIT_CACHE_DIR before importing cli submodules.
apply_compile_cache_env_defaults()

with redirect_stdout(sys.stderr):
    from sglang_omni.cli.check_gpu import check_gpu
    from sglang_omni.cli.config import config_app
    from sglang_omni.cli.serve import ServeCommand
    from sglang_omni.cli.serve import serve as _serve

app = Typer()

# Register the subcommands.
app.add_typer(config_app, name="config")
app.command("check-gpu")(check_gpu)
app.command(
    "serve",
    cls=ServeCommand,
    context_settings={
        "allow_extra_args": True,
        "help_option_names": ["-h", "--help"],
        "ignore_unknown_options": True,
    },
)(_serve)

__all__ = ["app"]
