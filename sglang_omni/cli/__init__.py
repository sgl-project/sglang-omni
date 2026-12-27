from __future__ import annotations

import sys
from contextlib import redirect_stdout

import typer
from typer.core import TyperCommand, TyperGroup

from sglang_omni.utils.gpu_compat import apply_sglang_jit_cache_env
from sglang_omni.utils.imports import import_string

# note (0xtoward): Opt-in deployment-level SGLANG_CACHE_DIR populates SGLANG_JIT_CACHE_DIR
# in os.environ early, so it takes precedence over stage-level YAML env_defaults and stage.env.
apply_sglang_jit_cache_env()

# note (panxyz123): Subcommand names and the summaries that sgl-omni --help lists. They are written here so that listing them imports no subcommand; each must match the summary the subcommand itself declares.
SUBCOMMAND_SUMMARIES = {
    "check-gpu": "Report GPU mapping, runtime versions, and installed backends.",
    "serve": "Serve the pipeline.",
    "config": "Inspect, resolve and export the pipeline configuration",
}


def load_subcommand(name: str) -> TyperCommand | TyperGroup:
    """Import one subcommand and build its command."""
    subcommands = typer.Typer()
    # note (panxyz123): Some dependencies print while they are imported. Send that to stderr, so stdout holds only the command's own output.
    with redirect_stdout(sys.stderr):
        if name == "check-gpu":
            subcommands.command(name)(
                import_string("sglang_omni.cli.check_gpu.check_gpu")
            )
        elif name == "serve":
            subcommands.command(
                name,
                cls=import_string("sglang_omni.cli.serve.ServeCommand"),
                context_settings={
                    "allow_extra_args": True,
                    "help_option_names": ["-h", "--help"],
                    "ignore_unknown_options": True,
                },
            )(import_string("sglang_omni.cli.serve.serve"))
        elif name == "config":
            subcommands.add_typer(
                import_string("sglang_omni.cli.config.config_app"), name=name
            )
        else:
            raise ValueError(f"Unknown subcommand: {name}")
    return typer.main.get_group(subcommands).commands[name]


class LazySubcommandGroup(TyperGroup):
    """Command group that imports a subcommand only when it runs."""

    def __init__(self, **kwargs: object) -> None:
        super().__init__(**kwargs)
        # Placeholders with just the summary, enough to list the subcommands.
        for name, summary in SUBCOMMAND_SUMMARIES.items():
            self.commands[name] = TyperCommand(name, help=summary)

    def resolve_command(
        self, ctx: typer.Context, args: list[str]
    ) -> tuple[str | None, TyperCommand | TyperGroup | None, list[str]]:
        name, command, remaining = super().resolve_command(ctx, args)
        if command is None:
            return name, command, remaining
        else:
            return name, load_subcommand(command.name), remaining


app = typer.Typer(cls=LazySubcommandGroup)


@app.callback()
def main() -> None:
    # note (panxyz123): Typer builds a group only from an app that has a callback or registered commands. This one does nothing; it has no docstring because Typer would print it in sgl-omni --help.
    pass


__all__ = ["app"]
