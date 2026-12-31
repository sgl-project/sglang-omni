"""The reading font and scale shared by the native floating bars."""


def bar_font_name(arguments: list[str], default: str = "serif") -> str:
    name = "--bar-font"
    if name in arguments and arguments.index(name) + 1 < len(arguments):
        return arguments[arguments.index(name) + 1]
    return default


def bar_scale(arguments: list[str]) -> float:
    return 1.25 if "--large-bar" in arguments else 1.0
