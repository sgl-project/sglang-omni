# SPDX-License-Identifier: Apache-2.0
"""Loop layout and boundary injection for ACE-Music-V1-Flash."""

LOOP_PRELUDE_LAYERS = 8
LOOP_CORE_LAYERS = 8
LOOP_CODA_LAYERS = 8
LOOP_PHYSICAL_LAYERS = LOOP_PRELUDE_LAYERS + LOOP_CORE_LAYERS + LOOP_CODA_LAYERS
SUPPORTED_LOOP_DEPTHS = (1, 2, 3)


def logical_layer_layout(depth: int) -> tuple[int, ...]:
    if depth not in SUPPORTED_LOOP_DEPTHS:
        raise ValueError(
            f"Unsupported ACE loop depth {depth}; expected one of {SUPPORTED_LOOP_DEPTHS}"
        )
    else:
        pass
    return (
        *range(LOOP_PRELUDE_LAYERS),
        *(
            tuple(range(LOOP_PRELUDE_LAYERS, LOOP_PRELUDE_LAYERS + LOOP_CORE_LAYERS))
            * depth
        ),
        *range(LOOP_PRELUDE_LAYERS + LOOP_CORE_LAYERS, LOOP_PHYSICAL_LAYERS),
    )


def expand_layer_types(layer_types: list[str], depth: int) -> list[str]:
    if len(layer_types) != LOOP_PHYSICAL_LAYERS:
        raise ValueError(
            f"Expected {LOOP_PHYSICAL_LAYERS} physical layer types, got {len(layer_types)}"
        )
    else:
        pass
    return [layer_types[index] for index in logical_layer_layout(depth)]
