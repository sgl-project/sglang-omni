# SPDX-License-Identifier: Apache-2.0
"""Opt-in reorder that places one module into a worksteal initial queue.

Load only with PYTEST_PLUGINS=scripts.ci.utils.pytest_parallel_order.
Serial runs and the xdist controller keep collection order.
"""

from __future__ import annotations

import os
from collections import Counter
from collections.abc import Generator

import pytest
from xdist.workermanage import WorkerController

ORDER_MODULE_ENV_NAME = "OMNI_ORDER_MODULE"
ORDER_QUEUE_ENV_NAME = "OMNI_ORDER_QUEUE"
WORKSTEAL_DISTRIBUTION = "worksteal"
DISTRIBUTION_INPUT_KEY = "omni_order_dist"
WORKER_COUNT_INPUT_KEY = "omni_order_count"


def place_module_in_worksteal_queue(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Move one repo-relative module to the first file boundary inside its queue."""
    # note (grok): xdist clears dist on the worker before collection.
    worker_input = config.workerinput
    distribution_mode = worker_input[DISTRIBUTION_INPUT_KEY]
    worker_count = worker_input[WORKER_COUNT_INPUT_KEY]
    if distribution_mode != WORKSTEAL_DISTRIBUTION:
        raise pytest.UsageError(
            f"worksteal distribution is required, got {distribution_mode}"
        )
    elif not isinstance(worker_count, int) or worker_count < 1:
        raise pytest.UsageError("xdist workercount must be a positive integer")
    else:
        resolved_worker_count = worker_count
    module_path = os.environ.get(ORDER_MODULE_ENV_NAME, "")
    if module_path == "":
        raise pytest.UsageError("OMNI_ORDER_MODULE is required")
    else:
        pass
    queue_text = os.environ.get(ORDER_QUEUE_ENV_NAME, "")
    if queue_text == "":
        raise pytest.UsageError("OMNI_ORDER_QUEUE is required")
    elif not queue_text.isascii() or not queue_text.removeprefix("-").isdigit():
        raise pytest.UsageError("OMNI_ORDER_QUEUE must be an integer")
    else:
        queue_index = int(queue_text)
    if queue_index < 0 or queue_index >= resolved_worker_count:
        raise pytest.UsageError(
            f"OMNI_ORDER_QUEUE must be in range [0, {resolved_worker_count})"
        )
    else:
        pass
    root_path = config.rootpath
    module_paths = [
        (
            item.path.relative_to(root_path).as_posix()
            if item.path.is_relative_to(root_path)
            else item.path.as_posix()
        )
        for item in items
    ]
    if module_path not in module_paths:
        raise pytest.UsageError(f"selected module was not collected: {module_path}")
    else:
        start_index = module_paths.index(module_path)
    end_index = start_index + 1
    while end_index < len(module_paths) and module_paths[end_index] == module_path:
        end_index += 1
    if module_paths.count(module_path) != end_index - start_index:
        raise pytest.UsageError(f"selected module is not contiguous: {module_path}")
    else:
        module_length = end_index - start_index
    selected_items = items[start_index:end_index]
    other_items = items[:start_index] + items[end_index:]
    other_paths = module_paths[:start_index] + module_paths[end_index:]
    boundary_indexes = [
        index
        for index in range(len(other_paths) + 1)
        if index in {0, len(other_paths)}
        or other_paths[index] != other_paths[index - 1]
    ]
    # Last remainder queues get one extra item, same slices as worksteal.
    base_queue_length, long_queue_count = divmod(len(items), resolved_worker_count)
    short_queue_count = resolved_worker_count - long_queue_count
    if queue_index < short_queue_count:
        queue_start = queue_index * base_queue_length
        queue_end = queue_start + base_queue_length
    else:
        long_offset = queue_index - short_queue_count
        queue_start = short_queue_count * base_queue_length + long_offset * (
            base_queue_length + 1
        )
        queue_end = queue_start + base_queue_length + 1
    legal_boundaries = [
        boundary_index
        for boundary_index in boundary_indexes
        if queue_start <= boundary_index and boundary_index + module_length <= queue_end
    ]
    if not legal_boundaries:
        raise pytest.UsageError(
            "cannot place the selected module inside the worksteal queue "
            f"{queue_index}"
        )
    else:
        placement_index = legal_boundaries[0]
    reordered_items = (
        other_items[:placement_index] + selected_items + other_items[placement_index:]
    )
    reordered_node_ids = [item.nodeid for item in reordered_items]
    if reordered_node_ids == [item.nodeid for item in items]:
        raise pytest.UsageError(
            f"parallel order for {module_path} on worksteal queue {queue_index} is a no-op"
        )
    else:
        placed_node_ids = reordered_node_ids[
            placement_index : placement_index + module_length
        ]
        kept_node_ids = (
            reordered_node_ids[:placement_index]
            + reordered_node_ids[placement_index + module_length :]
        )
        if Counter((item.nodeid, id(item)) for item in items) != Counter(
            (item.nodeid, id(item)) for item in reordered_items
        ):
            raise pytest.UsageError("reordered items are not the same collected items")
        elif placed_node_ids != [item.nodeid for item in selected_items]:
            raise pytest.UsageError("placed node ids do not match the selected module")
        elif kept_node_ids != [item.nodeid for item in other_items]:
            raise pytest.UsageError("kept node ids do not match the unselected items")
        else:
            items[:] = reordered_items


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node: WorkerController) -> None:
    """Send the controller's resolved distribution and worker count."""
    node.workerinput[DISTRIBUTION_INPUT_KEY] = node.config.getoption("dist")
    node.workerinput[WORKER_COUNT_INPUT_KEY] = node.workerinput["workercount"]


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> Generator[None, None, None]:
    """Reorder after filters, and only on an xdist worker."""
    yield
    if not hasattr(config, "workerinput") or config.getoption("collectonly"):
        return
    else:
        place_module_in_worksteal_queue(config, items)
