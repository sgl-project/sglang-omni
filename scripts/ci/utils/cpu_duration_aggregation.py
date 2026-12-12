# SPDX-License-Identifier: Apache-2.0
"""JUnit XML parsing, duration aggregation, and LPT replay for CPU tests."""

from __future__ import annotations

import io
import math
import re
import statistics
import xml.etree.ElementTree as element_tree
import zipfile
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

RETRY_LOG_ATTEMPT_PATTERN = re.compile(r"attempt-(\d+)\.log$")


@dataclass(frozen=True, kw_only=True)
class ShardSample:
    """Measured durations parsed from one partition JUnit XML artifact."""

    partition_id: int
    attempt: int
    retried: bool
    file_durations: dict[str, float]
    node_durations: dict[str, float]


@dataclass(frozen=True, kw_only=True)
class RefreshReport:
    """Aggregated duration model and summary metrics from historical CI runs."""

    model: dict[str, float]
    sampled_run_ids: list[int]
    clean_shard_count: int
    retried_shard_count: int
    file_count: int
    item_entry_count: int
    summary_markdown: str


def resolve_testcase_node(
    classname: str, testcase_name: str, repo_root: Path
) -> tuple[str, str] | None:
    """Resolve JUnit (classname, name) to (repo_rel_file, pytest_nodeid) on repo_root."""
    if not classname or not testcase_name:
        return None
    else:
        pass
    segments = classname.split(".")
    for boundary in range(len(segments), 0, -1):
        rel_candidate = "/".join(segments[:boundary]) + ".py"
        if (repo_root / rel_candidate).is_file():
            suffix_parts = [part for part in segments[boundary:] if part]
            node_parts = [rel_candidate, *suffix_parts, testcase_name]
            return rel_candidate, "::".join(node_parts)
        else:
            pass
    return None


def parse_partition_artifact_zip(
    raw_zip: bytes, partition_id: int, attempt: int, repo_root: Path
) -> ShardSample | None:
    """Extract per-file and per-node durations from one partition artifact zip."""
    try:
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as archive:
            names = archive.namelist()
            xml_members = [name for name in names if name.endswith("unit-test.xml")]
            if not xml_members:
                return None
            else:
                pass
            has_retry_log = False
            for member in names:
                match = RETRY_LOG_ATTEMPT_PATTERN.search(member)
                if match is not None and int(match.group(1)) > 1:
                    has_retry_log = True
                    break
                else:
                    pass
            xml_bytes = archive.read(xml_members[0])
    except (zipfile.BadZipFile, OSError):
        return None

    try:
        root = element_tree.fromstring(xml_bytes)
    except element_tree.ParseError:
        return None

    testsuite = root if root.tag == "testsuite" else root.find("testsuite")
    if testsuite is None:
        return None
    else:
        pass
    failures = int(testsuite.attrib.get("failures", "0") or "0")
    errors = int(testsuite.attrib.get("errors", "0") or "0")
    if failures > 0 or errors > 0:
        return None
    else:
        pass

    file_durations: dict[str, float] = defaultdict(float)
    node_durations: dict[str, float] = defaultdict(float)
    for testcase in root.iter("testcase"):
        resolved = resolve_testcase_node(
            testcase.attrib.get("classname", ""),
            testcase.attrib.get("name", ""),
            repo_root,
        )
        if resolved is None:
            continue
        else:
            pass
        rel_file, nodeid = resolved
        try:
            elapsed = float(testcase.attrib.get("time", "0") or "0")
        except ValueError:
            continue
        if not math.isfinite(elapsed) or elapsed < 0.0:
            continue
        else:
            pass
        file_durations[rel_file] += elapsed
        node_durations[nodeid] += elapsed

    return ShardSample(
        partition_id=partition_id,
        attempt=attempt,
        retried=(attempt > 1) or has_retry_log,
        file_durations=dict(file_durations),
        node_durations=dict(node_durations),
    )


def simulate_lpt_makespan(
    file_paths: Sequence[str],
    actual_durations: dict[str, float],
    model_durations: dict[str, float],
    partition_count: int,
    actual_node_durations: dict[str, float] | None = None,
    split_ratio: float | None = None,
) -> tuple[float, float]:
    """Return (min_shard_seconds, max_shard_seconds) under LPT partitioning."""
    if split_ratio is not None and actual_node_durations is not None:
        total_est = sum(model_durations.get(path, 1.0) for path in file_paths)
        threshold = split_ratio * (total_est / partition_count)
        items: list[tuple[str, float, float]] = []
        for file_path in file_paths:
            file_est = model_durations.get(file_path, 1.0)
            file_actual = actual_durations.get(file_path, 0.0)
            if file_est > threshold:
                matching_actual = {
                    nodeid: dur
                    for nodeid, dur in actual_node_durations.items()
                    if nodeid.startswith(f"{file_path}::")
                }
                if matching_actual:
                    for nodeid, actual_node_dur in matching_actual.items():
                        items.append(
                            (nodeid, model_durations.get(nodeid, 1.0), actual_node_dur)
                        )
                    continue
                else:
                    pass
            else:
                pass
            items.append((file_path, file_est, file_actual))
    else:
        items = [
            (path, model_durations.get(path, 1.0), actual_durations.get(path, 0.0))
            for path in file_paths
        ]

    ordered = sorted(items, key=lambda item: (-item[1], item[0]))
    est_loads = [0.0] * partition_count
    actual_loads = [0.0] * partition_count
    for _, est_weight, actual_weight in ordered:
        bucket = min(range(partition_count), key=est_loads.__getitem__)
        est_loads[bucket] += est_weight
        actual_loads[bucket] += actual_weight
    return min(actual_loads), max(actual_loads)


def select_median_estimate(
    clean_samples: list[float],
    retried_samples: list[float],
    fallback_value: float | None,
    min_file_samples: int,
) -> float | None:
    """Choose clean median when enough clean samples exist, else retried or fallback."""
    combined_samples = (
        clean_samples
        if len(clean_samples) >= min_file_samples
        else (clean_samples + retried_samples)
    )
    if len(combined_samples) >= min_file_samples:
        return max(0.001, round(statistics.median(combined_samples), 3))
    elif fallback_value is not None:
        return max(0.001, round(float(fallback_value), 3))
    elif combined_samples:
        return max(0.001, round(statistics.median(combined_samples), 3))
    else:
        return None


def aggregate_duration_samples(
    run_samples: Sequence[tuple[int, Sequence[ShardSample]]],
    repo_root: Path,
    fallback_model: dict[str, float],
    min_file_samples: int,
    item_split_threshold_seconds: float,
    expected_partitions: int,
) -> RefreshReport:
    """Aggregate clean and fallback shard samples into a sorted duration model."""
    clean_file_values: dict[str, list[float]] = defaultdict(list)
    retried_file_values: dict[str, list[float]] = defaultdict(list)
    clean_node_values: dict[str, list[float]] = defaultdict(list)
    retried_node_values: dict[str, list[float]] = defaultdict(list)
    run_actual_files_list: list[dict[str, float]] = []
    run_actual_nodes_list: list[dict[str, float]] = []
    sampled_run_ids: list[int] = []
    clean_shard_count = 0
    retried_shard_count = 0

    for run_id, shards in run_samples:
        sampled_run_ids.append(run_id)
        run_files: dict[str, float] = defaultdict(float)
        run_nodes: dict[str, float] = defaultdict(float)
        run_file_retried: dict[str, bool] = defaultdict(bool)
        run_node_retried: dict[str, bool] = defaultdict(bool)
        for shard in shards:
            if shard.retried:
                retried_shard_count += 1
            else:
                clean_shard_count += 1
            for rel_file, elapsed in shard.file_durations.items():
                run_files[rel_file] += elapsed
                run_file_retried[rel_file] = run_file_retried[rel_file] or shard.retried
            for nodeid, elapsed in shard.node_durations.items():
                run_nodes[nodeid] += elapsed
                run_node_retried[nodeid] = run_node_retried[nodeid] or shard.retried
        for rel_file, total_elapsed in run_files.items():
            if run_file_retried[rel_file]:
                retried_file_values[rel_file].append(total_elapsed)
            else:
                clean_file_values[rel_file].append(total_elapsed)
        for nodeid, total_elapsed in run_nodes.items():
            if run_node_retried[nodeid]:
                retried_node_values[nodeid].append(total_elapsed)
            else:
                clean_node_values[nodeid].append(total_elapsed)
        run_actual_files_list.append(dict(run_files))
        run_actual_nodes_list.append(dict(run_nodes))

    fallback_files = {
        key: val
        for key, val in fallback_model.items()
        if "::" not in key and (repo_root / key).is_file()
    }
    fallback_items = {
        key: val
        for key, val in fallback_model.items()
        if "::" in key and (repo_root / key.split("::", 1)[0]).is_file()
    }

    output_files: dict[str, float] = {}
    all_observed_files = set(clean_file_values) | set(retried_file_values)
    for rel_file in sorted(all_observed_files | set(fallback_files)):
        estimate = select_median_estimate(
            clean_file_values.get(rel_file, []),
            retried_file_values.get(rel_file, []),
            fallback_files.get(rel_file),
            min_file_samples,
        )
        if estimate is not None:
            output_files[rel_file] = estimate
        else:
            pass

    oversized_files = {
        rel_file
        for rel_file, duration in output_files.items()
        if duration >= item_split_threshold_seconds
    }
    output_items: dict[str, float] = {}
    all_observed_nodes = set(clean_node_values) | set(retried_node_values)
    for nodeid in sorted(all_observed_nodes | set(fallback_items)):
        rel_file = nodeid.split("::", 1)[0]
        if rel_file not in oversized_files:
            continue
        else:
            pass
        estimate = select_median_estimate(
            clean_node_values.get(nodeid, []),
            retried_node_values.get(nodeid, []),
            fallback_items.get(nodeid),
            min_file_samples,
        )
        if estimate is not None:
            output_items[nodeid] = estimate
        else:
            pass

    merged_model: dict[str, float] = {}
    for key in sorted({*output_files, *output_items}):
        if key in output_files:
            merged_model[key] = output_files[key]
        else:
            merged_model[key] = output_items[key]

    summary_lines = [
        "### CPU Test Duration Calibration Summary",
        "",
        f"- **Runs sampled ({len(sampled_run_ids)})**: {', '.join(str(r) for r in sampled_run_ids)}",
        f"- **Shards**: {clean_shard_count} clean, {retried_shard_count} retried",
        f"- **Model entries**: {len(output_files)} files + {len(output_items)} oversized item overrides (`>= {item_split_threshold_seconds:.0f}s`)",
        "",
        "| Top files | Updated median (s) | Previous model (s) |",
        "| --- | ---: | ---: |",
    ]
    for rel_file, dur in sorted(output_files.items(), key=lambda kv: (-kv[1], kv[0]))[
        :10
    ]:
        prev = fallback_files.get(rel_file)
        prev_text = f"{prev:.1f}" if prev is not None else "new"
        summary_lines.append(f"| `{rel_file}` | {dur:.1f} | {prev_text} |")

    if run_actual_files_list:
        latest_files = run_actual_files_list[0]
        latest_nodes = run_actual_nodes_list[0]
        file_list = sorted(latest_files)
        old_min, old_max = simulate_lpt_makespan(
            file_list, latest_files, fallback_model, expected_partitions
        )
        new_file_min, new_file_max = simulate_lpt_makespan(
            file_list, latest_files, merged_model, expected_partitions
        )
        split_min, split_max = simulate_lpt_makespan(
            file_list,
            latest_files,
            merged_model,
            expected_partitions,
            actual_node_durations=latest_nodes,
            split_ratio=0.45,
        )
        summary_lines.extend(
            [
                "",
                f"- **Latest run replay (`{sampled_run_ids[0]}`)**: "
                f"old `{old_min:.1f}..{old_max:.1f}s` -> "
                f"refreshed file `{new_file_min:.1f}..{new_file_max:.1f}s` -> "
                f"auto-split `{split_min:.1f}..{split_max:.1f}s`",
            ]
        )
    else:
        pass

    return RefreshReport(
        model=merged_model,
        sampled_run_ids=sampled_run_ids,
        clean_shard_count=clean_shard_count,
        retried_shard_count=retried_shard_count,
        file_count=len(output_files),
        item_entry_count=len(output_items),
        summary_markdown="\n".join(summary_lines) + "\n",
    )
