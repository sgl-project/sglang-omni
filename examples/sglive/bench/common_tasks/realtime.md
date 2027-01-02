# `realtime`: reasoning effort `low` against the default

Recorded on 2027-01-01 with `kimi-k3-2-flash` on a hosted OpenAI-compatible endpoint, SGLive at 6f53d2d86a plus these tasks. The page then also logged the time of each click for the note; it no longer does, and nothing the model sees changed. The only difference between the arms is `VISION_REASONING=low`; the default arm sends no `reasoning_effort`. Each of the 7 tasks ran 8 times per arm, one run at a time, the two arms next to each other, in a headless browser. No run was discarded and no request got HTTP 429.

| | default | `low` |
|---|---|---|
| passed | 49/56 | 56/56 |
| total time, a failed run counted as its 45 s limit | 616.8 s | 335.6 s |
| total time as recorded | 549.1 s | 335.6 s |
| model calls | 548 | 466 |
| step request, first token, median | 222 ms | 212 ms |
| step request, total, median | 522 ms | 244 ms |

| task | passed, default | passed, `low` | time, default | time, `low` |
|---|---|---|---|---|
| `still_button` | 8/8 | 8/8 | 18.3 s | 10.8 s |
| `slow_target` | 8/8 | 8/8 | 22.3 s | 18.1 s |
| `medium_target` | 8/8 | 8/8 | 29.7 s | 19.5 s |
| `fast_target` | 6/8 | 8/8 | 146.3 s | 33.1 s |
| `wide_window` | 8/8 | 8/8 | 70.1 s | 80.4 s |
| `narrow_window` | 3/8 | 8/8 | 314.0 s | 160.4 s |
| `short_notice` | 8/8 | 8/8 | 16.0 s | 13.2 s |

Times are sums over the 8 runs, a failed run counted as 45 s. Over the 49 runs that passed in both arms, `low` was 0.68 s faster at the median.

The pass rate of `low` minus the default is +12.5 points, with a 95% interval of +8.9 to +14.3 when whole rounds are resampled and 0.0 to +30.4 when tasks are resampled.

## Run it

From `examples/sglive`, with the gateway's model settings in the environment:

```bash
python bench/common_tasks/run.py --family realtime --runs 8 --parallel 1
```

```bash
VISION_REASONING=low python bench/common_tasks/run.py --family realtime --runs 8 --parallel 1
```

The numbers above came from a harness that ran the two arms next to each other, run by run. Two separate commands do not do that.

## Limits

* Seven tasks on one page. The whole pass difference comes from the two tasks with a 0.7 s period, and other tasks of this kind could differ.
* One model, one endpoint, one evening, headless: no real browser window or desktop. These are pages written for this benchmark, not real applications.
* On the 72 counted tasks the same setting passed less often than the default (606/648 against 623/648), so this table is no reason to change the default.
