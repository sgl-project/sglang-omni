# Documentation review replay

## Baseline

Model `deepseek-v4-1-flash-1017-new-eiqjko` at `<private OpenAI-compatible endpoint>`, 8192 output tokens at most, reasoning effort `low`, max_tool_rounds `20`, request_timeout_seconds `120`.

Prompt: `5e5a37e523a5b679c7832532afc921cddf6e88a8a776897a2821a88eb2d9817c`
Policy: `2026-12-14.1`
Dataset: `v1` (46debc065142)

Spent 3711 model requests, wall time 16628.891 s over 193 cases, 86.609 s per complete case.

192 of 193 replays completed; 1 incomplete and left out of the figures.

Precision 0.21 (0.15 to 0.28), recall 0.33 (0.24 to 0.42), 0.67 false positives per pull request over 104 labeled defects.

Matching: file and lines. Rule agreement: 22 of 34 caught defects were reported under the labeled rule or an accepted alternative.

These figures are a preliminary signal, not a final verdict, including at 30 to 50 pull requests. The interval shows the uncertainty at this sample size. The model may have seen public pull requests during training. Only materials available at the review cutoff are visible.

## Figures by split

| Split | Samples | Defects | Precision (95% interval) | Recall (95% interval) | False positives per PR |
| --- | --- | --- | --- | --- | --- |
| calibration | 123 | 65 | 0.24 (0.16 to 0.33) | 0.35 (0.25 to 0.48) | 0.60 |
| held_out | 69 | 39 | 0.17 (0.10 to 0.28) | 0.28 (0.17 to 0.44) | 0.78 |
| total | 192 | 104 | 0.21 (0.15 to 0.28) | 0.33 (0.24 to 0.42) | 0.67 |

Quote the held-out split. The calibration split is the one a reviewer's prompt or skill may have been tuned on.

## Figures with the judge

| Split | Samples | Defects | Precision (95% interval) | Recall (95% interval) | False positives per PR |
| --- | --- | --- | --- | --- | --- |
| calibration | 123 | 65 | 0.63 (0.48 to 0.76) | 0.40 (0.29 to 0.52) | 0.12 |
| held_out | 69 | 39 | 0.27 (0.16 to 0.42) | 0.31 (0.19 to 0.46) | 0.46 |
| total | 192 | 104 | 0.45 (0.35 to 0.55) | 0.37 (0.28 to 0.46) | 0.24 |

A finding the judge matched to a labeled defect counts as caught; 74 findings the judge called real unlabeled defects are held for human review (`findings` command) and count neither way. The strict figures above remain the reference until a person confirms.

## Cases

| Sample | PR | Split | Execution | Matched | Missed | Extra | Neutral | Ignored | Cost (cents) | Seconds | Requests |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pr2278-r1 | #2278 | calibration | complete | - | - | 2 | 0 | 1 | 20 | 77.9 | - |
| pr2278-r2 | #2278 | calibration | complete | c4548176101, f53ef07120a | f8f77ae262b | 0 | 0 | 1 | 20 | 122.2 | - |
| pr2278-r3 | #2278 | calibration | complete | c4573900693 | c4573908425, c4573919795 | 1 | 0 | 1 | 20 | 86.7 | - |
| pr2425-clean | #2425 | calibration | complete | - | - | 0 | 0 | 1 | 19 | 63.2 | - |
| pr2494-r1 | #2494 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 108.6 | - |
| pr2494-r2 | #2494 | calibration | complete | c4186894296 | - | 0 | 0 | 1 | 18 | 79.1 | - |
| pr2535-r1 | #2535 | calibration | complete | - | c4199277938 | 1 | 0 | 1 | 18 | 65.9 | - |
| pr2572-dev30 | #2572 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 58.6 | - |
| pr2578-r1 | #2578 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 76.8 | - |
| pr2578-dev30 | #2578 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 65.8 | - |
| pr2594-r1 | #2594 | calibration | complete | - | - | 0 | 0 | 1 | 19 | 184.3 | - |
| pr2606-r1 | #2606 | calibration | complete | - | - | 2 | 0 | 1 | 19 | 77.5 | - |
| pr2606-r2 | #2606 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 85.3 | - |
| pr2606-dev30 | #2606 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 73.4 | - |
| pr2661-r1 | #2661 | calibration | complete | - | c4236211076 | 0 | 0 | 1 | 20 | 68.7 | - |
| pr2677-r1 | #2677 | calibration | complete | - | c4250459038, c4250459046 | 0 | 0 | 1 | 20 | 73.5 | - |
| pr2682-r1 | #2682 | calibration | complete | - | - | 0 | 0 | 1 | 19 | 97.5 | - |
| pr2696-r1 | #2696 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 73.8 | - |
| pr2696-r2 | #2696 | calibration | complete | - | c4240551777, c4240551786 | 0 | 0 | 1 | 20 | 81.0 | - |
| pr2769-r1 | #2769 | calibration | complete | - | - | 1 | 0 | 1 | 18 | 75.0 | - |
| pr2778-r1 | #2778 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 89.2 | - |
| pr2779-r1 | #2779 | calibration | complete | - | - | 3 | 0 | 1 | 20 | 113.7 | - |
| pr2779-r2 | #2779 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 97.5 | - |
| pr2845-r1 | #2845 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 82.6 | - |
| pr2845-r2 | #2845 | calibration | complete | c4351821703 | - | 1 | 0 | 1 | 20 | 71.4 | - |
| pr2845-r3 | #2845 | calibration | complete | - | c4365238792 | 0 | 0 | 1 | 20 | 108.8 | - |
| pr2859-r1 | #2859 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 77.9 | - |
| pr2865-r1 | #2865 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 79.3 | - |
| pr2865-r2 | #2865 | calibration | complete | - | - | 0 | 1 | 2 | 20 | 107.9 | - |
| pr2900-dev30 | #2900 | calibration | complete | - | - | 1 | 0 | 1 | 18 | 101.9 | - |
| pr2986-r1 | #2986 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 100.1 | - |
| pr3023-r1 | #3023 | calibration | complete | - | - | 0 | 0 | 1 | 19 | 60.7 | - |
| pr3023-r2 | #3023 | calibration | complete | - | - | 0 | 0 | 2 | 20 | 72.1 | - |
| pr3031-r1 | #3031 | calibration | complete | c4367169082, c4367164190 | - | 1 | 0 | 1 | 20 | 97.2 | - |
| pr3031-dev30 | #3031 | calibration | complete | c4367169082 | - | 3 | 0 | 1 | 20 | 70.3 | - |
| pr3038-r1 | #3038 | calibration | complete | - | c4450762991 | 0 | 0 | 1 | 20 | 85.0 | - |
| pr3041-r1 | #3041 | calibration | complete | c4438899800 | c4438899626 | 1 | 0 | 1 | 20 | 82.7 | - |
| pr3046-r1 | #3046 | calibration | complete | - | - | 1 | 1 | 1 | 20 | 98.0 | - |
| pr3046-r2 | #3046 | calibration | complete | - | - | 1 | 0 | 1 | 18 | 65.7 | - |
| pr3060-dev30 | #3060 | calibration | complete | - | - | 0 | 0 | 1 | 18 | 52.8 | - |
| pr3092-r1 | #3092 | calibration | complete | - | c4372187923 | 0 | 0 | 1 | 20 | 131.8 | - |
| pr3092-dev30 | #3092 | calibration | complete | - | c4372187923 | 1 | 0 | 1 | 20 | 122.6 | - |
| pr3130-r1 | #3130 | calibration | complete | c4604947673 | - | 0 | 0 | 1 | 20 | 75.6 | - |
| pr3143-dev30 | #3143 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 87.8 | - |
| pr3189-r1 | #3189 | calibration | complete | - | c4434826537 | 1 | 0 | 1 | 19 | 74.4 | - |
| pr3192-dev30 | #3192 | calibration | complete | - | - | 2 | 0 | 1 | 20 | 73.1 | - |
| pr3199-r1 | #3199 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 74.9 | - |
| pr3199-r2 | #3199 | calibration | complete | - | - | 0 | 1 | 2 | 20 | 65.1 | - |
| pr3203-r1 | #3203 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 75.1 | - |
| pr3205-clean | #3205 | held_out | complete | - | - | 2 | 0 | 1 | 20 | 58.6 | - |
| pr3258-clean | #3258 | held_out | complete | - | - | 1 | 0 | 1 | 20 | 134.3 | - |
| pr3289-dev30 | #3289 | calibration | complete | - | - | 0 | 0 | 1 | 3 | 6.1 | - |
| pr3295-r1 | #3295 | held_out | complete | - | c4409929756 | 0 | 2 | 1 | 20 | 86.2 | - |
| pr3295-r2 | #3295 | held_out | complete | - | - | 1 | 0 | 1 | 20 | 66.2 | - |
| pr3309-dev30 | #3309 | calibration | complete | - | - | 0 | 0 | 1 | 16 | 57.5 | - |
| pr3317-r1 | #3317 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 70.5 | - |
| pr3318-clean | #3318 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 89.1 | - |
| pr3326-r1 | #3326 | calibration | complete | - | c4477133470 | 2 | 0 | 1 | 20 | 95.7 | - |
| pr3338-r1 | #3338 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 72.5 | - |
| pr3363-dev30 | #3363 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 61.2 | - |
| pr3428-r1 | #3428 | held_out | complete | f63867c31a9 | - | 0 | 0 | 1 | 20 | 105.9 | - |
| pr3439-r1 | #3439 | calibration | complete | c4535159267 | - | 1 | 0 | 1 | 20 | 78.3 | - |
| pr3439-r2 | #3439 | calibration | complete | - | c4615322495, c4615322542 | 0 | 0 | 1 | 20 | 75.5 | - |
| pr3439-r3 | #3439 | calibration | complete | - | c4643518129 | 2 | 0 | 1 | 18 | 67.1 | - |
| pr3439-r4 | #3439 | calibration | complete | - | c4670597705 | 2 | 0 | 1 | 20 | 76.0 | - |
| pr3473-r1 | #3473 | calibration | complete | - | - | 0 | 1 | 1 | 20 | 81.9 | - |
| pr3476-dev30 | #3476 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 87.3 | - |
| pr3488-clean | #3488 | held_out | complete | - | - | 0 | 0 | 1 | 20 | 60.1 | - |
| pr3489-r1 | #3489 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 88.6 | - |
| pr3491-r1 | #3491 | calibration | complete | - | - | 0 | 1 | 1 | 20 | 80.2 | - |
| pr3492-r1 | #3492 | calibration | complete | - | c4470519603 | 0 | 0 | 1 | 20 | 74.5 | - |
| pr3516-r1 | #3516 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 107.5 | - |
| pr3524-r1 | #3524 | held_out | complete | - | c4835916645 | 0 | 0 | 2 | 20 | 86.5 | - |
| pr3527-r1 | #3527 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 115.7 | - |
| pr3573-r1 | #3573 | held_out | complete | - | - | 0 | 1 | 1 | 19 | 74.9 | - |
| pr3658-r1 | #3658 | calibration | complete | - | c4504873165, c4504873170, c4504873173, c4504873175, c4504873178, c4504873181, c4504873185, c4504873191 | 0 | 0 | 1 | 20 | 68.6 | - |
| pr3675-dev30 | #3675 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 86.7 | - |
| pr3700-dev30 | #3700 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 73.2 | - |
| pr3721-dev30 | #3721 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 92.6 | - |
| pr3737-dev30 | #3737 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 113.3 | - |
| pr3752-clean | #3752 | calibration | complete | - | f2396744d02 | 2 | 0 | 1 | 8 | 31.4 | - |
| pr3772-dev30 | #3772 | calibration | complete | - | - | 0 | 0 | 1 | 18 | 69.9 | - |
| pr3789-r1 | #3789 | held_out | complete | - | c4871872853 | 0 | 0 | 2 | 20 | 135.0 | - |
| pr3794-r1 | #3794 | held_out | complete | - | c4779783815 | 2 | 0 | 1 | 20 | 76.5 | - |
| pr3802-r1 | #3802 | calibration | complete | - | - | 1 | 1 | 1 | 20 | 104.0 | - |
| pr3802-r2 | #3802 | calibration | complete | - | c4615599342, c4615599348 | 1 | 0 | 1 | 20 | 116.2 | - |
| pr3805-r1 | #3805 | calibration | complete | c4542012707 | - | 0 | 0 | 1 | 18 | 48.0 | - |
| pr3828-clean | #3828 | calibration | complete | ff9c44dae20 | - | 0 | 0 | 1 | 20 | 108.4 | - |
| pr3885-r1 | #3885 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 106.9 | - |
| pr3887-r1 | #3887 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 66.9 | - |
| qwen3-tts-shared-usage-links | #3920 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 103.6 | - |
| pr3932-r1 | #3932 | calibration | complete | c4574829193 | - | 0 | 0 | 1 | 18 | 101.0 | - |
| pr3932-r2 | #3932 | calibration | complete | - | c4644155099 | 0 | 0 | 1 | 20 | 88.7 | - |
| pr3936-clean | #3936 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 88.9 | - |
| pr3971-clean | #3971 | held_out | complete | - | - | 1 | 0 | 1 | 19 | 142.0 | - |
| pr4051-r1 | #4051 | calibration | complete | - | c4675781710 | 2 | 0 | 1 | 20 | 97.1 | - |
| pr4057-r1 | #4057 | held_out | complete | f4a270db67e | - | 0 | 0 | 1 | 18 | 83.9 | - |
| pr4077-clean | #4077 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 74.7 | - |
| pr4082-r1 | #4082 | calibration | complete | c4618331841 | - | 0 | 0 | 1 | 20 | 103.0 | - |
| pr4082-r2 | #4082 | calibration | complete | c4625713599 | - | 0 | 0 | 1 | 20 | 114.8 | - |
| pr4102-clean | #4102 | calibration | incomplete | - | ff137bc8802 | 0 | 0 | 0 | 0 | 0.0 | - |
| pr4143-r1 | #4143 | calibration | complete | - | - | 1 | 0 | 2 | 19 | 81.6 | - |
| pr4157-clean | #4157 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 73.1 | - |
| pr4165-r1 | #4165 | calibration | complete | - | c4639471415 | 2 | 0 | 1 | 20 | 95.2 | - |
| pr4177-clean | #4177 | calibration | complete | f6cc96747e2 | - | 0 | 0 | 1 | 18 | 60.0 | - |
| pr4193-r1 | #4193 | calibration | complete | - | c4618132125 | 3 | 0 | 1 | 20 | 154.5 | - |
| pr4213-r1 | #4213 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 155.2 | - |
| pr4214-clean | #4214 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 87.5 | - |
| pr4214-dev30 | #4214 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 53.0 | - |
| pr4235-clean | #4235 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 131.1 | - |
| fish-s2pro-wheel-config | #4286 | calibration | complete | - | wheel-lacks-launch-yaml | 1 | 0 | 1 | 20 | 62.3 | - |
| pr4302-r1 | #4302 | calibration | complete | - | c4646636055 | 1 | 0 | 1 | 20 | 103.7 | - |
| pr4304-clean | #4304 | held_out | complete | - | - | 2 | 0 | 1 | 20 | 78.1 | - |
| pr4307-r1 | #4307 | held_out | complete | - | - | 0 | 0 | 1 | 18 | 70.2 | - |
| pr4309-clean | #4309 | calibration | complete | f90b0597031 | - | 1 | 0 | 1 | 20 | 65.2 | - |
| pr4309-dev30 | #4309 | calibration | complete | - | - | 3 | 0 | 1 | 20 | 87.3 | - |
| pr4317-clean | #4317 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 129.3 | - |
| pr4381-r1 | #4381 | calibration | complete | c4671388507 | - | 0 | 0 | 1 | 18 | 95.1 | - |
| pr4419-clean | #4419 | calibration | complete | - | - | 0 | 0 | 2 | 19 | 230.6 | - |
| pr4426-r1 | #4426 | held_out | complete | - | - | 0 | 0 | 1 | 20 | 92.7 | - |
| pr4428-clean | #4428 | calibration | complete | - | - | 1 | 0 | 1 | 20 | 77.6 | - |
| pr4465-clean | #4465 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 131.1 | - |
| pr4472-clean | #4472 | calibration | complete | - | - | 1 | 0 | 1 | 19 | 134.6 | - |
| pr4473-clean | #4473 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 99.8 | - |
| pr4474-r1 | #4474 | calibration | complete | c4659729118 | - | 0 | 0 | 1 | 20 | 60.2 | - |
| pr4475-r1 | #4475 | calibration | complete | - | c4675440205, c4675440209 | 0 | 0 | 1 | 20 | 69.2 | - |
| pr4476-clean | #4476 | calibration | complete | - | - | 2 | 0 | 1 | 20 | 146.1 | - |
| pr4490-clean | #4490 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 74.8 | - |
| pr4494-clean | #4494 | calibration | complete | - | - | 0 | 0 | 1 | 18 | 71.8 | - |
| pr4495-clean | #4495 | held_out | complete | f64be44f9c8 | f3edc62b4dc | 0 | 0 | 1 | 20 | 83.3 | - |
| pr4516-clean | #4516 | held_out | complete | - | - | 1 | 0 | 1 | 20 | 94.4 | - |
| pr4517-clean | #4517 | calibration | complete | - | - | 0 | 0 | 1 | 20 | 72.2 | - |
| pr4547-clean | #4547 | calibration | complete | - | - | 1 | 0 | 1 | 19 | 85.2 | - |
| pr4555-clean | #4555 | held_out | complete | - | - | 1 | 0 | 1 | 20 | 112.6 | - |
| pr4556-r1 | #4556 | calibration | complete | c4675441758 | - | 0 | 0 | 1 | 20 | 73.8 | - |
| pr4561-clean | #4561 | calibration | complete | - | - | 0 | 0 | 1 | 18 | 44.2 | - |
| pr4572-r1 | #4572 | held_out | complete | - | c4741984084 | 1 | 0 | 2 | 20 | 66.2 | - |
| pr4572-r2 | #4572 | held_out | complete | - | - | 0 | 0 | 2 | 4 | 12.6 | - |
| pr4580-clean | #4580 | held_out | complete | f3dfe24491a | - | 1 | 0 | 1 | 20 | 86.9 | - |
| pr4581-r1 | #4581 | held_out | complete | - | c4883214275 | 0 | 0 | 2 | 18 | 76.1 | - |
| pr4606-r1 | #4606 | held_out | complete | c4701592610 | - | 1 | 0 | 1 | 20 | 79.9 | - |
| pr4694-r1 | #4694 | held_out | complete | - | c4722204213 | 0 | 0 | 1 | 20 | 71.3 | - |
| pr4751-r1 | #4751 | held_out | complete | - | - | 2 | 0 | 1 | 18 | 121.3 | - |
| pr4765-r1 | #4765 | held_out | complete | c4733181848 | - | 1 | 0 | 0 | 20 | 127.0 | - |
| pr4793-clean | #4793 | held_out | complete | - | - | 1 | 0 | 0 | 20 | 127.4 | - |
| pr4802-dev30 | #4802 | calibration | complete | - | - | 0 | 0 | 1 | 15 | 50.2 | - |
| pr4826-r1 | #4826 | held_out | complete | c4851348293 | - | 0 | 0 | 1 | 20 | 69.7 | - |
| pr4879-r1 | #4879 | held_out | complete | - | - | 2 | 0 | 0 | 20 | 56.3 | - |
| pr4884-r1 | #4884 | held_out | complete | - | c4765260304 | 3 | 0 | 1 | 20 | 79.9 | - |
| pr4901-r1 | #4901 | held_out | complete | c4790534488 | - | 0 | 0 | 0 | 20 | 105.2 | - |
| pr4903-clean | #4903 | held_out | complete | - | - | 1 | 0 | 0 | 20 | 121.8 | - |
| pr4915-r1 | #4915 | held_out | complete | - | - | 0 | 0 | 0 | 20 | 83.9 | - |
| pr4938-r1 | #4938 | calibration | complete | c4839010364 | c4839010340, c4839010353 | 0 | 0 | 1 | 20 | 81.1 | - |
| pr4971-dev30 | #4971 | calibration | complete | - | - | 2 | 0 | 1 | 20 | 83.1 | - |
| pr5022-r1 | #5022 | held_out | complete | - | c4819693756 | 0 | 0 | 1 | 20 | 121.2 | - |
| pr5063-r1 | #5063 | held_out | complete | c4821451350 | - | 0 | 0 | 1 | 18 | 84.6 | - |
| pr5063-r2 | #5063 | held_out | complete | - | - | 2 | 0 | 1 | 20 | 77.8 | - |
| pr5064-r1 | #5064 | held_out | complete | - | c4824510501 | 1 | 0 | 1 | 20 | 80.6 | - |
| pr5065-r1 | #5065 | held_out | complete | - | c4827979404 | 1 | 0 | 1 | 20 | 76.2 | - |
| pr5081-r1 | #5081 | calibration | complete | c4837296211 | - | 1 | 0 | 0 | 20 | 127.4 | - |
| pr5081-dev30 | #5081 | calibration | complete | - | - | 2 | 0 | 0 | 20 | 69.3 | - |
| pr5099-dev30 | #5099 | calibration | complete | - | - | 0 | 0 | 1 | 5 | 12.0 | - |
| pr5101-r1 | #5101 | held_out | complete | - | c4836632580 | 1 | 0 | 1 | 20 | 101.6 | - |
| pr5101-r2 | #5101 | held_out | complete | - | c4838708099 | 1 | 0 | 1 | 20 | 100.9 | - |
| pr5101-r3 | #5101 | held_out | complete | - | c4840802805 | 2 | 0 | 1 | 20 | 68.1 | - |
| pr5143-r1 | #5143 | held_out | complete | - | c4854939984 | 0 | 0 | 1 | 20 | 138.1 | - |
| pr5144-r1 | #5144 | held_out | complete | - | c4855065606, c4855065626 | 2 | 0 | 0 | 20 | 98.4 | - |
| pr5144-r2 | #5144 | held_out | complete | - | c4856106684 | 2 | 0 | 0 | 20 | 54.5 | - |
| pr5154-clean | #5154 | held_out | complete | - | - | 0 | 0 | 0 | 20 | 78.0 | - |
| pr5165-r1 | #5165 | held_out | complete | - | c4867784094, c4867784102 | 0 | 1 | 1 | 20 | 126.8 | - |
| pr5166-r1 | #5166 | held_out | complete | c4867786718 | c4867786725 | 2 | 0 | 0 | 20 | 107.2 | - |
| pr5168-clean | #5168 | held_out | complete | - | - | 0 | 0 | 1 | 20 | 60.4 | - |
| pr5169-clean | #5169 | held_out | complete | - | - | 0 | 0 | 0 | 20 | 87.7 | - |
| pr5182-r1 | #5182 | held_out | complete | - | c4882440021, c4882440024 | 1 | 0 | 1 | 20 | 64.1 | - |
| pr5200-r1 | #5200 | held_out | complete | - | - | 1 | 0 | 0 | 20 | 55.6 | - |
| pr5201-clean | #5201 | held_out | complete | - | - | 0 | 0 | 1 | 19 | 93.4 | - |
| pr5206-clean | #5206 | held_out | complete | - | - | 0 | 0 | 1 | 20 | 84.4 | - |
| pr5210-clean | #5210 | held_out | complete | - | - | 1 | 0 | 0 | 20 | 83.4 | - |
| pr5218-clean | #5218 | held_out | complete | - | - | 2 | 0 | 0 | 20 | 92.6 | - |
| pr5223-clean | #5223 | held_out | complete | - | - | 0 | 0 | 0 | 20 | 78.9 | - |
| pr5236-clean | #5236 | held_out | complete | - | - | 0 | 0 | 0 | 20 | 88.1 | - |
| pr5237-r1 | #5237 | held_out | complete | - | c4904598419 | 2 | 0 | 0 | 20 | 78.8 | - |
| pr5241-r1 | #5241 | held_out | complete | - | c4907708538 | 2 | 0 | 1 | 20 | 78.8 | - |
| pr5255-clean | #5255 | held_out | complete | - | - | 1 | 0 | 0 | 18 | 79.2 | - |
| pr5265-r1 | #5265 | held_out | complete | - | c4919350275 | 2 | 0 | 1 | 20 | 75.7 | - |
| pr5268-clean | #5268 | held_out | complete | - | - | 1 | 0 | 0 | 20 | 67.2 | - |
| pr5271-clean | #5271 | held_out | complete | - | - | 1 | 0 | 1 | 18 | 89.3 | - |
| pr5273-clean | #5273 | held_out | complete | - | - | 1 | 0 | 1 | 20 | 63.0 | - |
| pr5276-clean | #5276 | held_out | complete | - | - | 0 | 0 | 0 | 20 | 107.7 | - |
| pr5283-clean | #5283 | held_out | complete | - | - | 0 | 0 | 1 | 18 | 100.7 | - |
| pr5292-clean | #5292 | held_out | complete | - | - | 0 | 0 | 0 | 19 | 58.5 | - |
| pr5325-r1 | #5325 | held_out | complete | - | c4945585907 | 0 | 0 | 0 | 18 | 72.6 | - |
| pr5326-r1 | #5326 | held_out | complete | c4945814611 | - | 1 | 0 | 0 | 20 | 66.8 | - |

## pr2278-r1

- Extra OTHER at docs/cookbook/moss_tts.md:32-71: The cookbook embeds a full platform installation recipe (pinned PyTorch/torch_npu 2.10 / CANN 9.0 / SGLang 0.5.19 versions, a `git clone` of sglang, a commit checkout, patch application and a `PYTHONPATH` export) instead of linking the NPU installation guide, violating the repository convention that installation steps and platform software versions live in `docs/get_started/installation_npu.md` and that cookbooks link to that guide rather than duplicating versions and setup steps.
- Extra DOCS_MATCH_CODE at docs/cookbook/moss_tts.md:48-50: The recipe clones a branch named `release/v0.5.19`, but the pinned SGLang reference this repository verifies against is the tag `v0.5.19` (`install.sh` DEFAULT_SGLANG_REF and the other cookbooks use `--branch v0.5.19`); `release/v0.5.19` does not appear anywhere else in the repo, so the clone step may fail with an unknown-branch error and the documented recipe cannot be followed as written.

## pr2278-r3

- Extra CLAIMS_HAVE_EVIDENCE at docs/cookbook/moss_tts.md:322-322: The cookbook pins the platform software stack (SGLang 0.5.22 / CANN 9.1.0 / torch_npu 2.10.0.post6) for its reported NPU numbers, and that SGLang version is neither the guide's pinned release nor one the documented installer accepts.

## pr2535-r1

- Extra DOCS_MATCH_CODE at docs/developer_reference/pipeline.md:121-123: The doc says each stage derives its gather window "from its own per-call floor", implying an existing per-call latency floor knob that the window is computed from. No such floor exists: `gather_window_ms` is a plain class attribute on `BatchedSessionHooks` (default 0.0) that the hook author sets, and `SessionScheduler` simply converts it with `session_hooks.gather_window_ms / 1000`.

## pr2572-dev30

- Extra DOCS_MATCH_CODE at docs/cookbook/minicpm_o.md:47-51: The cookbook now presents this command as the only setup step for the browser demo (the prerequisite is just `Installation`), but `playground/realtime/app.py` imports `aiohttp` (and the deleted `playground/realtime/README.md` required an extra `pip install 'onnx==1.23.0' aiohttp soundfile scipy pyyaml pillow` step). `aiohttp` is not listed in `pyproject.toml` `[project].dependencies`; the only references to it are in `benchmarks/` and `playground/realtime/app.py` itself. A reader who follows the cookbook on a clean install can hit `ModuleNotFoundError: No module named 'aiohttp'`.

## pr2606-r1

- Extra OTHER at docs/get_started/installation_xpu.md:265-291: This PR adds an AuK recipe section (both `tencent/AuK` and `tencent/AuK-Flash`) to the XPU installation guide but leaves the guide's closing `Support status` note unchanged, so that note does not list AuK even though the guide now has a recipe for it. Installation-guide convention (from #4051): the `Support status` note lists every model that serves on the platform and the guide must have a recipe per listed model; when a PR adds a model recipe, the note must list it.
- Extra COOKBOOK_RECIPE at docs/get_started/installation_xpu.md:281-289: This PR places the AuK request recipe (and the same duration-requirement sentence) in the product installation guide, duplicating the AuK cookbook's own launch and `/v1/audio/speech` example instead of keeping model launch commands, model-specific request rules and tuning on the model page and linking from the guide (convention 1, #2278/#3439/#3932). Convention 2 of the review memory states model launch commands and model-specific limits belong in the model's cookbook under a platform section; the guide should carry only installation steps (drivers, runtime, pinned versions).

## pr2606-r2

- Extra DOCS_MATCH_CODE at docs/get_started/installation_xpu.md:263-289: The PR adds an AuK / AuK-Flash recipe section (and adds AuK/AuK-Flash to the supported-model list at line 15), but the `Support status` note at the end of the same guide still does not list AuK or AuK-Flash, and its single-card list omits them too, so the guide's authoritative support list contradicts the new recipe (convention 5: the support list must match the recipes).

## pr2769-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/minicpm_o.md:40-44: The cookbook pins a platform software stack (CANN 9.1.0 / torch 2.10 / torch_npu 2.10.0.post6 / SGLang 0.5.22) as the validated combination, instead of relying on the installation guide's version mapping; the installation guide states these are selectable, mutually compatible releases and its own TorchCodec helper script installs a PyTorch 2.11 stack, so the pinned torch 2.10 in the cookbook contradicts the guide a reader is sent to.

## pr2778-r1

- Extra OTHER at docs/benchmarks/fish_s2_pro_runtime.md:1-1: New documentation page is not listed in any toctree (docs/index.rst), which the repository requires for new pages; a grep for the page name finds no reference anywhere in the repo.

## pr2779-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_tts.md:139-147: Stale after this PR: the Qwen3-TTS cookbook still states that only CustomVoice uses the `full` prefill backend and that every checkpoint's ladder stops at 512, but this PR makes the `full` backend the default for Base checkpoints too and changes the Base ladder to 1,024 buckets (1.7B) or the full 8,192-token budget ladder (0.6B).
- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_tts.md:171-173: Stale after this PR: the cookbook says Base prefills keep the `breakable` backend until the full one is measured on them, but the PR now selects `CudaGraphBackend.FULL` for `base` checkpoints unconditionally in `generation_defaults`.
- Extra OTHER at docs/benchmarks/qwen3_tts_base_runtime.md:1-1: The new benchmark page is not added to any toctree or linked from another page: `docs/index.rst`'s Benchmarks toctree lists only `benchmarks/relay.md` and `benchmarks/qwen3_tts_leading_silence.md`, so the page is unreachable in the built documentation.

## pr2845-r1

- Extra COOKBOOK_RECIPE at docs/cookbook/nemotron_transcribe.md:20-26: The launch commands (lines 22 and 83) pass a machine-local placeholder path `/path/to/Nemotron-3.5-Transcribe-30B-A4B` to `--model-path` instead of a Hugging Face repo id. `resolve_model_path` supports repo ids (it calls `snapshot_download` for non-local paths), so the command as written is not copyable and cannot run on a fresh machine; the model itself has no repo id given anywhere in the PR, and the cookbook never says where the checkpoint should be obtained.

## pr2845-r2

- Extra COOKBOOK_RECIPE at docs/cookbook/nemotron_transcribe.md:21-25: The launch command uses a placeholder path `/path/to/Nemotron-3.5-Transcribe-30B-A4B` that exists only on the author's machine, rather than a Hugging Face repo id; the same placeholder is repeated in the 'Compile the encoder' recipe (lines 89 and 22). Readers cannot copy the command and have it download the checkpoint as-is.

## pr2859-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/moss_tts.md:116-117: The MOSS-TTS Delay pipeline config (`MossTTSPipelineConfig`, `extra="forbid"`) has no top-level `vocoder_cuda_graph` field, so the unprefixed key named here is only valid as a voсoder factory argument (`stages.vocoder.factory.vocoder_cuda_graph: false`), unlike MOSS-TTS Local where it is a pipeline-level field. A reader who copies `vocoder_cuda_graph: false` at the top level of a `moss_tts.yaml` will get a config validation error.

## pr2900-dev30

- Extra DOCS_MATCH_CODE at docs/get_started/installation_apple_silicon.md:39-41: The Apple Silicon installer page says this install path is intended for the Apple-Silicon Qwen3-ASR "MLX/Torch-MPS" paths, implying `./install.sh` sets up an MLX runtime for Qwen3-ASR. It does not: the installer only builds a Python 3.12 Torch/MPS environment (SGLang v0.5.21 with `all_mps` plus `sglang-omni`), and MLX is a separate native C++ path (`sglang_omni_mlx/native`, built by `sglang_omni_mlx/native/scripts/build_runtime.sh`, for Voxt) that runs without CUDA, PyTorch or Python. The legacy in-`sglang_omni` MLX backend was removed in #2725 and is explicitly not to be restored; the Qwen3-ASR cookbook's Apple Silicon section likewise documents only the Torch MPS path and never mentions MLX.

## pr3031-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_tts.md:72-78: This PR removed `--config examples/configs/qwen3_tts_0_6b_npu.yaml` from the Ascend NPU command even though the surrounding text describes the four NPU example configurations (Talker graphs, async vocoder decode, incremental codec graphs, `mem_fraction_static`, `max_running_requests: 16` for 0.6B Base, `1` for the other examples). Without the NPU config these documented settings do not apply; the command launches the generic default pipeline.

## pr3031-dev30

- Extra COOKBOOK_RECIPE at docs/cookbook/qwen3_tts.md:72-78: The Ascend NPU recipe no longer selects an NPU configuration: the `--config examples/configs/qwen3_tts_0_6b_npu.yaml` flag was removed from the only NPU command (and the list pointing at the other three `*_npu.yaml` files was deleted), so the section's command runs the generic CUDA config on NPU even though the surrounding text describes NPU example configurations with `attention_backend: ascend`, Talker graphs and `max_running_requests: 16`.
- Extra OTHER at docs/cookbook/qwen3_tts.md:378-378: The added link target `#first-audio-chunk-ramp` does not exist: `First-audio chunk ramp` on line 342 is bold paragraph text (`**First-audio chunk ramp**`), not a Markdown heading, so no anchor is generated for it.
- Extra OTHER at docs/cookbook/qwen3_tts.md:190-191: The layout instruction is truncated mid-sentence and a stray word `weights.` is left on its own line, so the sentence explaining the cost of the extra process no longer parses.

## pr3041-r1

- Extra COOKBOOK_RECIPE at docs/cookbook/minicpm_o.md:108-108: The three trailing options (`speculative_num_steps 3`, `speculative_eagle_topk 1`, `speculative_num_draft_tokens 4`) are written without the `--thinker.engine.` prefix required by the dotted per-stage CLI, so copying the flags as shown does not produce a runnable command.

## pr3046-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/personaplex.md:93-93: Stale after this PR: the bullet states that only CUDA captures Mimi decode graphs and that every other platform decodes eagerly, but this PR makes the NPU platform opt into the same codec decode graph capture, so NPU no longer decodes eagerly. The new bullet two lines below says the opposite.

## pr3046-r2

- Extra DOCS_MATCH_CODE at docs/cookbook/personaplex.md:95-95: Stale after this PR: the same sentence says non-CUDA platforms decode Mimi streaming decode eagerly, but this PR makes the NPU platform opt into codec decode graphs (`enable_codec_decode_graph()` now returns True), so on Ascend NPU the graph ladder is captured as well — as the new line 96 in the same list states, so the page now contradicts itself.

## pr3092-dev30

- Extra DOCS_MATCH_CODE at docs/developer_reference/full_duplex_interactive_model.md:259-259: The doc (here and line 69 of the same file) states that the core dependencies of `sglang-omni` already install `aiohttp`, so a reader who ran the CUA/manual install does not install it before starting `playground/realtime/app.py` or `playground/cascade/app.py`. `aiohttp` is not declared anywhere in the core dependency list of `pyproject.toml` (nor in any other `pyproject*.toml` or Dockerfile); the only `aiohttp` uses in the repository are direct top-level imports in the playground servers and benchmark scripts.

## pr3189-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/ming3_tts.md:23-23: The doc states that on CUDA both Tiny and 0.5B stream incremental PCM audio. At this PR head, the 0.5B (dense) checkpoint has `enable_dense_streaming: bool = False` by default and `create_tts_engine_executor` forces `use_streaming_vocoder = False` for dense checkpoints unless that flag is enabled, so 0.5B `stream=true` is served through complete-response decoding (full latents emitted at completion, no incremental chunks), not incremental streaming. Only Tiny returns incremental PCM audio by default.

## pr3192-dev30

- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_tts.md:88-91: The restored NPU section pins a platform software stack (SGLang 0.5.21, PyTorch 2.10.0, torch_npu 2.10.0) inside a model cookbook. The repository's supported NPU stack is SGLang 0.5.22 (pyproject_npu.toml `[tool.sglang-omni.npu] sglang-version`), and the NPU installation guide documents a PyTorch 2.11 stack; per the repository convention, platform version combinations live in docs/get_started/installation_npu.md and a cookbook links to the guide instead. A reader following this sentence would install versions the installer precheck rejects.
- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_tts.md:141-142: No Qwen3-TTS default of 4 request-build workers with pending depth 16 exists in the code. The only `request_build_max_workers` / `request_build_max_pending` defaults declared are for ASR models (arkasr 2/16, whisper_asr 8/16, fun_asr 8, qwen3_asr 8, moss_transcribe_diarize 8/16); the engine factory schema field defaults to None and the generic scheduler default is 1. Nothing under sglang_omni/models/qwen3_tts sets these values.

## pr3199-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_asr.md:164-164: The cookbook pins a platform software list (CANN 9.0 / A3, PyTorch/TorchNPU 2.10.0, SGLang 0.5.22) instead of leaving version combinations to the installation guide, and the CANN version it states (CANN 9.0) disagrees with the stack the linked guide actually installs for A3 (CANN 9.1.0).

## pr3205-clean

- Extra PERFORMANCE_EVIDENCE at docs/developer_reference/full_duplex_guide.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/developer_reference/full_duplex_guide.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr3258-clean

- Extra DOCS_MATCH_CODE at docs/developer_reference/full_duplex_guide.md:1607-1607: The `dialog` `language` row says an utterance is long enough to be "clear" when it has "at least 3 words" (and the paragraph at line 1602 now uses "clear utterance"/"shorter utterance" without ever defining the threshold). In the code, an utterance is also clear when it contains at least 3 Chinese, Japanese or Korean characters, with no word count: `is_clear = len(CJK_CHAR.findall(text)) >= MIN_LANGUAGE_CJK_CHARS or len(text.split()) >= MIN_LANGUAGE_WORDS` with `MIN_LANGUAGE_CJK_CHARS = 3` and `MIN_LANGUAGE_WORDS = 3`. A reader therefore expects a short Chinese/Japanese utterance such as "你好吗" (1 word, 3 CJK characters) to use the configured `language`, whereas the code updates the remembered language from the recognizer and ignores `dialog.language` for that turn.

## pr3295-r2

- Extra CLAIMS_HAVE_EVIDENCE at docs/cookbook/ming_tts.md:308-308: The NPU cookbook section pins a full CANN / torch / torch_npu / SGLang software stack in the model cookbook instead of linking the NPU installation guide; it also states a `torch 2.10` stack while the NPU guide's supported stack is the PyTorch 2.11 / CANN 9.1.0 combination installed by `scripts/npu/install_npu_torchcodec.sh`.

## pr3326-r1

- Extra DOCS_MATCH_CODE at docs/get_started/installation_xpu.md:221-222: The XPU launch command uses a local placeholder path `/path/to/Hy-SimulMT-30B-A3B` instead of the Hugging Face repo id; the command is not copyable as-is.
- Extra OTHER at docs/get_started/installation_xpu.md:214-214: This PR adds a Hy-SimulMT recipe to the Intel XPU installation guide but does not add Hy-SimulMT to the `Support status` note at the end of the guide, so the support list and the recipes disagree.

## pr3338-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/fishaudio_drama3.md:350-350: The doc states that any request not finished within `--request-timeout-s` gets 504, but for a streaming request the response headers and part of the body are already sent, so the server ends the stream early instead of returning 504; only non-streaming requests get 504.

## pr3363-dev30

- Extra DOCS_MATCH_CODE at docs/mlx/index.md:102-102: The page states that checkpoint pins go into `sglang_omni_mlx/native/ci/model_pins.json`, but the Qwen3-ASR family, Silero VAD and Sortformer checkpoints listed in this same page's supported-model table are pinned in `sglang_omni_mlx/native/ci/models.json`, which is what the provisioning script reads. `model_pins.json` contains neither the Qwen3-ASR checkpoints nor their revisions (the revision `313d850181767edf09f00a9c289becca70e58cd0` the quickstart instructs users to download exists only in `models.json`).

## pr3439-r1

- Extra NO_DUPLICATED_SHARED_CONTENT at docs/cookbook/zonos2.md:26-37: The `--no-deps` DAC codec install recipe (with the full hand-maintained dependency list and the `import dac` probe) is duplicated verbatim from the XPU installation guide. Two copies of the same package list will drift when the dependencies change, and the cookbook now carries installation steps rather than pointing at the platform guide.

## pr3439-r3

- Extra OTHER at docs/cookbook/zonos2.md:247-247: The relative link `../other_platforms/installation_npu.md` points to a path that does not exist in the repository; the Ascend NPU installation guide is at `docs/get_started/installation_npu.md` (the path other cookbooks use, e.g. `../get_started/installation_npu.md`).
- Extra DOCS_MATCH_CODE at docs/cookbook/zonos2.md:245-246: `enable_zonos2_torch_compile()` returning False only supplies a stage default; a user-provided engine override (`engine.enable_torch_compile: true`) still wins over it because `build_generation_batch_overrides` merges `{**stage_defaults, **incoming}`, so on NPU torch.compile is off by default rather than hard-disabled.

## pr3439-r4

- Extra OTHER at docs/cookbook/zonos2.md:15-15: Broken relative link: docs/other_platforms/installation_npu.md does not exist; the Ascend NPU installation guide lives at docs/get_started/installation_npu.md.
- Extra OTHER at docs/cookbook/zonos2.md:248-248: Broken relative link: docs/other_platforms/installation_npu.md does not exist; the Ascend NPU installation guide is docs/get_started/installation_npu.md.

## pr3700-dev30

- Extra OTHER at docs/basic_usage/asr.md:249-271: The WebSocket example reads a WAV file (`tests/data/query_to_cars.wav`) and sends its raw bytes as `input_audio_buffer.append` payloads, immediately before the text that says the example assumes the upload is already mono 16 kHz PCM16 and that other formats must be decoded first. A reader who copies the snippet feeds a RIFF/WAV container (header bytes plus container-encoded samples) to a session that treats the bytes as raw PCM16 and does not resample, so the first segment is corrupted and the request is silently wrong; the trailing note contradicts the code it annotates instead of fixing it.

## pr3721-dev30

- Extra COOKBOOK_RECIPE at docs/cookbook/qwen3_asr.md:22-24: The new sentence tells an Apple Silicon reader to download `Qwen/Qwen3-ASR-0.6B` "the same way" as the block directly above it, which includes `--revision 7278e1e70fe206f11671096ffdd38061171dd6e5`. That revision is the pinned snapshot of `Qwen/Qwen3-ASR-1.7B` (the only repo this commit is documented against everywhere else); running `hf download Qwen/Qwen3-ASR-0.6B --revision 7278e1e7...` will fail because the 0.6B repository has no such revision. The text also should state that the pinned 1.7B command is not to be used on that path.

## pr3737-dev30

- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_tts/platforms.md:11-11: The new cookbook page pins an Ascend software stack (SGLang 0.5.21, PyTorch 2.10.0, torch_npu 2.10.0) inline, while the Ascend installation guide the page links to documents a different validated stack (torch_npu 2.10.0.post6 / SGLang 0.5.22). Per the documentation convention, CANN / torch_npu / SGLang version combinations belong only in `docs/other_platforms/installation_npu.md`, and a cookbook should link to the guide rather than restate versions that drift.

## pr3752-clean

- Extra DOCS_MATCH_CODE at docs/cookbook/zonos3.md:11-11: Stale after this PR: the page now links Zonos3-Mini at huggingface.co/Zyphra/ZONOS3-Mini, but the installation requirement still tells readers their account must have access to the old gated staging repo `Zyphra-staging/Zonos3-Mini-Staging-Release`.
- Extra DOCS_MATCH_CODE at docs/cookbook/zonos3.md:19-19: Stale after this PR: the quick-start launch command still passes `--model-path Zyphra-staging/Zonos3-Mini-Staging-Release`, while the same page now links the model as `Zyphra/ZONOS3-Mini`.

## pr3794-r1

- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_xpu.md:700-704: The new XPU launch command uses the checkpoint id `Zyphra/ZONOS3-Mini`, while the only checked-in Zonos3 launch command and the Zonos3 installation requirements use the gated `Zyphra-staging/Zonos3-Mini-Staging-Release` and state the Hugging Face account must have access to that repo. A reader who copies the XPU command verbatim may fail to resolve/authenticate the checkpoint, or miss the required authentication.
- Extra PERFORMANCE_EVIDENCE at docs/other_platforms/installation_xpu.md:716-718: The 20 s startup-time figure on one Arc Pro B60 is stated with no link to a measurement or validation run in the PR or repository; the only checked-in startup-cost figure for this pre-capture is ~2.5 s on an H100 (sglang_omni/models/zonos3/stages.py:145), and the PR description records no XPU timing.

## pr3802-r1

- Extra OTHER at docs/cookbook/fun_cosyvoice3.md:127-129: The cookbook pins platform software versions (PyTorch 2.10.0, torch_npu 2.10.0.post6, SGLang 0.5.23) instead of linking to the NPU installation guide, which is where the CANN/torch/torch_npu version mapping lives and which states the components are not pinned; the new section has no link to ../other_platforms/installation_npu.md at all (conventions 2 and 6 of the repository docs conventions).

## pr3802-r2

- Extra COOKBOOK_RECIPE at docs/cookbook/fun_cosyvoice3.md:126-126: The new Ascend NPU cookbook section pins a PyTorch/torch_npu/SGLang version combination inside the model cookbook, and gives no link to the NPU installation guide, which is where those versions and the install/version mapping live (convention 2 and 6). The NPU stack versions are owned by `docs/other_platforms/installation_npu.md` and `pyproject_npu.toml` (`tool.sglang-omni.npu`), so this copy drifts whenever the guide or the pinned SGLang release changes.

## qwen3-tts-shared-usage-links

- Extra OTHER at docs/cookbook/qwen3_tts.md:98-98: The 'SSE clients' link points to `#sse-event-framing`, which is the section about the `--enable-speech-sse-named-events` startup flag and its framing table, not the SSE client request. The SSE client example (`curl -fS -N ... "stream_format": "sse"`) is in the preceding section `### Server-Sent Events (SSE)` (anchor `#server-sent-events-sse`).

## pr3971-clean

- Extra DOCS_MATCH_CODE at CONTRIBUTING.md:21-21: The guide tells contributors that a documentation change with no performance claim, marked `Performance: not applicable`, needs no measurements, but the audit marks any added docs text containing a bare percentage (e.g. "80%") as a performance claim and requires all 15 measurement fields regardless of the `not applicable` value.

## pr4051-r1

- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_xpu.md:749-749: The PR adds a YuE2 recipe section to the XPU installation guide, but the `Support status` note at the end of the same guide, which enumerates every model that serves on Intel XPU and needs a recipe per listed model, was not updated to include YuE2.
- Extra DOCS_MATCH_CODE at docs/cookbook/yue2.md:19-19: Stale after this PR: the cookbook now points Intel GPU readers at the XPU recipe (line 9), but this unchanged sentence states unconditionally that on one GPU the acoustic stage reads the AR weights from the AR stage's memory. This PR's change to `Yue2PipelineConfig.stage_factory_kwargs` disables the `shared_weights_dir` (and therefore weight sharing) on every non-CUDA platform, so on XPU, NPU, MUSA and MPS the acoustic stage loads its own full copy of the AR weights and the saving does not happen.

## pr4102-clean

Incomplete: replay error: FileNotFoundError: [WinError 206] The filename or extension is too long


## pr4143-r1

- Extra DOCS_MATCH_CODE at docs/cookbook/ming3_audio.md:85-85: Stale after this PR: this line states the DFlash draft always decodes synchronously, but this PR adds `supports_speculative_async_decode = True` to `Ming3AudioModelRunner` (which serves both MTP and DFlash) and forwards `async_decode_min_batch_size`, so a DFlash draft can now decode with overlap when `--thinker.factory.enable_async_decode true` is set. Line 42 was updated to say "decodes synchronously by default" for MTP, but the parallel statement for the draft was left absolute.

## pr4165-r1

- Extra DOCS_MATCH_CODE at docs/developer_reference/asr_bench.md:14-14: Stale after this PR: the SeedTTS ASR CI stage now has four presets, including ARK-ASR-3B, and adds the `run-ark-asr-3b` model label, so this page still says three models and omits the new label.
- Extra DOCS_MATCH_CODE at docs/developer_reference/asr_bench.md:396-396: Stale after this PR: there are now four SeedTTS ASR presets (ark, fun, qwen3, whisper), so running the three blocks above no longer covers every model CI can select; the ARK-ASR block is missing.

## pr4193-r1

- Extra DOCS_MATCH_CODE at docs/developer_reference/asr_bench.md:12-12: The SeedTTS ASR CI job runs at concurrency 32 per this table (and the page states it uses "the same datasets, concurrency and request settings as CI"); the CI test uses ASR_CI_CONCURRENCY = 96.
- Extra DOCS_MATCH_CODE at docs/developer_reference/ci_labels.md:267-267: Stale after this PR: the gate message this table quotes was changed by this PR to "No CI label found. Add run-lint-only, an ASR model label or a stage label: ...".
- Extra DOCS_MATCH_CODE at docs/developer_reference/ci_labels.md:7-7: Stale after this PR: the PR makes ASR model labels (e.g. `run-qwen3-asr-1.7b`, `run-moss-transcribe-diarize`) select the ASR job that tests the model, and rule 4 on line 182 now says so; the introduction still states unconditionally that a model label never selects a stage.

## pr4213-r1

- Extra COOKBOOK_RECIPE at docs/cookbook/moss_transcribe_diarize.md:239-239: The cookbook embeds a pinned platform-stack install step (`flashinfer-jit-cache==0.7.2`, `cu130` wheel index) instead of linking the installation/version guide. The repository convention is that installation steps and pinned software versions belong in the installation guide and the image/version mapping, not in a model cookbook, because the pin drifts whenever the stack is bumped (it is set by `pyproject.toml` and the base image, and `bump_version.md` describes it as moving with the image pin).

## pr4214-clean

- Extra OTHER at docs/basic_usage/omni.md:334-334: This shared section tells the reader to look in the model cookbook for stage defaults and YAML examples, but in this same PR the Qwen3-Omni cookbook's only YAML example (`stages: thinker: engine: max_running_requests: 16`) and its per-stage default discussion were removed from the cookbook and replaced by a pointer back to this very section. The reference is circular and the YAML example now lives six lines below in the same section.

## pr4235-clean

- Extra CLAIMS_HAVE_EVIDENCE at docs/developer_reference/full_duplex_guide.md:235-235: The new paragraph reports measured reply rates, key-point percentages and live first-audio medians for the profile but gives no hardware, model dtype, decoding settings, command or link to the eval scripts or conversation set that produced them (the PR description itself notes the eval scripts and conversation set are not included in the repository); it also counts 66 + 108 + 42 = 216 turns where 24 three-turn conversations are 72 turns, so the counts cannot be checked against the stated setup.

## fish-s2pro-wheel-config

- Extra COOKBOOK_RECIPE at docs/cookbook/fishaudio_s2_pro.md:171-173: The cookbook adds an Ascend NPU section claiming the CUDA launch command works on NPU, but the NPU installation guide has no S2-Pro recipe or entry in its model notes (only MiniCPM-o and MiniMax-Music3), so a reader following this section has no NPU configuration or dependency recipe to follow. Convention 5 requires the installation guide's support list and its per-model recipes to match the cookbooks that claim platform support.

## pr4302-r1

- Extra DOCS_MATCH_CODE at docs/basic_usage/mps_dp.md:207-210: The doc presents the bullet list as the complete set of conditions under which the measured profile applies ("only when all of the following hold"), but the implementation also refuses the profile when any stage's resolved environment sets one of the native-MPS-unsupported variables (`CUDA_VISIBLE_DEVICES`, `CUDA_DEVICE_ORDER`, `CUDA_MPS_PIPE_DIRECTORY`, `SGLANG_OMNI_WEIGHT_SHARE` via `stages.<stage>.env.*` / `env_defaults`). That condition is missing from the doc, so a reader with e.g. `stages.asr.env.CUDA_VISIBLE_DEVICES` in their config will expect the measured replicas and silently get one replica.

## pr4304-clean

- Extra DOCS_MATCH_CODE at docs/cookbook/minicpm_o.md:115-115: The page tells readers to pair `SGLANG_RAGGED_VERIFY_MODE=compact` with a flag `--thinker.engine.speculative_dspark_sps_table_path`, but no such server argument exists anywhere in the repository (no definition, no reference, no test), so the command a reader copies from this line cannot be accepted by `serve`.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/minicpm_o.md:107-107: The page reports specific speedup ranges (1.26–1.46x speech, 1.13–1.21x text) for the DSpark draft without linking the benchmark, its command, baseline definition (no-draft server with the same flags) or measurement configuration. The claim cites a PR number (#3782) only in the PR description, not on the page, and the numbers do not appear anywhere in the repository, so a reader cannot check or reproduce them.

## pr4309-clean

- Extra DOCS_MATCH_CODE at docs/cookbook/fishaudio_drama3.md:127-127: The page describes the sample as a `/v1/tts` request, but SGLang-Omni serves no `/v1/tts` route; the speech routes registered on the server are `/v1/audio/speech`, `/v1/audio/speech/{request_id}`, `/v1/audio/speech/batch` and the `/v1/audio/speech/stream` WebSocket. A reader who tries to POST the snippet to `/v1/tts` gets 404, and the only endpoint that takes `input`/`references` (not `text`) is `/v1/audio/speech`.

## pr4309-dev30

- Extra DOCS_MATCH_CODE at docs/cookbook/fishaudio_drama3/tuning.md:44-44: The tuning page states the engine's default GPU memory share is 0.70, but the Drama 3 pipeline config sets the tts_engine stage's default gpu_memory_fraction to 0.65 (TTS_ENGINE_GPU_MEMORY_FRACTION = 0.65). The same page contradicts itself two sections later ("the engine's and the vocoder's `gpu_memory_fraction` together (0.65 and 0.15 by default)").
- Extra DOCS_MATCH_CODE at docs/cookbook/fishaudio_drama3/tuning.md:63-63: The page tells the reader to keep "the engine's default share of 0.70", but the engine stage's default gpu_memory_fraction is 0.65 in Drama3PipelineConfig, so there is no 0.70 default to keep.
- Extra DOCS_MATCH_CODE at docs/cookbook/fishaudio_drama3/tuning.md:40-40: The doc gives the vocoder's default GPU memory share as 0.10, but VOCODER_GPU_MEMORY_FRACTION is 0.15 in the Drama 3 pipeline config (and the same page's Non-Streaming Requests section states "0.65 and 0.15 by default").

## pr4317-clean

- Extra PERFORMANCE_EVIDENCE at docs/basic_usage/mps_dp.md:245-248: The RTX 4090 D section says its numbers are "counted with the rules of the B200 table", and the B200 rules state that every count was served "once for each of three arrival seeds" with one value per seed. The Qwen3-ASR 1.7B row reports only two values per column (1571 / 1398 and 1132 / 1161), while the MOSS-Transcribe-Diarize row reports three (911 / 706 / 707, 906 / 1150 / 1146); the Qwen3-ASR measurement therefore does not have the three arrival seeds the stated methodology requires.

## pr4428-clean

- Extra DOCS_MATCH_CODE at docs/developer_reference/full_duplex_guide.md:1184-1184: Stale after this PR: this profile's realtime `response.done` can now also report status `incomplete` with reason `max_output_tokens` (when the model stopped at `max_tokens`) and status `failed` with reason `speech_error` (when the speech service failed). The event table still presents the reason set as only `stop`, `empty_turn` and `interrupted`, while the PR's own guide text (line 1736) and the bridge code add the two new outcomes.

## pr4472-clean

- Extra DOCS_MATCH_CODE at docs/developer_reference/full_duplex_guide.md:1229-1229: Stale after this PR: the profile `qwen3-asr-qwen3.8-27b-vivian-tts-tool` now sets `required_call_opening`, so `OpenAIChatGenerator.request_body` no longer sends `tool_choice: required`; it sends `tool_choice: auto` together with an assistant message holding the call opening and `continue_final_message: true`. The unchanged statement two paragraphs above the PR's new paragraph now contradicts both the code and the new paragraph ("The request asks for `tool_choice: auto`"), so a reader cannot tell whether the model is constrained by a required choice or by the prefilled opening.

## pr4476-clean

- Extra DOCS_MATCH_CODE at docs/get_started/voxt-tutorials/en/start.md:19-19: The Beta series is not `2.1.3-beta.YYYYMMDD.N`: the beta workflow derives the version from the `mygo.json` version bumped by one patch. Now that this PR sets `mygo.json` to `2.1.3`, every Beta built from `main` after the merge is `2.1.4-beta.YYYYMMDD.N`. The page (and the new `TestTutorialBetaGuidance`, which enforces `cfg.Version + "-beta."`) names a series that stops existing the moment 2.1.3 is released.
- Extra DOCS_MATCH_CODE at docs/get_started/voxt-tutorials/start.md:19-19: Chinese page makes the same wrong claim: the beta workflow bumps `mygo.json`'s patch number by one, so with this PR's `2.1.3` version in `mygo.json` the Betas built from `main` are `2.1.4-beta.YYYYMMDD.N`, not `2.1.3-beta.YYYYMMDD.N`.

## pr4516-clean

- Extra DOCS_MATCH_CODE at benchmarks/README.md:675-675: The added text describes `conversation.item.truncate` as sent "when truncation is supported", which does not hold for native full-duplex endpoints: in the implementation `truncate_supported` is only true for `legacy` unconditionally or `turn_based` with affirmative `supports_truncate`, and is always False for `native` — even though native endpoints such as MiniCPM-o 4.5 advertise `"supports_truncate":true` (see guide line 96). Moreover `PlaybackTimelineBuffer.cancel_unplayed` is never called on the `native` path, so native sessions never send a truncate or update server playback history on interruption.

## pr4547-clean

- Extra DOCS_MATCH_CODE at docs/get_started/installation.md:136-136: The doc recommends installing the `flashinfer-cubin` package into a pip/uv or source environment, but the project explicitly forbids `flashinfer-cubin` in the environment: pyproject.toml states "Do NOT add flashinfer-cubin: PyPI has no matching cubin, and any leftover cubin wheel fails MiniMax DIT import", and the MiniMax Music 3 README tells users to `uv pip uninstall -y flashinfer-cubin` because a leftover cubin wheel breaks the import. A reader who follows the new instruction ends either with a failed install (no matching cubin for the pinned `flashinfer_python==0.7.2`) or with a working environment silently broken for MiniMax Music 3.

## pr4555-clean

- Extra PERFORMANCE_EVIDENCE at docs/basic_usage/mps_dp.md:264-264: The H200 section attributes every measurement in the table (including MOSS-Transcribe-Diarize) to sglang-omni a385eac6, but the PR's own version note says MOSS-Transcribe-Diarize was measured with 'this PR on main 6da0589b3, with the default DFlash draft', not at a385eac6.

## pr4572-r1

- Extra DOCS_MATCH_CODE at docs/developer_reference/full_duplex_guide.md:68-72: Stale after this PR: the per-setting table for the `session` variant in the Full-Duplex Guide enumerates every other `speech.*` field of `MiniCPMODuplexSpeech` (`dtype`, `enable_dit_torch_compile`, `n_timesteps`, `enable_chunk_cuda_graph`, `gather_window_ms`) but has no row for the new `speech.enable_fused_qkv` setting the PR introduces, so this configuration reference is now incomplete for the duplex pipeline.

## pr4580-clean

- Extra DOCS_MATCH_CODE at docs/developer_reference/full_duplex_guide.md:198-198: Following this migration for the Qwen3-Omni session graph fails graph validation: the guide only tells the reader to point `dialog` at `turn_detection:session`, but the example `dialog` also keeps `input:pcm16` and `input:session`, and `validate_fused_endpoint_graph` rejects any node that combines raw `input` PCM16 with `turn_detection:session`, or raw `input:session` with `turn_detection:session_internal`. The dialog's PCM must be routed through `turn_detection:pcm16` and its session controls through `turn_detection:session_internal`, which the doc does not say.

## pr4606-r1

- Extra DOCS_MATCH_CODE at docs/design/whisper_beam_search.md:63-63: The note states that the `beam_width` range [1, 16] is enforced with HTTP 400, but on `/v1/audio/transcriptions` the range is enforced by FastAPI form validation (`beam_width: int | None = Form(default=None, ge=1, le=MAX_BEAM_WIDTH)`), and the app registers no `RequestValidationError` handler, so an out-of-range `beam_width` returns FastAPI's default HTTP 422, not 400. Only the `beam_width > 1` server-side rejections (temperature, stream, detect_language, chunking, translations, speculative) return 400.

## pr4751-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/whisper_asr.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/whisper_asr.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr4765-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/qwen3_omni.md:279-279: The doc says the "Overlap" row is reproduced by setting only `enable_async_decode: true`, implying prefills are not drained in that row. Under this PR, with a DFlash draft and overlap enabled, `prefill_drain_below_batch_size` unset resolves to `sys.maxsize`, so setting `enable_async_decode: true` alone produces the draining default, i.e. the "Default" row, not the "Overlap" row. Reproducing the overlap-only sweep leg requires setting `prefill_drain_below_batch_size` to 0 or 1 (which the doc itself says never drain).

## pr4793-clean

- Extra DOCS_MATCH_CODE at docs/cookbook/moss_transcribe_diarize.md:240-240: Stale after this PR: the two-replica H100 MPS profile for MOSS-Transcribe-Diarize no longer exists. This PR deletes the H100 MOSS-Transcribe-Diarize ReplicaProfile from sglang_omni/mps/replica_profiles.py (and examples/mps_dp/h100/moss_td_h100_dp2.yaml), so a launch on an H100 keeps the model's own config, which serves the DFlash draft; the profile no longer turns speculative decoding off.

## pr4879-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/minicpm_o.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/minicpm_o.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr4884-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/firered_tts3.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/firered_tts3.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.
- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_xpu.md:927-930: Stale after this PR: the PR adds a new FireRedTTS3 recipe section to `installation_xpu.md` (line 684), but the `Support status` note at the end of the guide still enumerates the models that serve on XPU and does not list FireRedTTS3 (nor the single-card list on line 929). Per the repository convention, the support note must list every model that has a recipe in the guide.

## pr4903-clean

- Extra CLAIMS_HAVE_EVIDENCE at docs/other_platforms/installation_xpu.md:464-464: The eager-decode behavior matches the code (XPU does not override `enable_codec_decode_graph`, whose base default is `False`), but the comparative performance rationale "graph replay barely beats eager decode" is stated as a fact without any measurement, hardware/software version, or link to evidence, so a reader cannot validate why Higgs runs eagerly on XPU.

## pr4971-dev30

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/moss_transcribe_diarize.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/moss_transcribe_diarize.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr5063-r2

- Extra OTHER at docs/other_platforms/installation_xpu.md:1120-1121: Convention 5 (installation guide's support list must match its recipes): this PR adds a `### Haru (full-duplex speech-to-speech, single XPU)` recipe section to installation_xpu.md (line 722) but does not add Haru to the `Support status` note at the end of the same guide, so the guide's authoritative supported-model list omits the model the new section just validated.
- Extra COOKBOOK_RECIPE at docs/other_platforms/installation_xpu.md:753-756: The concurrency expectation contradicts the launch command given just above (lines 736-741), which passes no `--max_sessions`. Haru's default is `max_sessions = 1`, and that value is what the realtime deployment uses as `max_connections`, so with the documented command a *second* concurrent session is refused with 503, not a third. Two concurrent sessions (and the 65,536-token KV it needs) requires `--max_sessions 2`, which the recipe never mentions.

## pr5064-r1

- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_xpu.md:743-745: This PR adds a MIBURI recipe section to the XPU installation guide, but the guide's 'Support status' note at the end still does not list MIBURI among the models that serve end-to-end on Intel XPU, so the guide's support list and its recipes now disagree.

## pr5065-r1

- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_xpu.md:764-764: The PR adds a per-model recipe section (Fish Audio Drama 3) to the XPU installation guide, but the guide's closing `Support status` note (lines 1195-1201) still lists every other served model and does not list Fish Audio Drama 3. Repository convention #5 requires the support list to match the guide's recipes in both directions.

## pr5081-r1

- Extra COOKBOOK_RECIPE at docs/cookbook/qwen3_omni.md:27-27: The NPU section instructs readers to point `--model-path` at a local checkpoint directory, while the NPU installation guide's documented Docker flow mounts weights at `$MODEL_DIR:/models`, so the local path used in the example (`/home/weights/...`) cannot be assumed and the repo-id form used everywhere else in the page works as-is.

## pr5081-dev30

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/companies/other.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/companies/other.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr5101-r1

- Extra NO_DUPLICATED_SHARED_CONTENT at docs/other_platforms/installation_xpu.md:854-856: The PR adds a new ELLSA 2 recipe section to the XPU installation guide, but the guide's `Support status` note at the end of the file, which lists the models that serve on XPU and is expected to match the guide's recipe sections (repository convention #5), still does not mention ELLSA 2. A reader who consults the support list to learn what runs on XPU will not see ELLSA 2 listed, even though a validated recipe for it is now in the same file.

## pr5101-r2

- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_xpu.md:854-856: This PR adds an ELLSA 2 recipe section to the XPU installation guide, but the guide's `Support status` note at the end does not list ELLSA 2 among the models that serve end-to-end on Intel XPU, so the guide's support list and its recipes disagree (repository convention 5: the installation guide's support list must match its recipes; when a PR adds a model recipe, the note must list it).

## pr5101-r3

- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_xpu.md:854-856: This PR adds a new XPU recipe section for ELLSA 2 to the installation guide, but the `Support status` note at the end of the same guide (which lists every model with a recipe that serves end-to-end on XPU) was not updated with ELLSA 2, so the support list and the guide's recipes now disagree. (Repository convention 5 of the docs conventions: when a PR adds a model recipe the Support status note must list it.)
- Extra OTHER at docs/other_platforms/installation_xpu.md:854-894: The ELLSA 2 model launch commands, per-platform tuning (`max_open_sessions 3`, `ONEDNN_PRIMITIVE_CACHE_CAPACITY=4096`), latency numbers and accuracy notes were added to the XPU installation guide instead of the ELLSA 2 cookbook's XPU section; the cookbook only gained a link back to this recipe. Repository convention 1 of the docs conventions requires model launch commands and model-specific limits/tuning for a platform to live in that model's cookbook under a platform section (e.g. `### Ascend NPU`), because readers look for them on the model page and the installation guide's copy drifts.

## pr5144-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/ming3_asr.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/ming3_asr.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr5144-r2

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/ming3_asr.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/ming3_asr.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr5166-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/flashhead.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/flashhead.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr5182-r1

- Extra COOKBOOK_RECIPE at docs/other_platforms/installation_xpu.md:355-379: The installation guide gains a full model-specific launch recipe (the four-card MTP draft launch, with per-setting memory tuning, 16-slot and mem-fraction guidance, startup/peak-memory numbers and the eager oneCCL fallback) for one model, while the model's own cookbook only gets a one-paragraph pointer. Per the repository convention, model launch commands, model-specific limits and tuning for a platform belong in the model's cookbook under a platform section (e.g. `### Intel XPU` / `### Ascend NPU`), and the installation guide covers only the platform stack; readers looking for how to serve Nemotron Transcribe's draft on the model page will not find it there.

## pr5200-r1

- Extra COOKBOOK_RECIPE at docs/cookbook/fun_cosyvoice3.md:117-117: The CPU section points readers at the shared `Prerequisites` section for the SoX and CosyVoice steps without warning that the Prerequisites block also contains `uv pip install -e ".[fun-cosyvoice3]"`, which under the CPU install resolves against the CUDA `pyproject.toml` (CPU installs run with `pyproject_cpu.toml` that has no `fun-cosyvoice3` extra) and can replace the CPU torch build. The Ascend NPU section of the same file explicitly guards against this with 'the editable install there uses the CUDA requirements manifest on Linux, so use the installer above instead'; the new CPU section does not, while its own previous sentence says the extra is unavailable and the packages must be installed directly.

## pr5210-clean

- Extra CLAIMS_HAVE_EVIDENCE at docs/cookbook/haru.md:88-88: The cookbook states a runtime rate (2 of 32 calls returned text without audio) and attributes it to Haru-122B, with no link to the roadmap item (P0-4) or any recorded evidence. The PR's own measured data in the description are on Haru-4B (3 seeds, 180 s calls) and never state the model or the 32-call count behind the P0-4 figure, so the model attribution and the count cannot be checked from anything in the repository; the cookbook's own Benchmark results section (lines 127-136) documents only per-frame latency, not a text-without-audio rate.

## pr5218-clean

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/dots_tts.md:1-1: Performance claim is missing comparable evidence: Command, Load, Repeats, Raw results.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/dots_tts.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr5237-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/magenta_rt3.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra OTHER at docs/other_platforms/installation_xpu.md:1356-1357: Stale after this PR: the PR adds a Magenta RealTime 3 recipe section to the XPU installation guide, but the guide's 'Support status' note still omits Magenta RealTime 3 from the list of models that serve end-to-end on Intel XPU. Repository convention 5 requires the support list to match the guide's recipes: when a PR adds a model recipe, the note must list it.

## pr5241-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/qwen3_omni.md:1-1: Performance claim is missing comparable evidence: Before, After, Command.
- Extra DOCS_MATCH_CODE at docs/cookbook/qwen3_omni.md:310-310: The cue is stated too broadly: a request is refused only when it samples (temperature above 0 with `top_k` other than 1) and asks for more than one token. With `top_k` 1 the XPU greedy verify serves the request even when `temperature` is above 0, so the cookbook's condition is wider than the check in `speculative_request_error`. The XPU guide states the correct condition at installation_xpu.md:1147 and 1398.

## pr5255-clean

- Extra DOCS_MATCH_CODE at docs/get_started/voxt-tutorials/en/start.md:13-13: Stale after this PR: the Voxt tutorial tells readers to find Voxt 2.0 in the README News section and click Download, but this PR moved the Voxt 2.0 entry (and its only Download link) into the collapsed "Earlier news" block and replaced the top News entry with Voxt 2.2.0, which has no Download link.

## pr5265-r1

- Extra PERFORMANCE_EVIDENCE at docs/cookbook/fishaudio_realtime1_mini.md:1-1: Performance claim is missing comparable evidence: Baseline commit, Head commit, Before, After, Unit, Command, Hardware, Software, Model, Dataset, Config, Load, Repeats, Raw results, Quality.
- Extra PERFORMANCE_EVIDENCE at docs/cookbook/fishaudio_realtime1_mini.md:1-1: Speech performance evidence does not use the SeedTTS baseline and does not explain the choice.

## pr5268-clean

- Extra DOCS_MATCH_CODE at docs/cookbook/fishaudio_realtime1_mini.md:91-91: The 960 ms of audio kept before speech is the default of the configurable `lookback_ms` option (range 320–3200 ms on `FishDialogConfig`), not a fixed value Fish always keeps; the cookbook states it as an absolute.

## pr5271-clean

- Extra PERFORMANCE_EVIDENCE at docs/developer_reference/full_duplex_guide.md:1-1: Performance claim is missing comparable evidence: Command.

## pr5273-clean

- Extra OTHER at docs/other_platforms/installation_xpu.md:926-930: The PR adds a Fish Audio Realtime1-Mini recipe section (and a link to it from the cookbook), but the guide's `Support status` note at the end of the file still lists only "Fish Audio S2-Pro" among the Fish models and does not include Realtime1-Mini, so the guide's support list no longer matches its recipes (repository convention 5).

## pr5326-r1

- Extra DOCS_MATCH_CODE at docs/other_platforms/installation_npu.md:362-362: The doc sends the reader to 'StageGroup startup logs' for each worker PID, but the startup logging in the pipeline runner (e.g. the CPU thread fallback plan log) reports process logical names and CPU counts/threads, not OS PIDs; a reader following the instruction has no PID to pass to `taskset -apc PID`.
