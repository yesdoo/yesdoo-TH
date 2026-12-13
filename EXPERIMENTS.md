# yesdoo TH experiments

[Model and quick start](README.md) · [วิธีทำงานและสมการ](METHOD.th.md)

## What changed

| Five-beam setting | Six-domain CER ↓ |
|---|---:|
| Unmodified iApp backbone | 12.050% |
| LoRA on every recording | 12.122% |
| Select LoRA from audio | **12.027%** |

The conditional system improved far-field error in eight of eleven meetings. The pooled effect on far-field recordings was −0.226 percentage points. Removing any one meeting left a difference between −0.279 and −0.179 points. Run `python meeting_analysis.py` to reconstruct [the session analysis](evidence/meeting-analysis.json). These analyses are exploratory. The benchmark provider has not evaluated this checkpoint. No official rank is claimed.

## Interpreting the results

For the lowest measured error in this study use `python transcribe.py --conditional --beams 5 speech.wav`. The greedy, always-on adapter was the original locked candidate. The conditional and five-beam results are secondary. Five-beam selection reached 12.027% versus 12.050% for the base with the same decoding settings. The difference computed before rounding the two scores is about −0.0225 percentage points, with a paired 95% interval of [−0.040, −0.004]. This small estimate is unadjusted for multiple comparisons. Most of the advantage over Paxa comes from the much larger upstream system.

To check the evidence offline run `python audit.py` from the extracted directory with Python and NumPy installed. It reconstructs the reported differences and intervals using stored integer edit counts. It does not require audio, access to gated weights or a GPU.

## Independent six-domain evaluation

Character error rate (CER) in percent, lower is better. Differences are percentage points, adapted minus base. The two arms use identical waveforms, encoder features, prompts, greedy decoding and a common local scorer. We report the model selected on development material even if the test results favor the base.

| Domain | Clips | Base | Adapted | Difference |
|---|---:|---:|---:|---:|
| FLEURS Thai | 1,021 | 5.812 | 5.653 | -0.159 |
| Isan | 499 | 5.304 | 5.347 | +0.043 |
| TVSpeech | 570 | 6.013 | 6.325 | +0.312 |
| GigaSpeech 2 Thai | 8,823 | 10.019 | 10.148 | +0.129 |
| LOTUSDIS near | 16,548 | 13.496 | 13.617 | +0.120 |
| LOTUSDIS far | 11,032 | 43.885 | 43.756 | -0.129 |
| **Weighted** | **38,493** | **12.235** | **12.312** | **+0.077** |

The 95% paired bootstrap interval for the weighted difference is [+0.024, +0.134] points. We share meeting resampling weights across near and far microphones and run 10,000 draws. The interval addresses sampling of evaluation material only.

We ran Paxa PoopeyASR directly on all 38,493 files using the same normalization and segmentation. FP32 reached 13.734% and INT8 13.742%. The candidate minus FP32 difference was -1.421 percentage points, 95% paired interval [-1.625, -1.211]. The unmodified iApp backbone minus Paxa FP32 difference was -1.498 points. The backbone is roughly 16 times as large as Paxa. Please distinguish its inherited performance from the effect of training the adapter.

For a direct comparison obtain your own authorized [Paxa checkpoint and config](https://huggingface.co/paxalabs/paxa-poopeyasr-50m/tree/8663a4bceb31ca0c7993a786dd1ea7fbb418c220) and [Apache-licensed inference code](https://github.com/paxalabs/paxa-poopeyasr/blob/26d86bd5278c104311cfb3eba140cbf1915dd7aa/src/poopeyasr/infer.py). Run after generating the benchmark ID lists and test files. No gated files are included.

~~~bash
python reference_paxa.py --model /path/to/paxa --infer /path/to/infer.py --precision fp32 --out fp32-evidence --workers 2
python compare_models.py fp32-evidence evidence
python reference_paxa.py --model /path/to/paxa --infer /path/to/infer.py --precision int8 --out int8-evidence --workers 2
python compare_models.py int8-evidence evidence
~~~

The [Paxa paper](https://arxiv.org/pdf/2612.05198) reports 13.33% on the same six groups. Our independent normalization produces different results from the maintainers' published measurements. It gives 16.89% on [iApp's public Edge hypotheses](https://huggingface.co/iapp/OpenThai2.1-ASR-Edge-20261205/tree/3791e157165e9f72d1c7010858de5228203be860/benchmark) compared with 16.45% from their published per-group values. We do not apply a correction factor. The [seven-domain leaderboard](https://thai-asr-leaderboard.visai.ai/) includes a separate lecture domain that requires permission. There is no official submission.

## Exploratory audio-based selection

The adapter helped distant speech on the development split. We then trained a logistic classifier on frozen encoder features from 19,702 training recordings. At a threshold of 0.90 it chooses between the unchanged base and the adapter once per recording. This was a secondary experiment. The primary checkpoint and the table above stay fixed.

| Measure | Conditional system |
|---|---:|
| Development criterion | 17.526% |
| Test clips using the adapter | 11,033 / 38,493 |
| Six-domain CER | 12.222% |
| Difference from base, 95% paired interval | -0.013 pp [-0.029, +0.002] |
| Difference from always applying the adapter | -0.090 pp [-0.145, -0.039] |
| Difference from Paxa FP32 | -1.511 pp [-1.710, -1.311] |

The paired interval crosses zero. The data do not establish a reliable improvement over the backbone. The rule may learn properties of particular microphones. [See activation counts and paired estimates.](evidence/gate-study/report.json)


## Five-beam decoding

We separately tested the backbone's stored beam width without retraining or changing the selection. Results are percentages on the same 38,493 files.

| Setting | Frozen | Always | Conditional |
|---|---:|---:|---:|
| Greedy | 12.235 | 12.312 | 12.222 |
| Five beams | 12.050 | 12.122 | 12.027 |

[Paired analysis](evidence/beam-study/beam-results.json) · [Comparison with Paxa](evidence/beam-study/paxa-comparisons.json)

After reproducing both greedy arms and the routing decisions, run the following for this analysis.

~~~bash
python beam5.py
python beam_results.py . beam-study beam-analysis
python transcribe.py --conditional --beams 5 speech.wav
~~~


## Matched replications

We measured an additional 59 pairs on three panels of previously unused LOTUSDIS segments. The cross arm adds a target from the corresponding near microphone to the far-channel training loss. Each pair uses the same seed for the control and cross arms. J uses the development weights. Each panel receives the same weight in the summary. The reported intervals model variation across seeds conditional on the fixed panels.

| Panel | Pairs | Base J | Control J | Cross J | Change in J | Far CER change |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 20 | 16.515 | 16.671 | 16.720 | +0.048 | +0.243 |
| 2 | 19 | 17.237 | 17.448 | 17.426 | -0.023 | -0.075 |
| 3 | 20 | 17.497 | 17.679 | 17.706 | +0.027 | +0.092 |

The cross arm changed validation J by +0.018 pp with a 95% seed interval of [-0.006, +0.041] and far-field error by +0.087 pp with a 95% seed interval of [-0.001, +0.175]. The paired difference is uncertain for the composite criterion. There were 0 unpaired runs. [All matched seeds](evidence/replications/summary.json)

The first command recomputes the summary on CPU. The second retrains every recorded pair after preparing the primary training data and its roster. It requires substantial GPU time and an additional 90 GB of disk.

~~~bash
python repeat_analysis.py score evidence/replications replicated.json
python repeat_analysis.py replay evidence/replications/summary.json
~~~

## One recording at a time

An A100 40 GB processed 1,086 clips with the conditional five-beam decoder after warming up. Median latency was 501.9 ms per recording and the 95th percentile was 2382.5 ms. This is 11.56 audio seconds per second of processing. Time begins at a 16 kHz waveform and ends at decoded text. The measurement excludes file access, resampling and initialization.

Compared with the batched study, one routing decision changed and 97 clips had different edit counts or reference lengths. The full tables above retain the original batched results. To reproduce the [timing check](evidence/latency.json) run `python latency.py --rounds 181` after the paired evaluations.

## Reproduce in a clean copy

Use a fresh working copy with an A100-class GPU, about 80 GB host memory and at least 150 GB free storage for training. This downloads public material and runs a compute-intensive search. The reusable feature cache contains all preliminary candidates. Before optimization we exclude an entire training session that shared speaker labels with evaluation audio. Adaptation uses up to 19,702 recordings. The backbone has prior exposure to several corpus training partitions.

~~~bash
python download.py base fit test
python idlist.py
python references.py
python calibration.py
python cache.py
python isolate.py
python split_audit.py
python decoding.py
python optimize.py pilot
python ablate.py
python search.py
python finalists.py
python evaluate.py
python statistics_asr.py
python gate.py fit dev route
python route_results.py . new-routing
~~~

The scorer verbalizes digit strings, expands the repetition mark, normalizes Unicode and case, and removes whitespace, punctuation and symbols. It pools edits per group and selects the lower per-clip error ratio for alternative Isan spellings. Revisions are pinned in download.py. The model selection rule is frozen before testing.

## Sources and conditions

- [NECTEC LOTUSDIS](https://huggingface.co/datasets/nectec/LOTUSDIS) and [Google FLEURS](https://huggingface.co/datasets/google/fleurs) supply adaptation and evaluation data.
- [Typhoon AI Isan](https://huggingface.co/datasets/typhoon-ai/thai-dialect-isan-dataset), [TVSpeech](https://huggingface.co/datasets/typhoon-ai/TVSpeech) and [GigaSpeech 2 Thai](https://huggingface.co/datasets/speechcolab/gigaspeech2-test) are evaluation sources.
- The derivative is subject to the [OpenThai Community License 1.1](LICENSE) and applicable upstream [notices](NOTICE). Review those terms for commercial use and redistribution. No affiliation with or endorsement by the other research groups is implied. No full checkpoints, dataset recordings, customer data or transcripts are included.
