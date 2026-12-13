# yesdoo TH

**Thai speech recognition for recorded audio** · [ภาษาไทยและสมการ](METHOD.th.md) · [Hugging Face](https://huggingface.co/yesdoo/yesdoo-TH) · [Open in Colab](https://colab.research.google.com/github/yesdoo/yesdoo-TH/blob/main/yesdoo-TH.ipynb)

**yesdoo TH ถอดเสียงภาษาไทยเป็นข้อความ** โดยเลือกใช้ส่วนเสริม LoRA เมื่อเสียงคล้ายการบันทึกด้วยไมโครโฟนที่อยู่ไกลผู้พูด ลองได้ใน Colab หรือเปิดหน้าเว็บบนเครื่องตัวเองเพื่ออัดเสียงและเทียบกับโมเดลฐาน

A decoder update can help a microphone across the room and hurt a microphone close to the speaker. This project tests a simple question. Can we use the sound of a recording to decide when to apply that update?

[yesdoo](https://huggingface.co/yesdoo) built a rank-8 decoder adapter and a small audio classifier on the frozen [iApp OpenThai2.1 ASR Offline](https://huggingface.co/iapp/OpenThai2.1-ASR-Offline-20261212) recognizer. A single decision from the first segment selects the decoder weights for the entire file. The system transcribes Thai speech offline after setup. It does not translate languages, label speakers or train on your recordings.

## Try it

**Colab** · Open the [Thai notebook](https://colab.research.google.com/github/yesdoo/yesdoo-TH/blob/main/yesdoo-TH.ipynb) and run the cells in order. The notebook verifies the code and model files against embedded SHA-256 hashes. Upload only a WAV that you are comfortable sending to a Google runtime.

**Local** · Use a fresh Python 3.13 environment. The repository includes both learned components. The download step fetches about 3.3 GB of public iApp weights and associated files at a pinned revision. You can run on CPU or a compatible CUDA device.

```bash
git clone https://github.com/yesdoo/yesdoo-TH.git
cd yesdoo-TH
python -m pip install -r requirements.txt
python download.py base
python demo/studio.py
```

Open [127.0.0.1:8765](http://127.0.0.1:8765/) in Chrome. Record speech or choose a file up to three minutes long. Compare automatic selection, the unmodified recognizer and always-on LoRA on the same audio. This local demo processes audio in memory and binds only to the loopback address. Set `YESDOO_PORT` to change the port.

For the command line, replace `speech.wav` with your own recording.

```bash
python transcribe.py --conditional --beams 5 speech.wav
python transcribe.py --base --beams 5 speech.wav
python transcribe.py --beams 5 speech.wav
```

Use `--beams 1` for greedy decoding. Without `--conditional` or `--base`, the CLI applies the adapter on every file. Use the supplied loader because the two weights alone cannot run as a standalone Transformers pipeline.

## Results

We measured weighted character error rate (CER) on **38,493 clips** across six Thai evaluation groups. Lower is better. Each comparison uses the same audio, segmentation and local scorer.

| Decoding | iApp base | Always-on LoRA | yesdoo TH conditional |
|---|---:|---:|---:|
| Greedy | 12.235% | 12.312% | 12.222% |
| Five beams | 12.050% | 12.122% | **12.027%** |

The preselected experiment applied LoRA to every clip with greedy decoding. It increased error by 0.077 percentage points. In a secondary experiment, automatic selection with five beams reduced error by **0.0225 percentage points** relative to the matching base, using unrounded scores. The paired 95% interval for the change was −0.040 to −0.004 points, without correction for multiple comparisons.

Most of the gain came from distant microphones. Their CER fell from 43.678% to 43.452%, with improvements in 8 of 11 meetings. Errors remain common in these conditions. Check transcripts before relying on them.

Paxa PoopeyASR FP32 reached 13.734% in our evaluation. The iApp backbone is about 16 times its size and already accounts for most of the gap. These are independent six-group scores. The [Thai ASR Leaderboard](https://thai-asr-leaderboard.visai.ai/) includes a seventh lecture group and has not evaluated this checkpoint. **No official rank is claimed.**

[Full experiments](EXPERIMENTS.md) · [Per-domain counts](evidence/beam-study/beam-results.json) · [Meeting analysis](evidence/meeting-analysis.json) · [Paxa comparison](evidence/beam-study/paxa-comparisons.json)

## How it works

### 1. Decide from the audio

The frozen encoder produces 1,280 channels. We concatenate channel-wise means and standard deviations over all positions and over the first 64 positions. We standardize these 5,120 features using training statistics and clip them to the range from −8 to 8 to obtain $z$.

$$
p = \sigma(w^\top z + b), \qquad g=\mathbf{1}[p \geq 0.90]
$$

The logistic classifier learned from 19,702 training views, including 11,668 distant-microphone examples. Its score estimates resemblance to that recording condition. It does not predict transcript accuracy. For a long file, a microphone change after the first segment can leave the wrong choice in effect. See [gate.py](gate.py) and [transcribe.py](transcribe.py).

### 2. Apply one decoder update

$$
W_{\mathrm{eff}}=W+2gBA,\qquad A\in\mathbb{R}^{8\times1280},\quad B\in\mathbb{R}^{1280\times8}
$$

At $g=0$ the decoder uses the original weight $W$. At $g=1$ it adds the learned rank-8 update. The factor 2 is the LoRA scale. We adapt the query and value projections in self-attention and cross-attention across four decoder layers. The 16 sites add 327,680 learned parameters. The classifier adds 5,121 coefficients. Both paths still require the frozen 808,878,080-parameter recognizer. See [adapter.py](adapter.py) and the [LoRA paper](https://arxiv.org/abs/2106.09685).

### 3. Train the adapter

For the selected checkpoint, $y$ is the transcript label, $q$ is the frozen recognizer's token distribution on the same audio, and $r$ is the adapted distribution. With cross-entropy $H$, the per-token objective is

$$
L_{\mathrm{token}}=0.75\,H(y,r)+0.25\,H(q,r).
$$

We average over labeled tokens in each clip, then over clips. The selected run used step 1,200 and no cross-microphone target. The classifier was fitted separately. See [optimize.py](optimize.py), [selection.json](selection.json) and the [locked configuration](evidence/lock.json).

### 4. Measure transcription errors

$$
\mathrm{CER}_{\mathrm{weighted}}=100\sum_{d=1}^{6}\lambda_d\frac{S_d+D_d+I_d}{N_d}.
$$

Each group pools substitutions, deletions and insertions over the reference character count. The weights for FLEURS, Isan, TVSpeech, GigaSpeech 2 Thai, near meetings and distant meetings are 15%, 15%, 17.5%, 17.5%, 25% and 10%. [statistics_asr.py](statistics_asr.py) implements the aggregation and paired bootstrap.

## Check the evidence

```bash
python audit.py
python meeting_analysis.py
```

These checks recompute the statistics from stored counts without a GPU or access to Paxa weights. They do not rerun recognition. See [EXPERIMENTS.md](EXPERIMENTS.md) for training, scoring, latency and 59 paired follow-up trials. [METHOD.th.md](METHOD.th.md) explains the equations and architectural comparison in Thai.

## Credits and terms

Based on OpenThai2.1 ASR Offline made available by iApp Technology Co., Ltd. under the OpenThai Community License 1.1. Modified by yesdoo.

Read [LICENSE](LICENSE) and [NOTICE](NOTICE), including the upstream conditions on commercial use and redistribution. [NECTEC LOTUSDIS](https://huggingface.co/datasets/nectec/LOTUSDIS) and [Google FLEURS](https://huggingface.co/datasets/google/fleurs) supplied training material. Additional evaluation sources are credited in [EXPERIMENTS.md](EXPERIMENTS.md). We distribute the yesdoo adapter, audio classifier, code and numeric evidence. Base weights, gated Paxa files, dataset recordings and transcripts are excluded.
