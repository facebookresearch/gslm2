# Model zoo

The [GSLM2 collection on Hugging Face](https://huggingface.co/collections/facebook/gslm2)
includes the [paper](https://arxiv.org/abs/2611.01143), the SpidR 2.0 encoder,
and four multi-stream GSLM2 models. The single-stream SLMs are available
via the direct downloads below.

## SpidR 2.0 encoder

The [SpidR 2.0 encoder](https://huggingface.co/facebook/spidr-2.0) has
approximately **90M parameters** and was trained on **LibriSpeech-960h**.
The Hugging Face checkpoint contains only the model state.

You can also download the [checkpoint](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/spidr-2.0/final.pt)
and [configuration](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/spidr-2.0/config.json) directly.
Keep `config.json` beside `final.pt` when loading the encoder. Package details
are provided in the [model card](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/spidr-2.0/README.md)
and [manifest](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/spidr-2.0/manifest.json).

Use the [native environment](environment.md#native-environment) and follow
[speech-unit extraction](reproducing.md#unit-extraction-slm--gslm2-inputs).
In the extraction config, set `checkpoint` to the downloaded `final.pt` and
`model_type` to `spidr`.

## Spoken language models

The spoken language models use units from the encoder above. **SLM** uses
layer 7; **GSLM2** uses six aligned streams from layers 5–10, in that order.

| Model | Training data | Paper scale | Actual parameters | Hugging Face | Direct downloads |
|---|---|---|---:|---|---|
| SLM | Libri-Light 600h | 90M | 87,026,688 | — | [Weights](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-slm_codes-l7_ll-600h_125m/model.pt) · [Config](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-slm_codes-l7_ll-600h_125m/config.yaml) |
| SLM | Libri-Light 6K h | 300M | 304,939,008 | — | [Weights](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-slm_codes-l7_ll-6kh_350m/model.pt) · [Config](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-slm_codes-l7_ll-6kh_350m/config.yaml) |
| SLM | Libri-Light 60K h | 1.2B | 1,213,857,792 | — | [Weights](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-slm_codes-l7_ll-60kh_1b/model.pt) · [Config](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-slm_codes-l7_ll-60kh_1b/config.yaml) |
| GSLM2 | Libri-Light 600h | 90M | 96,309,504 | [facebook/gslm2-90m](https://huggingface.co/facebook/gslm2-90m) | [Weights](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_ll-600h_125m/model.pt) · [Config](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_ll-600h_125m/config.yaml) |
| GSLM2 | Libri-Light 6K h | 300M | 315,472,128 | [facebook/gslm2-300m](https://huggingface.co/facebook/gslm2-300m) | [Weights](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_ll-6kh_350m/model.pt) · [Config](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_ll-6kh_350m/config.yaml) |
| GSLM2 | Libri-Light 60K h | 1.2B | 1,229,392,128 | [facebook/gslm2-1.2b](https://huggingface.co/facebook/gslm2-1.2b) | [Weights](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_ll-60kh_1b/model.pt) · [Config](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_ll-60kh_1b/config.yaml) |
| GSLM2 | Conversational speech 6M h | 6.5B | 6,480,210,176 | [facebook/gslm2-6.5b](https://huggingface.co/facebook/gslm2-6.5b) | [Weights](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_cs-6mh_7b/model.pt) · [Config](https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2/checkpoints/lm/spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_cs-6mh_7b/config.yaml) |

The paper scales **90M, 300M, 1.2B, and 6.5B** correspond to the OPT presets
`125m`, `350m`, `1b`, and `7b`, respectively, in the config filenames and
direct download paths. Each released `model.pt` is the best retained checkpoint
according to validation `nll_loss`. Its training step and selection score are
recorded in `manifest.json`.

### Download and verify

Use the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)
to download a complete package. For example, to get GSLM2 300M:

```bash
MODEL=gslm2-300m
MODEL_DIR="./checkpoints/$MODEL"
hf download "facebook/$MODEL" --local-dir "$MODEL_DIR" &&
  (cd "$MODEL_DIR" && sha256sum -c SHA256SUMS)
```

For the encoder, set `MODEL=spidr-2.0` instead. Use the `SHA256SUMS` from
the same source as the files you download. The two sources package the
encoder and metadata differently.

For a direct download of GSLM2 300M, use the `350m` preset path:

```bash
GSLM2_BASE_URL=https://dl.fbaipublicfiles.com/shared/devai/assets/gslm2
MODEL=spidr2-ms-slm_codes-l5-l6-l7-l8-l9-l10_ll-6kh_350m
MODEL_DIR="/path/to/checkpoints/$MODEL"
mkdir -p "$MODEL_DIR"
for filename in model.pt config.yaml units.json README.md manifest.json LICENSE SHA256SUMS; do
  curl -fL "$GSLM2_BASE_URL/checkpoints/lm/$MODEL/$filename" \
    -o "$MODEL_DIR/$filename" || exit 1
done
(cd "$MODEL_DIR" && sha256sum -c SHA256SUMS)
```

For the encoder, use `checkpoints/spidr-2.0/` and download `final.pt`,
`config.json`, `README.md`, `manifest.json`, `LICENSE`, and `SHA256SUMS`.
Verify from the downloaded encoder directory with `sha256sum -c SHA256SUMS`.

### Loading and evaluation

Use the [LM environment](environment.md#lm-environment) with fairseq2 0.7 and
PyTorch 2.9, the versions used to verify the released packages.

Load `model.pt` with the matching `config.yaml`. Each package's `README.md`
provides a Python loading example and checksum verification instructions.
For data preparation and training, use a full
[LM experiment template](../configs/lm/README.md).

For [generative evaluation](generative-evaluation.md), set
`speech.model_checkpoint` to the downloaded `model.pt` and
`speech.model_config` to its matching `config.yaml`. Follow the guide to prepare
prompts and calibrate generation temperature on the development split.

To train the models required for audio generation, follow the
[speech synthesis guide](https://github.com/facebookresearch/gslm2/blob/main/docs/synthesis.md).
[Duration predictor](https://huggingface.co/coml/gslm2-duration-predictor)
and [unit vocoder](https://huggingface.co/coml/gslm2-vocoder) checkpoints trained
with the code in this repository are available separately on Hugging Face.
These checkpoints differ from those used in the paper but perform similarly.

## External baselines used in the paper

- [SpidR official checkpoint](https://github.com/facebookresearch/spidr).

## License

Released checkpoints are distributed under CC-BY-NC-4.0. See the `LICENSE`
in each package and the [repository license](../LICENSE).
