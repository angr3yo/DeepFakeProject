# Evidence-Centric Synthetic Media Forensics

Code for **"Evidence-Centric Synthetic Media Forensics: A Unified Cross-Domain Framework for Explainable Authenticity Assessment"**, accepted and presented at IEEE RICE 2026.

**Authors:** Nithya Gauri Shastry, Nitali Rajesh, Dr. Chetana Srinivas (PES University, Bengaluru)

Most deepfake detectors return only a real/fake label. This framework extracts evidence from images, video and audio, weights each source by how reliable it is, and produces a continuous **Forensic Authenticity Score (FAS)** with a risk level and a readable report.

## How it works

| Module | Evidence | Approach |
|---|---|---|
| A | Image, spatial | EfficientNet-B0 with Grad-CAM |
| B | Image, frequency | FFT and DCT through ResNet-18, with gradient saliency |
| C | Video, temporal | Attention-pooled frame sequences with a motion branch |
| D | Audio, spectral | CNN on log-Mel and MFCC features, with activation-based saliency |

Each module outputs a 256-dimensional evidence vector. A reliability score, from classifier confidence and Shannon entropy, weights each vector before fusion. Rule-based reasoning then turns the fused evidence into the FAS.

## Results

| Exp. | Setup | n | Accuracy | F1 | AUC |
|---|---|---|---|---|---|
| E1 | Spatial only | 4,478 | 0.9444 | 0.9443 | 0.9883 |
| E2 | Frequency only | 4,478 | 0.9272 | 0.9276 | 0.9804 |
| E3 | Spatial + frequency (concat) | 4,478 | 0.9544 | 0.9543 | 0.9920 |
| E3b | Spatial + frequency (reliability-weighted) | 4,478 | 0.9511 | 0.9511 | 0.9911 |
| E4 | Video temporal only | 1,043 | 0.9866 | 0.9884 | 0.9992 |
| E5 | Video + audio (concat) | 1,043 | 0.9990 | 0.9992 | 1.0000 |
| E6 | Naive concat (no reliability) | 1,043 | 0.9990 | 0.9992 | 1.0000 |
| E7 | Reliability-weighted fusion | 1,043 | 1.0000 | 1.0000 | 1.0000 |
| E8 | Train FF++, test CelebDF (video) | 900 | 0.4589 | 0.5427 | 0.5152 |
| E9 | Train CelebDF, test GenImage (spatial) | 19,500 | 0.6653 | 0.4843 | 0.6903 |
| E9b | Train CelebDF, test GenImage (frequency) | 19,500 | 0.1930 | 0.2176 | 0.1171 |

### Limitations

- **E1-E7 are likely optimistic.** The evidence modules were trained on part of the same data these experiments test on. For example, modules C and D trained on about 85% of the FakeAVCeleb clips, and E4-E7 use features from all of them.
- **E4-E7 test pairs are not independent.** The 5,212 video-audio pairs come from at most 1,200 videos, so the same video can appear in both train and test.
- **The leakage checks only cover part of this.** AUC stayed at 0.9999 on an identity-disjoint split and fell to 0.5745 +/- 0.0093 when labels were shuffled within each identity. Both checks re-split the final classifier only, not the evidence modules. Notebook 15 also flags a possible remaining confound.
- **Cross-dataset generalisation is weak (E8-E9b).** Frequency evidence in particular does not transfer to unseen generators.

This is research code, not a tool for making real decisions about whether media is authentic.

## Notebooks

Run in order.

| Notebook | Purpose |
|---|---|
| `01` - `03` | Preprocess images, video and audio |
| `04` - `07` | Train evidence modules A-D. `06_..._1` is the training run for module C, `06_module_C_video_temporal` evaluates it and extracts features |
| `08` | Threshold tuning |
| `09` | Explainability |
| `10` | Reliability scoring |
| `11` | Evidence fusion |
| `12` | Reasoning, FAS and report |
| `13` | Ablation experiments (E1-E9b) |
| `14` - `15` | Leakage investigation |
| `16` | Draft report generator (uses placeholders when an input is missing) |
| `paper_figures` | Figures used in the paper |

Images are removed from notebook outputs because they can show faces from licensed datasets. Text outputs, including metrics, are kept.

## Setup

Developed on macOS with Python 3.11.

```bash
git clone https://github.com/angr3yo/DeepFakeProject.git
cd DeepFakeProject
python3.11 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Then update the project path at the top of each notebook to match your machine.

## Data

Datasets and trained weights are not included. Get each dataset from its owners and follow their terms.

| Dataset | Source |
|---|---|
| FaceForensics++ | https://github.com/ondyari/FaceForensics |
| Celeb-DF | https://github.com/yuezunli/celeb-deepfakeforensics |
| FakeAVCeleb | https://github.com/DASH-Lab/FakeAVCeleb |
| GenImage | https://github.com/GenImage-Dataset/GenImage |
| LAV-DF | https://github.com/ControlNet/LAV-DF |
| ASVspoof 2021 | https://www.asvspoof.org/index2021.html |
| DFDC | https://ai.meta.com/datasets/dfdc/ |

Place them in `datasets/`.

## Acknowledgement

Developed at PI Labs, PES University, under the mentorship of Dr. Chetana Srinivas.
