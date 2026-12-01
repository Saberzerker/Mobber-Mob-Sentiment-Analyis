# Credits & References

## Source Repositories

| Repo | Usage | License |
|------|-------|---------|
| [SteveKGYang/VAD-VAE](https://github.com/SteveKGYang/VAD-VAE) | VAE architecture adapted for GroupVAE encoder/decoder structure | MIT |
| [chinhsuanwu/mobilevit-pytorch](https://github.com/chinhsuanwu/mobilevit-pytorch) | MobileViT-XXS student model architecture | Apache 2.0 |
| [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) | ViT implementation reference and distillation patterns | MIT |
| [ehtisham-sadiq/Crowd-Emotion-Recognition](https://github.com/ehtisham-sadiq/Crowd-Emotion-Recognition) | Deployment reference (PyTorch + Streamlit web app) | MIT |
| [serengil/deepface](https://github.com/serengil/deepface) | Face detection and extraction (RetinaFace backend) | MIT |
| [huggingface/transformers](https://github.com/huggingface/transformers) | ViT-base-patch16-224 pretrained backbone | Apache 2.0 |

## Papers

| Paper | Contribution |
|-------|-------------|
| Kingma & Welling (2014). "Auto-Encoding Variational Bayes." ICLR. | VAE framework and reparameterization trick |
| Hinton et al. (2015). "Distilling the Knowledge in a Neural Network." arXiv. | Knowledge distillation with soft targets |
| Romero et al. (2015). "FitNets: Hints for Thin Deep Nets." ICLR. | Feature-level distillation via learned projections |
| Mehta et al. (2021). "MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer." arXiv. | MobileViT architecture |
| Dosovitskiy et al. (2021). "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale." ICLR. | ViT architecture |
| Yang et al. (2023). "VAD-VAE: Disentangled Variational Autoencoder for Emotion Recognition." IEEE TAC. | VAD-disentangled latent space design |
| Russell & Mehrabian (1977). "Evidence for a three-factor theory of emotions." Journal of Research in Personality. | VAD emotion mapping norms |

## Datasets

- **Synthetic data** used for VAE and LSTM training (generated in notebook)
- **FER2013** (planned): Public facial expression dataset from Kaggle for knowledge distillation
- **AffectNet** (planned): Large-scale facial expression dataset with valence-arousal annotations

## Pretrained Models

- `google/vit-base-patch16-224` from HuggingFace Model Hub
- RetinaFace face detector via DeepFace library
