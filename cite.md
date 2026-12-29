# Credits & References

## Source Repositories

| Repo | Usage | License |
|------|-------|---------|
| [SteveKGYang/VAD-VAE](https://github.com/SteveKGYang/VAD-VAE) | VAE architecture adapted for GroupVAE encoder/decoder structure | MIT |
| [chinhsuanwu/mobilevit-pytorch](https://github.com/chinhsuanwu/mobilevit-pytorch) | MobileViT-XXS student model architecture | Apache 2.0 |
| [lucidrains/vit-pytorch](https://github.com/lucidrains/vit-pytorch) | ViT implementation reference and distillation patterns | MIT |
| [ehtisham-sadiq/Crowd-Emotion-Recognition](https://github.com/ehtisham-sadiq/Crowd-Emotion-Recognition) | Deployment reference (PyTorch + Streamlit web app) | MIT |
| [serengil/deepface](https://github.com/serengil/deepface) | Face detection in the original version | MIT |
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

- **FER2013**: public facial expression dataset, used to train and check the student
- **Wikimedia Commons videos**: 22 clips for the VAE and LSTM, listed with authors and licences in `data/videos.csv`
- **Page sample clips**: two 15 s cuts, re-encoded. "Chicago Pride Parade 2026" by AlphaBeta135, CC0, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Chicago_Pride_Parade_2026_112916.webm). "Football supporters" by Alper Çuğun, [CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Football_supporters.webm)
- **Font**: Schibsted Grotesk, SIL Open Font Licence 1.1 (`web/public/fonts/OFL.txt`)

## Pretrained Models

- `google/vit-base-patch16-224` from HuggingFace Model Hub
- [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) face detector from OpenCV Zoo (MIT). The page runs a copy with a free input size (`web/src/models/yunet_free_size.onnx`)
- [ONNX Runtime Web](https://github.com/microsoft/onnxruntime) 1.31.1 (MIT) runs the face finder and the student in the browser; its wasm files ship with the page
- [HSEmotion](https://github.com/HSE-asavchenko/face-emotion-recognition) `enet_b0_8_best_vgaf` (Apache 2.0), used only for comparison in `scripts/diagnose_faces.py`
- [FERPlus](https://github.com/microsoft/FERPlus) votes for the FER2013 photos, used only to check labels in `scripts/diagnose_faces.py`
