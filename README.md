<div align="center">

# Small Cues, Big Consequences: Learning Pivotal Cues for Multimodal Meme Classification

### [Akshit Sharma](https://github.com/AkshitSharma1), Prashant W. Patil

</div>

<p align="center">
  <a href="assets/memepivot_feature_extraction.png"><img src="assets/memepivot_feature_extraction.png" alt="Original Figure 1 from the paper: frozen CLIP feature extraction and text-mask-guided patch retention." width="100%"></a>
</p>

<p align="center">
  <a href="https://aclanthology.org/2026.findings-emnlp.1329/"><img src="https://img.shields.io/badge/EMNLP_2026-2563eb?style=flat-square" alt="Paper: EMNLP 2026"></a>
  <a href="https://arxiv.org/pdf/2609.26907"><img src="https://img.shields.io/badge/PDF-arXiv%3A2609.26907-b31b1b?style=flat-square" alt="PDF on arXiv"></a>
  <a href="#memecf-dataset"><img src="https://img.shields.io/badge/Dataset-MemeCF-0f766e?style=flat-square" alt="MemeCF dataset"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-475569?style=flat-square" alt="Citation: BibTeX"></a>
  <a href="https://github.com/AkshitSharma1/MemePIVOT/stargazers"><img src="https://img.shields.io/github/stars/AkshitSharma1/MemePIVOT?style=flat-square&amp;color=eab308" alt="GitHub stars"></a>
</p>

<br>

**Official repository** for our paper, "[*Small Cues, Big Consequences: Learning Pivotal Cues for Multimodal Meme Classification*](https://aclanthology.org/2026.findings-emnlp.1329/)" (**MemePIVOT**), accepted to **EMNLP 2026 (Findings)**.

**MemePIVOT** combines local word–patch alignment, global CLIP context and evidential fusion for harm, hate and sarcasm classification. **MemeCF** contains 9,895 examples with cue-focused counterfactual annotations.

## MemeCF dataset

| Task | Train | Val | Test | Total | Download |
|:--|--:|--:|--:|--:|:--|
| Harm | 2,263 | 302 | 453 | **3,018** | [Download ZIP](https://github.com/AkshitSharma1/MemePIVOT/releases/download/memecf-harm-v1.0.0/MemeCF_Harm.zip) |
| Hate | 2,467 | 329 | 493 | **3,289** | [Download ZIP](https://github.com/AkshitSharma1/MemePIVOT/releases/download/memecf-hate-v1.0.0/MemeCF_Hate.zip) |
| Sarcasm | 2,691 | 359 | 538 | **3,588** | [Download ZIP](https://github.com/AkshitSharma1/MemePIVOT/releases/download/memecf-sarcasm-v1.0.0/MemeCF_Sarcasm.zip) |

Alternatively, the complete **MemeCF** dataset can be downloaded from [Hugging Face](https://huggingface.co/datasets/AkshitSharma/MemeCF).

## Citation

```bibtex
@inproceedings{sharma-patil-2026-small,
  title = "Small Cues, Big Consequences: Learning Pivotal Cues for Multimodal Meme Classification",
  author = "Sharma, Akshit and Patil, Prashant W",
  booktitle = "Findings of the Association for Computational Linguistics: EMNLP 2026",
  year = "2026",
  pages = "28158--28175",
  doi = "10.18653/2026.findings-emnlp.1329",
  url = "https://aclanthology.org/2026.findings-emnlp.1329/"
}
```

## License

This work, encompassing **MemePIVOT** and the **MemeCF** dataset, is licensed under [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/).
