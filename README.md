<div align="center">


# Small Cues, Big Consequences: Learning Pivotal Cues for Multimodal Meme Classification
### [Akshit Sharma](https://github.com/AkshitSharma1), Prashant W. Patil

</div>


<p align="center">
  <a href="assets/memepivot_feature_extraction.png"><img src="assets/memepivot_feature_extraction.png" alt="Original Figure 1 from the paper: frozen CLIP feature extraction and text-mask-guided patch retention." width="100%"></a>
</p>

<div align="center">

**[Paper](https://aclanthology.org/2026.findings-emnlp.1329/)** · **[PDF](https://arxiv.org/pdf/2609.26907)** · **[Dataset](#memecf-dataset)** · **[Citation](#citation)**

</div>

<br>

**Official repository** for our paper, "[*Small Cues, Big Consequences: Learning Pivotal Cues for Multimodal Meme Classification*](https://aclanthology.org/2026.findings-emnlp.1329/)" (**MemePIVOT**), accepted to **EMNLP 2026 (Findings)**.

**MemePIVOT** combines local word–patch alignment, global CLIP context and evidential fusion for harm, hate and sarcasm classification. **MemeCF** contains 9,895 examples with cue-focused counterfactual annotations.

## MemeCF dataset

| Task | Train | Val | Test | Total | Download |
|:--|--:|--:|--:|--:|:--|
| Harm | 2,263 | 302 | 453 | **3,018** | **Soon** |
| Hate | 2,467 | 329 | 493 | **3,289** | **Soon** |
| Sarcasm | 2,691 | 359 | 538 | **3,588** | **Soon** |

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
