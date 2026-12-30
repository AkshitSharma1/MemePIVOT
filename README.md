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
  <a href="https://huggingface.co/datasets/AkshitSharma/MemeCF"><img src="https://img.shields.io/badge/Hugging_Face-MemeCF-FFD21E?style=flat-square&amp;logo=huggingface&amp;logoColor=000" alt="MemeCF on Hugging Face"></a>
  <a href="#citation"><img src="https://img.shields.io/badge/Cite-BibTeX-475569?style=flat-square" alt="Citation: BibTeX"></a>
  <a href="https://github.com/AkshitSharma1/MemePIVOT/stargazers"><img src="https://img.shields.io/github/stars/AkshitSharma1/MemePIVOT?style=flat-square&amp;color=eab308" alt="GitHub stars"></a>
</p>

<br>

**Official repository** for our paper, "[*Small Cues, Big Consequences: Learning Pivotal Cues for Multimodal Meme Classification*](https://aclanthology.org/2026.findings-emnlp.1329/)" (**MemePIVOT**), accepted to **EMNLP 2026 (Findings)**.

**MemePIVOT** combines local word–patch alignment, global CLIP context and evidential fusion for harm, hate and sarcasm classification.

<br>

## MemePIVOT Code

We provide the MemePIVOT code and benchmark checkpoints to reproduce the results reported in the paper. Run the commands below from the repository root. Replace `harm` with `hate`, `sarcasm`, `harmeme`, or `pridemm` for the other benchmarks.

1. **Install the dependencies** for the CUDA 12.1 environment used in our experiments

   ```bash
   python -m pip install -r code/requirements.txt
   ```

2. **Precompute and store the embeddings-**

   ```bash
   python code/precompute.py --dataset harm --csv /path/to/dataset.csv \
     --images /path/to/images --output /path/to/embeddings.pt --split all --device cuda
   ```

3. Download the checkpoint for your benchmark and run the following command to evaluate it

   ```bash
   python code/evaluate.py --dataset harm --checkpoint /path/to/checkpoint.ckpt \
     --csv /path/to/dataset.csv --features /path/to/embeddings.pt --split test
   ```

   **Alternatively, to train from scratch- use the below command**

   ```bash
   python code/evaluate.py --train --dataset harm --csv /path/to/dataset.csv \
     --features /path/to/embeddings.pt --output-dir /path/to/training_run --device cuda
   ```

<table width="100%">
  <thead>
    <tr>
      <th width="480" align="left">Benchmark</th>
      <th width="480" align="center">Checkpoint</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td>MemeCF-Harm</td>
      <td align="center">Coming Soon</td>
    </tr>
    <tr>
      <td>MemeCF-Hate</td>
      <td align="center">Coming Soon</td>
    </tr>
    <tr>
      <td>MemeCF-Sarcasm</td>
      <td align="center">Coming Soon</td>
    </tr>
    <tr>
      <td>HarMeme</td>
      <td align="center">Coming Soon</td>
    </tr>
    <tr>
      <td>PrideMM</td>
      <td align="center">Coming Soon</td>
    </tr>
  </tbody>
</table>

<br>

## MemeCF dataset

**Pivotal Cues and Counterfactual Reasoning for Multimodal Understanding**

**MemeCF** contains **9,895 annotated meme records** spanning **harm, hate and sarcasm**, with pivotal cues, proposed minimal label-flipping edits and supporting rationales. It supports research on **multimodal understanding, content safety and counterfactual reasoning**.

- **Multimodal safety:** study how small image and text cues affect harmful or hateful meaning.
- **VLM evaluation:** study classification, cue identification and explanations grounded in memes.
- **Counterfactual reasoning:** identify small edits intended to reverse a meme's label.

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

This work, encompassing **MemePIVOT** and the **MemeCF** dataset, is licensed under [CC BY-ND 4.0](https://creativecommons.org/licenses/by-nd/4.0/).
