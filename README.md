# [Clinically-adapted quality-aware template matching for CT intracranial hemorrhage segmentation](https://www.sciencedirect.com/science/article/pii/S1361841526005037?dgcid=coauthor)

## Abstract

Automatic intracranial hemorrhage (ICH) segmentation is essential for clinical diagnosis, surgical planning, and prognosis assessment. Although computed tomography (CT) is widely used for the emergency evaluation of intracranial hemorrhage, current segmentation methods encounter significant challenges. These include difficulty in accommodating variations in lesion scale and substantial cross-center and cross-scanner domain discrepancies in open-world environments. To address these limitations, we introduce CLINTM-CT, a quality-aware template-matching framework designed for CT-based ICH segmentation. CLINTM-CT generates templates directly from CT images and constructs a local–global perspective by modeling the CT image–template matching relationship. Each CT image is divided into multiple local templates, and a hierarchical Transformer is employed to extract features from both the CT image and its templates. Given the high noise, pronounced structural variations, and complex deformations present in CT images, a Quality-Aware Template Selection (QATS) strategy is developed to identify high-quality templates that provide more informative local evidence for lesion segmentation. Building on this, a Quality-Aware Feature Enhancement Module (QAFEM) is proposed to extract internal cues from these high-quality templates. Experimental results on Multi-source ICH (MS-ICH) and three independent external datasets show that CLINTM-CT achieves competitive segmentation performance and maintains stable performance across previously unseen datasets.

## Method

CLINTM-CT segments intracranial hemorrhage in head CT scans. A shared Swin Transformer encodes each axial slice and the local templates cropped from it.

- **Quality-Aware Template Selection (QATS)** ranks templates by the strength and spatial concentration of their matches to the full slice.
- **Quality-Aware Feature Enhancement Module (QAFEM)** uses the selected template to refine the full-slice features before decoding.

![CLINTM-CT architecture](assets/clintmct_architecture.png)

## Evaluation on Hemorrhage-Positive Slices

To generate `test1.csv` from paired NIfTI volumes in `images/` and `masks/`, run `python -m datasets.extract_test_dataset images masks`.

Use a separate directory for each case. The CSV can list all slices or only those with hemorrhage.

```csv
image_path,mask_path
images/case01/image_0000.png,masks/case01/mask_0000.png
images/case01/image_0001.png,masks/case01/mask_0001.png
```

```bash
python test.py --test test1.csv --checkpoint checkpoints/best.pt
```

## Citation

If you find this project helpful, please consider citing our paper and starring the repository.

```bibtex
@article{TU2027104434,
  title   = {Clinically-adapted quality-aware template matching for {CT} intracranial hemorrhage segmentation},
  author  = {Hang Tu and Jie Gui and Wen Sha and Lei Li and Xiuquan Du and Shuo Li},
  journal = {Medical Image Analysis},
  volume  = {117},
  pages   = {104434},
  year    = {2027},
  issn    = {1361-8415},
  doi     = {10.1016/j.media.2026.104434},
  url     = {https://www.sciencedirect.com/science/article/pii/S1361841526005037}
}
```
