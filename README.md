# UFFM

The code implementation of the UFFM.
![RS-UFFM](docs/uffm.png)

### Environment
---
Please run the following script to install the UFFM runtime environment.
```
pip install -r requirements.txt
```

### Dataset
---
Download the processed datasets from Baidu Netdisk [Datasets](https://pan.baidu.com/s/1t3JzyYRwWUbgaRQcAGg42Q)(access code = ``6dgh``), or from Hugging Face [Datasets](https://huggingface.co/datasets/fluorites/UFFM/tree/main).
Your file structure will be like:
```
├── [Your Dataset Path]
    ├── JPEGImages
        ├── img_001.jpg
        ├── img_002.jpg
        └── ...
    ├── SegmentationClass
        ├── label_001.png
        ├── label_002.png
        └── ...
```

### Pretrained Backbone
---
Download the pretrained [DINOv2](https://github.com/facebookresearch/dinov2) and [DINOv3](https://github.com/facebookresearch/dinov3).
Your file structure will be like:
```
├── pretrained
    └── dinov2_small.pth
    └── ...
```

### Training and validation
---
Please run the following script to train the model and obtain the training metrics.
```
sh scripts/train_pot_1_100.sh 1 29501
```
### Testing
---
Please run the following script to test the model and obtain the evaluation metrics.
```
python test.py --config configs/dataset.yaml --checkpoint 'best.pth'
```

### Determined AI
---
If your laboratory has configured Determined AI, you can run the following script for training.
```
cd det_create
det e create det_h100.yaml .
```

### Acknowledgments
---
We sincerely thank the authors of [SAM3](https://github.com/facebookresearch/sam3) and [UniMatch](https://github.com/LiheYoung/UniMatch) for their excellent open‑source work, and we also thank the contributors of the publicly available [DeepGlobe](https://www.kaggle.com/datasets/balraj98/deepglobe-land-cover-classification-dataset?spm=5176.28103460.0.0.96a02988pIA0pI) and [Potsdam](https://www.isprs.org/resources/datasets/benchmarks/UrbanSemLab/2d-sem-label-potsdam.aspx?utm_source=chatgpt.com) datasets. Please follow the licenses and terms of the original models and datasets.