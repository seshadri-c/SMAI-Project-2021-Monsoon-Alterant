# Visualizing and Understanding Convolutional Networks

SMAI course project (Monsoon 2021, IIIT Hyderabad), team **Alterant**. We re-implement CNN visualisation techniques in PyTorch on pretrained ImageNet models (VGG-16, VGG-19, AlexNet): (1) a deconvnet-style pipeline that maps the activations of internal layers back to image space, used to study feature visualisation, invariance to rotation and sensitivity to occlusion, and (2) class-score maximisation from a random image together with occlusion-sensitivity heat maps that show which image regions the classifier relies on.

<p align="center">
  <img src="docs/occlusion_heatmaps.png" width="85%" alt="Occlusion-sensitivity heat maps for a jellyfish and a snail"><br>
  <em>Occlusion-sensitivity heat maps (jellyfish, snail): the class probability drops when the object is covered, not the background (Figure 36 of the report).</em>
</p>

<p align="center">
  <img src="docs/class_score_maximisation.png" width="70%" alt="Synthesised flamingo image with progressively stronger regularisation"><br>
  <em>Class-score maximisation for "flamingo" from a random image, with regularisation added step by step (Figure 35 of the report).</em>
</p>

## Method

**Architecture 1: feature inversion (after Zeiler and Fergus; Mahendran and Vedaldi).** The image passes through the convolution and max-pooling blocks of a pretrained, frozen network. A mirrored reconstruction module maps a chosen layer's activations back to image space: max-pooling is replaced by unpooling (using the stored pooling locations) and convolution by transposed convolution with the transposed kernels. The notebooks do this for VGG-16 and VGG-19 and probe it with rotations and with corner and centre occlusion.

<p align="center">
  <img src="docs/architecture1_deconvnet.png" width="45%" alt="Architecture 1 schematic"><br>
  <em>Architecture 1: forward module (blue) and reconstruction module (green), Figure 1 of the report.</em>
</p>

**Architecture 2: class-score maximisation and occlusion heat maps.** Starting from a random trainable image, SGD maximises the score of a chosen ImageNet class of a pretrained VGG-16. L2 weight decay, periodic Gaussian blur and pixel clipping are added to make the result interpretable. For the heat maps, a patch is slid across the 224x224 image (50x50 patch, stride 5 in the report's example), the probability of the correct class is recorded at each position, and the map is smoothed with a Gaussian blur.

## Dataset

Pretrained ImageNet models from `torchvision`; the report names Mini ImageNet for comparison and analysis. The qualitative experiments use a handful of single images (cat, ostrich, baboon, dog, flamingo, jellyfish, snail). Only `data/img_1.jpeg`, `data/img_2.jpeg`, `src/jellyfish.jpg` and `src/snail.jpg` are in this repository; the other test images were loaded from a Colab workspace.

## Results

The report (50 pages) shows layer-by-layer visualisations for normal, rotated, corner-occluded and centre-occluded images. Predicted-class confidences from its quantitative tables (VGG-16 / VGG-19):

| Image | Normal | After rotation | Corner occlusion | Centre occlusion |
|---|---|---|---|---|
| Cat | 0.4848 / 0.5260 (Tabby Cat) | 0.4213 / 0.6875 (Tabby Cat) | 0.4861 (Egyptian Cat) / 0.5990 (Tabby Cat) | 0.2347 / 0.2217 (Egyptian Cat) |
| Ostrich | 0.9998 / 0.9995 (Ostrich) | 0.2031 (Siamang) / 0.4087 (Magpie) | 0.9995 / 0.9994 (Ostrich) | 0.9991 / 0.9669 (Ostrich) |
| Baboon | 0.9334 / 0.9764 (Baboon) | 0.3598 (Spider monkey) / 0.6981 (Ostrich) | 0.9284 / 0.9689 (Baboon) | 0.6603 / 0.4295 (Baboon) |
| Dog | 0.6498 / 0.5789 (German Shepherd) | 0.3816 (Guenon) / 0.2197 (Marmoset) | 0.6639 / 0.6017 (German Shepherd) | 0.1969 / 0.2836 (German Shepherd) |

Rotations: 90 degrees for cat and ostrich, 180 degrees for baboon and dog (directions as in the report). Corner occlusion barely changes the prediction, centre occlusion lowers the confidence, and rotation can change the predicted class. With a 50x50 patch and stride 5 on a 224x224 image the heat map is about 35x35, i.e. roughly 1,225 forward passes (about 15 minutes on a Colab CPU runtime, per the report).

<p align="center">
  <img src="docs/cat_vgg16_feature_visualisation.png" width="70%" alt="VGG-16 feature visualisation of a cat across layers"><br>
  <em>VGG-16 feature visualisation of a cat across layers (Figure 2 of the report); blue circles mark attended features.</em>
</p>

## Repository structure

```
report/IIITH_SMAI_End_Eval_Report.pdf          end-evaluation report
presentation/Alterant.pptx                     project slides
src/SMAI_Project_Architecture_1_VGG_16.ipynb   Architecture 1, VGG-16 (conv + deconv, rotation, occlusion)
src/SMAI_Project_Architecture_1_VGG_19.ipynb   Architecture 1, VGG-19
src/SMAI_Architecture_2.ipynb                  class-score maximisation with regularisation
src/Heatmap_Generation.ipynb                   occlusion-sensitivity heat maps
src/jellyfish.jpg, src/snail.jpg               sample images for the heat-map notebook
data/                                          two sample images
docs/                                          figures used in this README (cropped from the report)
```

## How to run

Inferred from the notebooks, which were written for Google Colab (PyTorch, torchvision, OpenCV, NumPy, Matplotlib, Seaborn): open a notebook in Colab or Jupyter, install the imports and upload the test images the cells refer to (for example `/content/CAT.jpeg`; `jellyfish.jpg` and `snail.jpg` are in `src/`). Pretrained weights are downloaded by torchvision. A GPU is optional.

## Report and slides

- Report: [IIITH_SMAI_End_Eval_Report.pdf](https://github.com/seshadri-c/SMAI-Project-2021-Monsoon-Alterant/blob/main/report/IIITH_SMAI_End_Eval_Report.pdf)
- Slides: [Alterant.pptx](https://github.com/seshadri-c/SMAI-Project-2021-Monsoon-Alterant/blob/main/presentation/Alterant.pptx)

## Authors

Team Alterant, as listed in the report (6 December 2021): Alefiah Mubeen, Ankita Maity, Seshadri Mazumder (IIIT Hyderabad) and Vivek Pareek.

More work: [seshadri-c.github.io](https://seshadri-c.github.io)
