# Deeplab-based Road Crack Segmentation with Attention and Dynamic Convolution. J. Intell. Fuzzy Syst. 49(3): 805-821 (2025)

Code to reproduce the experiments in the paper [Deeplab-based Road Crack Segmentation with Attention and Dynamic Convolution]


1. Download and prepare the datasets. 

the structure of the dataset:
   ./VOCdevkit/VOC2007
       ├── ImageSets/Segmentation        
       │   ├── train.txt
       │   └── val.txt
       ├── JPEGImages        
       │   ├── *.jpg
       │ 
       ├── SegmentationClass        
       │   ├── *.png
       │   

2.train
' python train.py '
