import numpy as np
import os
import sys
import time
import argparse
import yaml, json
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
import torchvision.transforms as transforms
import torch
import torch.utils.data as data
import torch.optim as optim

sys.path.insert(0, '.')
from modules.model import MDNet, BCELoss, set_optimizer
from modules.sample_generator import SampleGenerator
from modules.utils import overlap_ratio
from tracking.data_prov import RegionExtractor
from tracking.bbreg import BBRegressor
from tracking.gen_config import gen_config
from tracking.utils import get_exemplar_image ,get_instance_image,ToTensor,xyxy2cxcywh,cxcywh2xyxy


opts = yaml.safe_load(open('C:/Users\Administrator\Desktop\py-MDNet-master/tracking\options.yaml','r', encoding='utf-8'))

# Init model
model = MDNet(opts['model_path'])
model = model.cuda()

######################################################################################################################
# Load first image
frame = Image.open('E:\w102\code\OTB-2015\Basketball\img/0001.jpg').convert('RGB')
frame=np.array(frame)
print(frame.shape)
bbox=np.array([198,214,34,81])
bbox = np.array([bbox[0]-1 + (bbox[2]-1) / 2 , bbox[1]-1 + (bbox[3]-1) / 2 , bbox[2], bbox[3]]) #cx,cy,w,h
######################################################################################################################
#---------------------------------------------------
transforms1 = transforms.Compose([ToTensor()])
gpu_id=0
img_mean = np.mean(frame, axis=(0, 1))
exemplar_size=127
context_amount=0.5
instance_size=255
#---------------------------------------------------
#获取模板图像
exemplar_img, scale_z, _ = get_exemplar_image(frame, bbox,exemplar_size, context_amount, img_mean)
cv2.imshow('1132',exemplar_img)
cv2.waitKey(10)
exemplar_img = transforms1(exemplar_img)[None, :, :, :]
exemplar_img=exemplar_img.cuda(gpu_id)

#获取搜索区域图像
instance_img_np, _, _, scale_x = get_instance_image(frame, bbox, exemplar_size,instance_size,context_amount, img_mean)
cv2.imshow('11232',instance_img_np)
cv2.waitKey(10)
instance_img = transforms1(instance_img_np)[None, :, :, :]
instance_img=instance_img.cuda(gpu_id)
#-----------------------------------------------
model.eval()
exemplar_img_feat = model.forwardfeat(exemplar_img, out_layer='conv3')
print(exemplar_img_feat.shape)
instance_img_feat = model.forwardfeat(instance_img, out_layer='conv3')
print(instance_img_feat.shape)


