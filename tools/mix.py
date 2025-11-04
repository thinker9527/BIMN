
import numpy as np
import torch
from timm.models import mlp_mixer

import torch.nn.functional as F

from tool import tar_image


def pred_confi(img,box,pre_img,pred_location):

    img1 = img
    img2 = pre_img

    box = [box.x,box.y,box.w,box.h]
    pred =[pred_location.x,pred_location.y,pred_location.w,pred_location.h]


    init_tar = torch.tensor(tar_image(img1,box)).unsqueeze(0)
    pred_tar = torch.tensor(tar_image(img2,pred)).unsqueeze(0)

    init_tar = torch.transpose(init_tar, 1, 3).to(torch.float32)
    pred_tar = torch.transpose(pred_tar, 1, 3).to(torch.float32)


    # img_regt = cv2.rectangle(img1,(init[0],init[1]),((init[2]+init[0]),(init[3]+init[1])),(255,255,0))

    # cv2.imshow("1",init_tar)
    # cv2.imshow('initimg1',pred_tar)
    # cv2.waitKey(0)

    model = mlp_mixer.gmixer_24_224(pretrained=True, )

    init_flat = model(init_tar)

    pred_flat = model(pred_tar)

    feature1 = F.normalize(init_flat)  #F.normalize只能处理两维的数据，L2归一化
    feature2 = F.normalize(pred_flat)

    distances = feature1.mm(feature2.t())#计算余弦相似度
    distance = distances.detach().numpy()
    print(distance)
    return distance