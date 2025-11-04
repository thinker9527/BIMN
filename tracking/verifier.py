
import cv2
import numpy as np
# import os
import sys
import time
# import argparse
import yaml, json
from PIL import Image

import matplotlib.pyplot as plt

import torch
import torch.utils.data as data
import torch.optim as optim

sys.path.insert(0, '.')
from modules.model import MDNet, BCELoss, set_optimizer
from modules.sample_generator import SampleGenerator
# from modules.utils import overlap_ratio
from data_prov import RegionExtractor
# from bbreg import BBRegressor
# from gen_config import gen_config

# from timm.self.models import vit_base_patch16_224

from timm.models import mlp_mixer

opts = yaml.safe_load(open('D:\\file\code\\files\pysot-master\\tracking\options.yaml','r', encoding='utf-8'))


def crop_image2(img, bbox, img_size=224, padding=16, flip=False, rotate_limit=0, blur_limit=0):
    x, y, w, h = np.array(bbox, dtype='float32')

    cx, cy = x + w/2, y + h/2

    if padding > 0:
        w += 2 * padding * w/img_size
        h += 2 * padding * h/img_size

    # List of transformation matrices
    matrices = []

    # Translation matrix to move patch center to origin
    translation_matrix = np.asarray([[1, 0, -cx],
                                     [0, 1, -cy],
                                     [0, 0, 1]], dtype=np.float32)
    matrices.append(translation_matrix)

    # Scaling matrix according to image size
    scaling_matrix = np.asarray([[img_size / w, 0, 0],
                                 [0, img_size / h, 0],
                                 [0, 0, 1]], dtype=np.float32)
    matrices.append(scaling_matrix)

    # Define flip matrix
    if flip and np.random.binomial(1, 0.5):
        flip_matrix = np.eye(3, dtype=np.float32)
        flip_matrix[0, 0] = -1
        matrices.append(flip_matrix)

    # Define rotation matrix
    if rotate_limit and np.random.binomial(1, 0.5):
        angle = np.random.uniform(-rotate_limit, rotate_limit)
        alpha = np.cos(np.deg2rad(angle))
        beta = np.sin(np.deg2rad(angle))
        rotation_matrix = np.asarray([[alpha, -beta, 0],
                                      [beta, alpha, 0],
                                      [0, 0, 1]], dtype=np.float32)
        matrices.append(rotation_matrix)

    # Translation matrix to move patch center from origin
    revert_t_matrix = np.asarray([[1, 0, img_size / 2],
                                  [0, 1, img_size / 2],
                                  [0, 0, 1]], dtype=np.float32)
    matrices.append(revert_t_matrix)

    # Aggregate all transformation matrices
    matrix = np.eye(3)
    for m_ in matrices:
        matrix = np.matmul(m_, matrix)

    # Warp image, padded value is set to 128
    patch = cv2.warpPerspective(img,
                                matrix,
                                (img_size, img_size),
                                borderValue=128)

    if blur_limit and np.random.binomial(1, 0.5):
        blur_size = np.random.choice(np.arange(1, blur_limit + 1, 2))
        patch = cv2.GaussianBlur(patch, (blur_size, blur_size), 0)

    return patch

def forward_samples(model, image, samples,):

    extractor = RegionExtractor(image, samples, opts)
    for i, regions in enumerate(extractor):
        if opts['use_gpu']:
            regions = regions.cuda()
        with torch.no_grad():
            feat = model(regions,)
        if i==0:
            feats = feat.detach().clone()
        else:
            feats = torch.cat((feats, feat.detach().clone()), 0)
    return feats

def forward_samplesmd(model_trans, image, samples, model):

    # extractor = RegionExtractor(image, samples, opts)
    # for i, regions in enumerate(extractor):
    #     if opts['use_gpu']:
    #         regions = regions.cuda()
    #     with torch.no_grad():
    #         feat_trans = model_trans(regions,)
    #         feat = model(feat_trans,out_layer='fc6_softmax')
    #     if i==0:
    #         feats = feat.detach().clone()
    #     else:
    #         feats = torch.cat((feats, feat.detach().clone()), 0)
    cv2_img = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
    region = crop_image2(cv2_img, samples, img_size=224, padding=16, flip=False, rotate_limit=0, blur_limit=0)
    # cv2.imshow('xaxa',region)
    # cv2.waitKey(0)
    # 3将目标转为张量
    region_tensor = torch.from_numpy(region.transpose(2, 0, 1).astype(np.float32))[None, :, :, :].cuda(0)
    # 4将目标输入分类网络
    with torch.no_grad():
        feat_trans = model_trans(region_tensor, )
        box_scorce = model(feat_trans, out_layer='fc6_softmax')

        # box_scorce = self.model_mdnet(region_tensor, out_layer='fc6_softmax')
    # self.box_scorce = [box_scorce[:, 1]]
    box_scorce_part = [box_scorce[:, 1].cpu().numpy()]


    return box_scorce_part


def train(model, criterion, optimizer, pos_feats, neg_feats, maxiter, in_layer='fc4'):
    model.train()

    batch_pos = opts['batch_pos']
    batch_neg = opts['batch_neg']
    batch_test = opts['batch_test']
    batch_neg_cand = max(opts['batch_neg_cand'], batch_neg)
    #打乱正负样本特征索引顺序
    pos_idx = np.random.permutation(pos_feats.size(0))
    neg_idx = np.random.permutation(neg_feats.size(0))
    #扩充正负样本数据
    while(len(pos_idx) < batch_pos * maxiter):
        pos_idx = np.concatenate([pos_idx, np.random.permutation(pos_feats.size(0))])
    while(len(neg_idx) < batch_neg_cand * maxiter):
        neg_idx = np.concatenate([neg_idx, np.random.permutation(neg_feats.size(0))])
    pos_pointer = 0
    neg_pointer = 0

    for i in range(maxiter):

        # select pos idx
        pos_next = pos_pointer + batch_pos
        pos_cur_idx = pos_idx[pos_pointer:pos_next]
        pos_cur_idx = pos_feats.new(pos_cur_idx).long()
        pos_pointer = pos_next

        # select neg idx
        neg_next = neg_pointer + batch_neg_cand
        neg_cur_idx = neg_idx[neg_pointer:neg_next]
        neg_cur_idx = neg_feats.new(neg_cur_idx).long()
        neg_pointer = neg_next

        # create batch
        batch_pos_feats = pos_feats[pos_cur_idx]
        batch_neg_feats = neg_feats[neg_cur_idx]

        # hard negative mining
        if batch_neg_cand > batch_neg:
            model.eval()
            for start in range(0, batch_neg_cand, batch_test):
                end = min(start + batch_test, batch_neg_cand)
                with torch.no_grad():
                    score = model(batch_neg_feats[start:end], in_layer=in_layer)
                if start==0:
                    neg_cand_score = score.detach()[:, 1].clone()
                else:
                    neg_cand_score = torch.cat((neg_cand_score, score.detach()[:, 1].clone()), 0)

            _, top_idx = neg_cand_score.topk(batch_neg)
            batch_neg_feats = batch_neg_feats[top_idx]
            model.train()

        # forward
        pos_score = model(batch_pos_feats, in_layer=in_layer)
        neg_score = model(batch_neg_feats, in_layer=in_layer)

        # optimize
        loss = criterion(pos_score, neg_score)
        # print(loss)
        model.zero_grad()
        loss.backward()
        if 'grad_clip' in opts:
            torch.nn.utils.clip_grad_norm_(model.parameters(), opts['grad_clip'])
        optimizer.step()



class verifier_trans(object):

    def __init__(self):

        self.model = MDNet()
        self.model_trans = mlp_mixer.gmixer_24_224(pretrained=True)


        self.sample_generator = None
        self.pos_generator = None
        self.neg_generator = None

        self.pos_feats_all = None
        self.neg_feats_all = None

        self.criterion = None
        self.update_optimizer = None

        self.i = 1

    def init(self,image_init,init_bbox):


        bbox = [init_bbox.x, init_bbox.y, init_bbox.w, init_bbox.h]
        target_bbox = np.array(bbox)

        if opts['use_gpu']:
            self.model = self.model.cuda()
            self.model_trans = self.model_trans.cuda()

        # result = np.zeros((len(img_list), 4))
        # # result_bb = np.zeros((len(img_list), 4))
        # result[0] = target_bbox
        # result_bb[0] = target_bbox

        # if gt is not None:
        #     overlap = np.zeros(len(img_list))
        #     overlap[0] = 1

        # Init self.model  opts['self.model_path']
        # self.model = MDNet()
        # # print(self.model)
        #
        # self.model_trans = mlp_mixer.gmixer_24_224(pretrained=True)
        # #
        # # self.model_box = MDNet()
        #
        # if opts['use_gpu']:
        #     self.model = self.model.cuda()
        #     self.model_trans = self.model_trans.cuda()
        # Init self.criterion and optimizer
        self.criterion = BCELoss()
        self.model.set_learnable_params(opts['ft_layers'])
        init_optimizer = set_optimizer(self.model, opts['lr_init'], opts['lr_mult'])
        self.update_optimizer = set_optimizer(self.model, opts['lr_update'], opts['lr_mult'])

        tic = time.time()
        # Load first image

        # image = Image.open(image_init).convert('RGB')
        image = Image.fromarray(cv2.cvtColor(image_init, cv2.COLOR_BGR2RGB))

        # ----------------------------------------------------------------------------------------------------------------------
        torch.cuda.empty_cache()
        # Draw pos/neg samples
        # 500个
        pos_examples = SampleGenerator('gaussian', image.size, 0.1, 1.3)(target_bbox, 500, [0.7, 1])
        # 5000个
        neg_examples = np.concatenate([
            SampleGenerator('uniform', image.size, 1, 1.6)(target_bbox, int(5000 * 0.5), [0, 0.5]),
            SampleGenerator('whole', image.size)(target_bbox, int(5000 * 0.5), [0, 0.5])])
        neg_examples = np.random.permutation(neg_examples)

        # Extract pos/neg features
        pos_feats = forward_samples(self.model_trans, image, pos_examples)
        neg_feats = forward_samples(self.model_trans, image, neg_examples)

        # -----------------------------------------------------------------------------------------------------------------------

        # Initial training #opts['maxiter_init']迭代次数
        train(self.model, self.criterion, init_optimizer, pos_feats, neg_feats, opts['maxiter_init'])
        del init_optimizer, neg_feats
        torch.cuda.empty_cache()

        # Train bbox regressor
        # bbreg_examples = SampleGenerator('uniform', image.size, opts['trans_bbreg'], opts['scale_bbreg'], opts['aspect_bbreg'])(
        #                     target_bbox, opts['n_bbreg'], opts['overlap_bbreg'])
        # #bbreg_examples通过网络到达conv3获取特征后，将特征拉直（1000，4608）
        # bbreg_feats = forward_samples(self.model, image, bbreg_examples)
        # bbreg = BBRegressor(image.size)
        # # bbreg.train(bbreg_feats, bbreg_examples, target_bbox)
        # del bbreg_feats
        torch.cuda.empty_cache()

        # Init sample generators for update
        self.sample_generator = SampleGenerator('gaussian', image.size, opts['trans'], opts['scale'])
        self.pos_generator = SampleGenerator('gaussian', image.size, opts['trans_pos'], opts['scale_pos'])
        self.neg_generator = SampleGenerator('uniform', image.size, opts['trans_neg'], opts['scale_neg'])

        # Init pos/neg features for update
        neg_examples = self.neg_generator(target_bbox, opts['n_neg_update'], opts['overlap_neg_init'])
        neg_feats = forward_samples(self.model_trans, image, neg_examples)
        self.pos_feats_all = [pos_feats]
        self.neg_feats_all = [neg_feats]

        spf_total = time.time() - tic


    def online(self, img, target_bbox):

        target_bbox = [target_bbox.x, target_bbox.y, target_bbox.w, target_bbox.h]
        target_bbox = np.array(target_bbox)
        self.i += 1
        tic = time.time()
        # Load image
        # image = Image.open(img).convert('RGB')
        image = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

        # Estimate target bbox
        # samples = self.sample_generator(target_bbox, opts['n_samples'])
        sample_scores = forward_samplesmd(self.model_trans, image, target_bbox, self.model)

        # top_scores, top_idx = sample_scores[:, 1]
        # top_idx = top_idx.cpu()
        target_score = sample_scores
        print(target_score)
        # target_bbox = samples[top_idx]
        # if top_idx.shape[0] > 1:
            # target_bbox = target_bbox.mean(axis=0)
        success = target_score[0] > 0.6

        # Expand search area at failure
        if success:
            self.sample_generator.set_trans(opts['trans'])
        else:
            self.sample_generator.expand_trans(opts['trans_limit'])

        # Bbox regression
        # if success:
        #     # 将前五个得分最高的框输入到网络中去得到他们的特征conv3后再线性化（5，4608）
        #     bbreg_samples = samples[top_idx]
        #     if top_idx.shape[0] == 1:
        #         bbreg_samples = bbreg_samples[None, :]
        #     # bbreg_feats = forward_samples(self.model, image, bbreg_samples)
        #     # 将五个得分最高的框的特征和长宽高信息输入训练的回归线性预测模型，去预测他们的长宽高的调整，最后输出，然后将他们的框平均
        #     # bbreg_samples = bbreg.predict(bbreg_feats, bbreg_samples)
        #     bbreg_bbox = bbreg_samples.mean(axis=0)
        # else:
        #     bbreg_bbox = target_bbox

        # Save result
        # result[i] = target_bbox
        # result_bb[i] = bbreg_bbox

        # Data collect
        if success:
            # 依照预测出来的坐标，生成正样本，并获取正样本的特征，将他们存入
            pos_examples = self.pos_generator(target_bbox, opts['n_pos_update'], opts['overlap_pos_update'])
            pos_feats = forward_samples(self.model_trans, image, pos_examples)
            self.pos_feats_all.append(pos_feats)
            # 如果正样本特征大于100个，就去删除老旧的正样本
            if len(self.pos_feats_all) > opts['n_frames_long']:
                del self.pos_feats_all[0]

            # 依照预测出来的坐标，生成负样本，并获取负样本的特征，将他们存入
            neg_examples = self.neg_generator(target_bbox, opts['n_neg_update'], opts['overlap_neg_update'])
            neg_feats = forward_samples(self.model_trans, image, neg_examples)
            self.neg_feats_all.append(neg_feats)
            # 如果负样本特征大于30个，就去删除老旧的负样本特征
            if len(self.neg_feats_all) > opts['n_frames_short']:
                del self.neg_feats_all[0]

        # Short term update
        if not success:
            nframes = min(opts['n_frames_short'], len(self.pos_feats_all))
            pos_data = torch.cat(self.pos_feats_all[-nframes:], 0)
            neg_data = torch.cat(self.neg_feats_all, 0)
            train(self.model, self.criterion, self.update_optimizer, pos_data, neg_data, opts['maxiter_update'])

        # Long term update
        elif self.i % opts['long_interval'] == 0:
            pos_data = torch.cat(self.pos_feats_all, 0)
            neg_data = torch.cat(self.neg_feats_all, 0)
            train(self.model, self.criterion, self.update_optimizer, pos_data, neg_data, opts['maxiter_update'])

        torch.cuda.empty_cache()

        return target_score


if __name__ == '__main__':

    img1 = 'D:/file\dataset\OTB100\Basketball\img/0001.jpg'
    box = [198,214,34,81]

    img_cv = cv2.imread(img1)

    img2 = 'D:/file\dataset\OTB100\Basketball\img/0003.jpg'
    pred_box = [198,214,34,81]

    ver = verifier_trans()

    ver.init(img1,box)
    fenshu  = ver.online(img2,pred_box)

    print(fenshu)





