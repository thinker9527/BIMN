import cv2
import numpy as np

import tensorflow as tf
import yaml
from timm.models import mlp_mixer
import time

import torch

from data_prov import RegionExtractor
from modules.model import MDNet, BCELoss, set_optimizer
from modules.sample_generator import SampleGenerator
from simgeo import Rect
from train_data_provider import TrainData, TrainDataProvider
from conv_reg_config import ConvRegTrackerCfg
from conv_reg import ConvRegression
import display
# import feature_extractor
# import cnn_feature_extractor
import vgg_feature_extractor
from mix import pred_confi

from PIL import Image



opts = yaml.safe_load(open('E:\\zjp\\MFIT\\tracking\\options.yaml','r', encoding='utf-8'))


class TrackInfo(object):

    def __init__(self, patch_rect=None, patch_feature=None, obj_rect=None):
        self.patch_rect = patch_rect
        self.patch_feature = patch_feature
        self.obj_rect = obj_rect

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

def forward_samplesmd(model_trans, image, samples,model,out_layer='fc6_softmax'):

    extractor = RegionExtractor(image, samples, opts)
    for i, regions in enumerate(extractor):
        if opts['use_gpu']:
            regions = regions.cuda()
        with torch.no_grad():
            feat_trans = model_trans(regions,)
            feat = model(feat_trans,out_layer='fc6_softmax')
        if i==0:
            feats = feat.detach().clone()
        else:
            feats = torch.cat((feats, feat.detach().clone()), 0)
    return feats


class ConvRegTracker(object):

    def __init__(self):

        self.data_provider = None
        self.conv_regression = None
        self.feature_extractor = vgg_feature_extractor.KVggL45Extractor#特征提取器
        self._train_init_max_step_num = ConvRegTrackerCfg.TRAIN_INIT_MAX_STEP_NUM#最大迭代次数
        self._train_update_max_step_num = ConvRegTrackerCfg.TRAIN_UPDATE_MAX_STEP_NUM#最大更新迭代次数

        self._train_loss_th = ConvRegTrackerCfg.TRAIN_LOSS_TH  # 中止训练阈值

        self._show_final_response_fid = ConvRegTrackerCfg.SHOW_OVERALL_RESPONSE_FID
        self._update_confidence_th = ConvRegTrackerCfg.UPDATE_CONFIDENCE_TH#更新阈值

        self._train_update_step = ConvRegTrackerCfg.TRAIN_UPDATE_STEP_NUM
        self._train_data_history_length = ConvRegTrackerCfg.TRAIN_DATA_HISTORY_LENGTH
        self._train_data_gap = ConvRegTrackerCfg.TRAIN_DATA_GAP

        self._last_obj_rect = None

        self._frame_no = None
        self._train_pair_history = list()

        self.first_rect = None

        self.merged_features = None
        self.merged_labels = None

        self.model = None
        self.model_trans = None

        self.sample_generator = None

        self.pos_feats_all = None


    def init(self, image, init_rect,):

        gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
        tf.config.experimental.set_virtual_device_configuration(
            gpus[0],
            [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=4096)]
        )

        if self.conv_regression is not None:
            self.conv_regression.close()
            self.conv_regression = None

        self._frame_no = 0
        self._train_pair_history = list()

        init_rect = Rect(*init_rect)

        #TODO:
        self.first_tar = (image, init_rect)
        #
        # cv2.imshow("first_rect",self.first_rect)
        # cv2.imshow("image",image)
        # cv2.waitKey(0)


        self.data_provider = TrainDataProvider(self.feature_extractor, init_rect)
        search_rect, search_bgr, search_feature = self.data_provider.get_search_feature(image,
                                                                                        init_rect)


        obj_yi, obj_xi = self.data_provider.get_object_index_by_rect(search_rect, init_rect)
        label_respponse = self.data_provider.get_label_response(obj_yi, obj_xi)
        label_respponse = label_respponse.astype(np.float32)
        # smoothing = 0.01
        # label_respponse -= smoothing * (label_respponse - 1. / tf.cast(label_respponse.shape[-1], label_respponse.dtype))
        # label_respponse = np.array(label_respponse)
        conv_size = (self.data_provider.convolution_h, self.data_provider.convolution_w)


        self.conv_regression = ConvRegression(search_feature[np.newaxis, :, :, :], conv_size)


        self.conv_regression.train(search_feature[np.newaxis, :, :, :],
                                   label_respponse[np.newaxis, :, :, np.newaxis],
                                   self._train_init_max_step_num,
                                   self._train_loss_th)

        self._last_obj_rect = init_rect

        self._train_pair_history.append((search_feature[np.newaxis,:,:,:],
                                         label_respponse[np.newaxis,:,:,np.newaxis],
                                         1.0))
        # *********************** add *****************
        self.model = MDNet()
        self.model_trans = mlp_mixer.gmixer_24_224(pretrained=True)   #**

        if opts['use_gpu']:
            self.model = self.model.cuda()
            self.model_trans = self.model_trans.cuda()  #**

        self.criterion = BCELoss()
        self.model.set_learnable_params(opts['ft_layers'])
        init_optimizer = set_optimizer(self.model, opts['lr_init'], opts['lr_mult'])
        self.update_optimizer = set_optimizer(self.model, opts['lr_update'], opts['lr_mult'])

        bbox = [init_rect.x, init_rect.y, init_rect.w, init_rect.h]
        target_bbox = np.array(bbox)

        image = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

        pos_examples = SampleGenerator('gaussian', image.size, 0.1, 1.3)(target_bbox, 500, [0.7, 1])
        # 5000个
        neg_examples = np.concatenate([
            SampleGenerator('uniform', image.size, 1, 1.6)(target_bbox, int(5000 * 0.5), [0, 0.5]),
            SampleGenerator('whole', image.size)(target_bbox, int(5000 * 0.5), [0, 0.5])])
        neg_examples = np.random.permutation(neg_examples)

        # Extract pos/neg features
        #**
        # pos_feats = forward_samples(self.model_trans, image, pos_examples)
        # neg_feats = forward_samples(self.model_trans, image, neg_examples)

        pos_feats = forward_samples(self.model_trans, image, pos_examples)
        neg_feats = forward_samples(self.model_trans, image, neg_examples)

        train(self.model, self.criterion, init_optimizer, pos_feats, neg_feats, opts['maxiter_init'])
        del init_optimizer, neg_feats
        torch.cuda.empty_cache()

        # Train bbox regressor
        # bbreg_examples = SampleGenerator('uniform', image.size, opts['trans_bbreg'], opts['scale_bbreg'], opts['aspect_bbreg'])(
        #                     target_bbox, opts['n_bbreg'], opts['overlap_bbreg'])
        # #bbreg_examples通过网络到达conv3获取特征后，将特征拉直（1000，4608）
        # bbreg_feats = forward_samples(model, image, bbreg_examples)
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


        # *********************** add *****************

    def track(self, image):
        self._frame_no += 1
        last_rect = self._last_obj_rect

        search_rect_list, search_bgr_list, search_features, scaled_object_rects = \
            self.data_provider.get_scaled_search_feature(image, last_rect)  #

        obj_yi, obj_xi = self.data_provider.get_object_index_by_rect(search_rect_list[0], last_rect)
        motion_respponse = self.data_provider.get_motion_response(obj_yi, obj_xi) #中间有可视化过程

        pred_response = self.conv_regression.inference(search_features)[:, :, :, 0]
        overall_response = motion_respponse[np.newaxis, :, :] * pred_response

        tmp = np.unravel_index([np.argmax(overall_response), ], overall_response.shape) #求最大元素索引
        pred_scale_index, pred_index_y, pred_index_x = tmp[0][0], tmp[1][0], tmp[2][0]

        pred_search_rect = search_rect_list[pred_scale_index]
        pred_obj_rect = self.data_provider.get_object_rect_by_index(pred_search_rect, pred_index_y, pred_index_x)
        # del search_rect_list, search_bgr_list,scaled_object_rects,obj_xi,obj_yi
        #TODO: 将第一帧和当前帧结果比较相似度，为判断依据

        # pred_confidence = pred_confi(self.first_tar[0],self.first_tar[1],image,pred_obj_rect)

        if self._show_final_response_fid:

            display.show_map(overall_response[pred_scale_index], self._show_final_response_fid, 'Final prediction map')
            display.show_map(pred_response[pred_scale_index], 'pred_response', 'Regression results')

        label_response = self.data_provider.get_label_response(pred_index_y, pred_index_x)
        label_response = label_response.astype(np.float32)
        pred_confidence = min(1.0, overall_response[pred_scale_index, pred_index_y, pred_index_x])

        # **************************** add *************************
        img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        target_bbox = np.array([pred_obj_rect.x, pred_obj_rect.y, pred_obj_rect.w, pred_obj_rect.h])
        target_bbox1 = np.array([target_bbox, ])
        sample_scores = forward_samplesmd(self.model_trans, img, target_bbox1, self.model)
        pred_confidence = float(np.array(sample_scores[:, 1].cpu()))
        print(pred_confidence)
        success = pred_confidence > 0.7

        # 通过样本采集 优化目标框
        # samples = self.sample_generator(target_bbox, opts['n_samples'])
        # sample_scores = forward_samplesmd(self.model_trans, image, samples, self.model, out_layer='fc6_softmax')
        # top_scores, top_idx = sample_scores[:, 1].topk(5)
        # top_idx = top_idx.cpu()
        # pred_confidence = top_scores.mean()
        # print(pred_confidence)
        # target_bbox = samples[top_idx]
        # if top_idx.shape[0] > 1:
        #     target_bbox = target_bbox.mean(axis=0)

        # success = pred_confidence > 0.7



        if success:
            self.sample_generator.set_trans(opts['trans'])
        else:
            self.sample_generator.expand_trans(opts['trans_limit'])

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
        elif self._frame_no % opts['long_interval'] == 0:
            pos_data = torch.cat(self.pos_feats_all, 0)
            neg_data = torch.cat(self.neg_feats_all, 0)
            train(self.model, self.criterion, self.update_optimizer, pos_data, neg_data, opts['maxiter_update'])

        torch.cuda.empty_cache()

        print('pred_confidence: {:6.3f}'.format(pred_confidence))
        if pred_confidence >= self._update_confidence_th:  #在线更新

            self._train_pair_history.append((search_features[pred_scale_index, :, :, :][np.newaxis, :, :, :],
                                             label_response[np.newaxis, :, :, np.newaxis],
                                             pred_confidence))
            merged_features, merged_labels = self._get_history_train_data()
            self.conv_regression.update(merged_features,
                                        merged_labels,
                                        self._train_update_step,
                                        self._train_loss_th)
        if self._frame_no <= 2:

            self._train_pair_history.append((search_features[pred_scale_index, :, :, :][np.newaxis, :, :, :],
                                             label_response[np.newaxis, :, :, np.newaxis],
                                             pred_confidence))
            self.merged_features, self.merged_labels = self._get_history_train_data_init()

        if pred_confidence >= self._update_confidence_th:  #在线更新

            self._train_pair_history.append((search_features[pred_scale_index, :, :, :][np.newaxis, :, :, :],
                                             label_response[np.newaxis, :, :, np.newaxis],
                                             pred_confidence))
            self.merged_features, self.merged_labels = self._get_history_train_data()
        else:
            self.conv_regression.update(self.merged_features,
                                        self.merged_labels,
                                        self._train_update_step,
                                        self._train_loss_th)


        self._last_obj_rect = pred_obj_rect
        assert pred_obj_rect.w >= 5 and pred_obj_rect.h >= 5

        # remove the very old train data pair to save memory
        _remove_idx = len(self._train_pair_history) - 2 - self._train_data_history_length * self._train_data_gap
        if _remove_idx >= 0:
            self._train_pair_history[_remove_idx] = None

        bbox = [pred_obj_rect.x, pred_obj_rect.y, pred_obj_rect.w, pred_obj_rect.h]
        print(bbox)
        # self._last_obj_rect = Rect ( * (target_bbox.tolist()))
        # assert pred_obj_rect.w >= 5 and pred_obj_rect.h >= 5
        # _remove_idx = len(self._train_pair_history) - 2 - self._train_data_history_length * self._train_data_gap
        # if _remove_idx >= 0:
        #     self._train_pair_history[_remove_idx] = None
        #
        # bbox = target_bbox


        return {
                'bbox': bbox,
                'best_score': pred_confidence
               }

    def _get_history_train_data(self):
        # assert len(self._train_pair_history) == self._frame_no + 1
        train_features = []
        train_labels = []
        for i in range(self._train_data_history_length):
            idx = len(self._train_pair_history)-1 - i * self._train_data_gap
            if idx < 0:
                break
            if self._train_pair_history[idx][2] < self._update_confidence_th:  #
                break
            train_features.append(self._train_pair_history[idx][0])
            train_labels.append(self._train_pair_history[idx][1])

        merged_features = np.concatenate(train_features, axis=0)
        merged_labels = np.concatenate(train_labels, axis=0)
        return merged_features, merged_labels

    def _get_history_train_data_init(self):
        # assert len(self._train_pair_history) == self._frame_no + 1
        train_features = []
        train_labels = []
        for i in range(self._train_data_history_length):
            idx = len(self._train_pair_history)-1 - i * self._train_data_gap
            if idx < 0:
                break

            train_features.append(self._train_pair_history[idx][0])
            train_labels.append(self._train_pair_history[idx][1])

        merged_features = np.concatenate(train_features, axis=0)
        merged_labels = np.concatenate(train_labels, axis=0)
        return merged_features, merged_labels


