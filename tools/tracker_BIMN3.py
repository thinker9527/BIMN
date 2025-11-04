import cv2
import numpy as np

import tensorflow as tf

from simgeo import Rect
from train_data_provider import TrainData, TrainDataProvider
from conv_reg_config import ConvRegTrackerCfg
from conv_reg import ConvRegression
import display
# import feature_extractor
# import cnn_feature_extractor
import vgg_feature_extractor
from mix import pred_confi

from tracking.verifier import verifier_trans



class TrackInfo(object):

    def __init__(self, patch_rect=None, patch_feature=None, obj_rect=None):
        self.patch_rect = patch_rect
        self.patch_feature = patch_feature
        self.obj_rect = obj_rect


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

        self.ver = verifier_trans()


    def init(self, image, init_rect,):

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
        # pred_confidence = min(1.0, overall_response[pred_scale_index, pred_index_y, pred_index_x])



        if self._frame_no == 1:
            self.ver.init(self.first_tar[0], self.first_tar[1])
            # 2. 进行当前帧判断

        pred_confidence = self.ver.online(image, pred_obj_rect)

        # print('\tpred_confidence: {:6.3f}'.format(pred_confidence))
        # if pred_confidence >= self._update_confidence_th:  #在线更新
        #
        #     self._train_pair_history.append((search_features[pred_scale_index, :, :, :][np.newaxis, :, :, :],
        #                                      label_response[np.newaxis, :, :, np.newaxis],
        #                                      pred_confidence))
        #     merged_features, merged_labels = self._get_history_train_data()
        #     self.conv_regression.update(merged_features,
        #                                 merged_labels,
        #                                 self._train_update_step,
        #                                 self._train_loss_th)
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


