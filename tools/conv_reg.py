from __future__ import print_function
import os

import gctf
import numpy as np

import tensorflow as tf
from opt_einsum.backends import torch
# from pip._internal.index.collector import F
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, Dropout,Conv2DTranspose,UpSampling2D,Concatenate,ConvLSTM2D
from tensorflow.keras.layers import LSTM
from tensorflow.keras import Model
from conv_reg_config import ConvRegressionCfg
import display
from tensorflow.python.framework import ops
# 添加
def _expand_binary_labels(labels, label_weights, label_channels):
    bin_labels = labels.new_full((labels.size(0), label_channels), 0)
    inds = torch.nonzero(labels >= 1).squeeze()
    if inds.numel() > 0:
        bin_labels[inds, labels[inds] - 1] = 1
    bin_label_weights = label_weights.view(-1, 1).expand(
        label_weights.size(0), label_channels)
    return bin_labels, bin_label_weights

class ResnetMul(Model):
    def __init__(self, fiter_sz,weight_init,input_size):
        super(ResnetMul, self).__init__()
        self.fiter_sz = fiter_sz
        self.weight_init=weight_init
        self.input_size = input_size

        self.conv1_1 = Conv2D(filters=64,
                         kernel_size=1,
                         strides=1,
                         padding='valid',
                         use_bias=True,
                         activation='relu',
                         kernel_initializer=tf.random_normal_initializer(stddev=self.weight_init,),
                         bias_initializer=tf.zeros_initializer)

        self.conv1_2 = Conv2D(filters=64,
                         kernel_size=1,
                         strides=1,
                         padding='valid',
                         use_bias=True,
                         activation='relu',
                         kernel_initializer=tf.random_normal_initializer(stddev=self.weight_init,),
                         bias_initializer=tf.zeros_initializer)

        self.conv1_3 = Conv2D(filters=1,
                         kernel_size=1,
                         strides=1,
                         padding='same',
                         use_bias=True,
                         kernel_initializer=tf.random_normal_initializer(stddev=self.weight_init,),
                         bias_initializer=tf.zeros_initializer)

        self.conv2_1 = Conv2D(filters=1,
                         kernel_size=self.fiter_sz,
                         strides=1,
                         padding='same',
                         use_bias=True,
                         kernel_initializer=tf.random_normal_initializer(stddev=self.weight_init,),#从“服从指定正态分布的序列”中随机取出指定个数的值。
                         bias_initializer=tf.zeros_initializer)

        self.lstm1_1 = ConvLSTM2D(64, 3, strides=(1, 1), padding='same',
                                  return_sequences=True,
                                  return_state=True,
                               kernel_initializer=tf.random_normal_initializer(stddev=self.weight_init,),
                               )    #valid self.fiter_sz

        self.lstm1_2 = Conv2D(filters=1,
                         kernel_size=1,
                         strides=1,
                         padding='same',
                         use_bias=True,
                         kernel_initializer=tf.random_normal_initializer(stddev=self.weight_init,),
                         bias_initializer=tf.zeros_initializer)
        self.state = None

        self.lstm1_3 = LSTM(self.input_size[1],return_state=True)

    def call(self, input):

        x1 = self.conv1_1(input)
        x1 = self.conv1_2(x1)
        x1 = self.conv1_3(x1)

        x2 = self.conv2_1(input)

        x3 = tf.expand_dims(input, axis=0)
        # x4 = tf.reshape(x3, [1, 1, -1])
        # if self.state is None:
        #     x5= self.lstm1_3(x4)  #返回list  list[0] 为x3  list[1][2] 为state
        # else:
        #     x5= self.lstm1_3(x4, self.state)
        # self.state = [x5[1],x5[2]]
        # x6 = tf.tile(x5[0],[x2.shape[1],1])
        # x7 = tf.transpose(x6)
        # x8 = tf.reshape(x7, [1, x2.shape[1], x2.shape[1], 1])
        # x9 = tf.reshape(x6, [1, x2.shape[1], x2.shape[1], 1])


        # TODO: lstm1_1  初始状态设置 根据第一帧 获取lstm初始状态
        if self.state is None:
            x3= self.lstm1_1(x3)  #返回list  list[0] 为x3  list[1][2] 为state
        else:
            x3= self.lstm1_1(x3, self.state)  #返回list  list[0] 为x3  list[1][2] 为state
        self.state = [x3[1], x3[2]]

        c_att = cbam_block(c)  # 通道 + 空间注意力增强
        m_t = c * c_att + c * (1 - c_att)

        m_t = tf.squeeze(m_t, axis=0)  # 去除时间维
        x3 = self.lstm1_2(m_t)

        out = x2 + x3

        return out
        # x3 = tf.squeeze(x3[0], axis=0)
        # x3 = self.lstm1_2(x3)
        # x2 = self.conv2_1(input)
        # x2 = self.conv2_1(tf.concat([input,x3],3))

        # return x2+x3

class ConvRegression(object):

    def __init__(self, init_features, conv_size):
        self._regularization_coef = ConvRegressionCfg.REGULARIZATION_COEF

        self._learning_rate = ConvRegressionCfg.SGD_LEARNING_RATE#学习率Train
        self._update_learning_rate = ConvRegressionCfg.SGD_UPDATE_LEARNING_RATE#学习率update

        self._momentum = ConvRegressionCfg.SGD_MOMENTUM
        self._verbose = ConvRegressionCfg.VERBOSE
        self._global_step = None
        self._input_holder = None
        self._response_holder = None
        # self._confidence_holder = None
        self._output_response = None
        self._weight = None
        self._bias = None
        self.graph = None
        self.session = None

        self._loss_weight_a = ConvRegressionCfg.LOSS_WEIGHT_A
        self._loss_weight_b = ConvRegressionCfg.LOSS_WEIGHT_B
        self._loss_threshold = ConvRegressionCfg.LOSS_THRESHOLD
        self._pred_loss = None
        self._regu_loss = None
        self._total_loss = None

        self._init_train_op = None
        self._update_train_op = None

        self._pred_loss_list = list()
        self._regu_loss_list = list()
        self._total_loss_list = list()

        self._show_response_fid = ConvRegressionCfg.SHOW_RESPONSE_FID
        self._show_step = ConvRegressionCfg.SHOW_STEP

        input_size = init_features.shape
        input_mean = np.mean(np.abs(init_features))

        # self.exponential_decay = tf.keras.optimizers.schedules.ExponentialDecay(
        #     initial_learning_rate=1., decay_steps=100, decay_rate=0.96)

        self.optimizer1 = tf.keras.optimizers.Adam(learning_rate=self._learning_rate)
        self.optimizer1.get_gradients = gctf.centralized_gradients_for_optimizer(self.optimizer1)
        self.optimizer2 = tf.keras.optimizers.Adam(learning_rate=self._update_learning_rate)
        self.optimizer2.get_gradients = gctf.centralized_gradients_for_optimizer(self.optimizer2)
        #
        self._build_graph(input_size, conv_size, input_mean)


    def _build_graph(self, input_size, conv_size, input_mean):
        assert len(input_size) == 4 and len(conv_size) == 2

        _input_shape = (None, input_size[1], input_size[2], input_size[3])
        _output_shape = (None, input_size[1]-conv_size[0]+1, input_size[2]-conv_size[1]+1, 1)

        _weight_shape = [conv_size[0], conv_size[1], input_size[3], 1]
        _weight_size = conv_size[0]*conv_size[1]*input_size[3]
        _weight_std = min(1/input_mean/_weight_size/4, 1)

        # self.onlinenet = ResnetMul(conv_size,_weight_std)
        self.onlinenet = ResnetMul(conv_size,_weight_std,input_size)



    def get_global_step(self):
        if self.session:
            global_step = self.session.run(self._global_step)
            return global_step
        else:
            return -1


    def train(self, features, response, max_step_num, loss_th):

        i = 0
        tf.config.experimental_run_functions_eagerly(True)
        SIGN=[]

        while i < max_step_num:
            if self._verbose:
                pass
            else:
                with tf.GradientTape() as tape:

                    y_pred = self.onlinenet(features)
                    _weight_map = self._loss_weight_a *  tf.exp(self._loss_weight_b * response)  #
                    _diff_map = y_pred - response

                    _sign_map = (tf.sign(tf.abs(_diff_map) - self._loss_threshold) + 1) / 2
                    _sum_map = tf.multiply(tf.multiply(_weight_map, _sign_map), _diff_map)


                    _l2_loss = tf.reduce_sum(_sum_map * _sum_map)

                    # _l2_loss = tf.reduce_sum(_diff_map * _diff_map)
                    _pred_loss = tf.reduce_mean(_l2_loss)

                    # loss函数 多
                    # lstm 内部变量对loss值没有影响  预测值y_pred  标签 response 怎么设计loss函数  后面是正则化
                    _regu_loss = 0.5 * self._regularization_coef * \
                                      tf.reduce_sum(tf.reduce_sum(tf.square(self.onlinenet.variables[0])) + tf.multiply(self.onlinenet.variables[1],self.onlinenet.variables[1]))

                    _regu_loss = 0.5 * self._regularization_coef * \
                                      tf.reduce_sum(tf.reduce_sum(tf.square(self.onlinenet.variables[2])) + tf.multiply(self.onlinenet.variables[3],self.onlinenet.variables[3]))+_regu_loss

                    _regu_loss = 0.5 * self._regularization_coef * \
                                      (tf.reduce_sum(tf.square(self.onlinenet.variables[4])) + tf.multiply(self.onlinenet.variables[5],self.onlinenet.variables[5]))+_regu_loss

                    _regu_loss = 0.5 * self._regularization_coef * \
                                      (tf.reduce_sum(tf.square(self.onlinenet.variables[6])) + tf.multiply(self.onlinenet.variables[7],self.onlinenet.variables[7]))+_regu_loss
                    #
                    # _regu_loss = 0.5 * self._regularization_coef * \
                    #                   tf.reduce_sum(tf.reduce_sum(tf.square(self.onlinenet.variables[11])) + tf.multiply(self.onlinenet.variables[12],self.onlinenet.variables[12]))+_regu_loss

                    total_loss = _pred_loss+_regu_loss
                    grads = tape.gradient(total_loss, self.onlinenet.trainable_variables)   #得到梯度值
                    self.optimizer1.apply_gradients(zip(grads, self.onlinenet.trainable_variables))  # 对网络参数进行更新


                    signmax=tf.reduce_max(y_pred).numpy()
                    signmean=tf.reduce_mean(y_pred).numpy()
                    sign=tf.exp(signmax-signmean).numpy()
                    print('i:',i,'signmax:',signmax,'signmean:',signmean,'sign:',sign)
                    SIGN.append(sign)
                    if (i+1)%25 == 0:
                        # display.show_map(np.squeeze(y_pred.numpy()), 'WGH_pred_response', 'Regression results')
                        temp=list(np.squeeze(y_pred.numpy()))
                        snr_save_path = os.path.join('E:\\zjp\\result_zz\\UAV\\RMIT','map_list'+str(i+1) +'.txt')
                        out_file = open(snr_save_path, 'w')
                        for k in range(len(temp)):
                            box_current = temp[k]
                            for j in range(len(box_current)):
                                if j+1 < len(box_current):
                                    out_file.write(str(box_current) + ",")
                                else:
                                    out_file.write(str(box_current[j]) + "\n")

                        out_file.close()


            # if total_loss < loss_th:
            #     break
            i += 1
        out_file = open('E:\\zjp\\result_zz\\UAV\\RMIT\\loss2.txt', 'w')
        for i in range(len(SIGN)):
            box_current = SIGN[i]
            out_file.write(str(box_current) + "\n")
        out_file.close()
        pass


        # snr_save_path = os.path.join(response_save_dir, 'snr_list.txt')
        # with open(snr_save_path, 'w') as write_file:
        #     for _snr, _peak in snr_list:
        #         write_file.write('{:.6e}\t{:.6e}\n'.format(_snr,_peak))

        # if i >= max_step_num:
        #     print('Warning, total_loss larger than loss_th even after {:d}steps'.format(i))


    def update(self, features, response, max_step_num, loss_th):

        i = 0
        while i < max_step_num:
            if self._verbose:
                pass
            else:
                with tf.GradientTape() as tape:

                    y_pred = self.onlinenet(features)
                    _weight_map = self._loss_weight_a * tf.exp(self._loss_weight_b * response)
                    _diff_map = y_pred - response
                    _sign_map = (tf.sign(tf.abs(_diff_map) - self._loss_threshold) + 1) / 2
                    _sum_map = tf.multiply(tf.multiply(_weight_map, _sign_map), _diff_map)
                    _l2_loss = tf.reduce_sum(_sum_map * _sum_map) #形状
                    _pred_loss = tf.reduce_mean(_l2_loss) #

                    # target, label_weight = _expand_binary_labels(
                    #             target, label_weight, y_pred.size(-1))
                    # g = torch.abs(_diff_map)
                    # valid = label_weight > 0
                    # tot = max(valid.float().sum().item(), 1.0)
                    # n = 0
                    # for i in range(self.bins):
                    #     inds = (g >= edges[i]) & (g < edges[i + 1]) & valid
                    #         num_in_bin = inds.sum().item()
                    #         if num_in_bin > 0:
                    #             if mmt > 0:
                    #                 self.acc_sum[i] = mmt * self.acc_sum[i] \
                    #                                   + (1 - mmt) * num_in_bin
                    #                 weights[inds] = tot / self.acc_sum[i]
                    #             else:
                    #                 weights[inds] = tot / num_in_bin
                    #             n += 1
                    # if n > 0:
                    #     weights = weights / n
                    #
                    # loss = F.binary_cross_entropy_with_logits(
                    #     y_pred, target, weights, reduction='sum') / tot
                    #add
                    #y_pred == pred
                    #traget   Binary class target for each sample
                    #label_weight == the value is 1 if the sample is valid and 0 if ignore
                    # if pred.dim() != target.dim():
                    #     target, label_weight = _expand_binary_labels(
                    #         target, label_weight, pred.size(-1))
                    # target, label_weight = target.float(), label_weight.float()
                    # edges = self.edges
                    # mmt = self.momentum  #nandian
                    # weights = torch.zeros_like(pred)
                    #
                    # # gradient length
                    # g = torch.abs(pred.sigmoid().detach() - target)
                    #
                    # valid = label_weight > 0
                    # tot = max(valid.float().sum().item(), 1.0)
                    # n = 0  # n valid bins
                    # for i in range(self.bins):
                    #     inds = (g >= edges[i]) & (g < edges[i + 1]) & valid
                    #     num_in_bin = inds.sum().item()
                    #     if num_in_bin > 0:
                    #         if mmt > 0:
                    #             self.acc_sum[i] = mmt * self.acc_sum[i] \
                    #                               + (1 - mmt) * num_in_bin
                    #             weights[inds] = tot / self.acc_sum[i]
                    #         else:
                    #             weights[inds] = tot / num_in_bin
                    #         n += 1
                    # if n > 0:
                    #     weights = weights / n
                    #
                    # loss = F.binary_cross_entropy_with_logits(
                    #     pred, target, weights, reduction='sum') / tot
                    #正则化
                    _regu_loss = 0.5 * self._regularization_coef * \
                                      tf.reduce_sum(tf.reduce_sum(tf.square(self.onlinenet.variables[0])) + tf.multiply(self.onlinenet.variables[1],self.onlinenet.variables[1]))

                    _regu_loss = 0.5 * self._regularization_coef * \
                                      tf.reduce_sum(tf.reduce_sum(tf.square(self.onlinenet.variables[2])) + tf.multiply(self.onlinenet.variables[3],self.onlinenet.variables[3]))+_regu_loss

                    _regu_loss = 0.5 * self._regularization_coef * \
                                      (tf.reduce_sum(tf.square(self.onlinenet.variables[4])) + tf.multiply(self.onlinenet.variables[5],self.onlinenet.variables[5]))+_regu_loss

                    _regu_loss = 0.5 * self._regularization_coef * \
                                      (tf.reduce_sum(tf.square(self.onlinenet.variables[6])) + tf.multiply(self.onlinenet.variables[7],self.onlinenet.variables[7]))+_regu_loss

                    # _regu_loss = 0.5 * self._regularization_coef * \
                    #                   tf.reduce_sum(tf.reduce_sum(tf.square(self.onlinenet.variables[11])) + tf.multiply(self.onlinenet.variables[12],self.onlinenet.variables[12]))+_regu_loss

                    total_loss = _pred_loss + _regu_loss
                    grads = tape.gradient(total_loss, self.onlinenet.trainable_variables)
                    self.optimizer2.apply_gradients(zip(grads, self.onlinenet.trainable_variables))
            if total_loss < loss_th:
                # print(total_loss.numpy())
                break
            i += 1


        # if i >= max_step_num:
        #     print('Warning, total_loss larger than loss_th even after {:d}steps'.format(i))

    def inference(self, features):

        # response = self.onlinenet.predict(features)
        response = self.onlinenet.call(features).numpy()
        return response

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None

