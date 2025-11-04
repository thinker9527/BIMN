

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import argparse
import os

import cv2
import torch
import numpy as np

from pysot.core.config import cfg
from pysot.models.model_builder import ModelBuilder
from pysot.tracker.tracker_builder import build_tracker
from pysot.utils.bbox import get_axis_aligned_bbox
from pysot.utils.model_load import load_pretrain
from toolkit.datasets import DatasetFactory
from toolkit.utils.region import vot_overlap, vot_float2str
import sys

import os

import cv2
import numpy as np
import tensorflow as tf
import re
from multiprocessing import Process, Pool
from conv_reg_config import BasicCfg,TestCfg
from simgeo import Rect
import tracker_RMIT
import display
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ['PYTHONHASHSEED'] = '2'

sys.path.append('E:\\zjp\\MFIT')

parser = argparse.ArgumentParser(description='siamrpn tracking')
parser.add_argument('--dataset', type=str,
        help='datasets')
parser.add_argument('--config', default='', type=str,
        help='config file')
parser.add_argument('--snapshot', default='', type=str,
        help='snapshot of models to eval')
parser.add_argument('--video', default='', type=str,
        help='eval one special video')
parser.add_argument('--vis', action='store_true',
        help='whether visualzie result')
args = parser.parse_args()

#在args中添加路径等在信息

torch.set_num_threads(1)

def _test_tracker_VOT(video,tracker,model_name,v_idx):


    total_lost = 0
    frame_counter = 0
    lost_number = 0
    toc = 0

    pred_bboxes = []

    for idx, (img, gt_bbox) in enumerate(video):
        if len(gt_bbox) == 4:
            gt_bbox = [gt_bbox[0], gt_bbox[1],
                       gt_bbox[0], gt_bbox[1] + gt_bbox[3] - 1,
                       gt_bbox[0] + gt_bbox[2] - 1, gt_bbox[1] + gt_bbox[3] - 1,
                       gt_bbox[0] + gt_bbox[2] - 1, gt_bbox[1]]
        tic = cv2.getTickCount()

        video_path = os.path.join('results', args.dataset, model_name,
                                  'baseline', video.name)
        if os.path.isdir(video_path):
            return

        if idx == frame_counter:
            cx, cy, w, h = get_axis_aligned_bbox(np.array(gt_bbox))
            gt_bbox_ = [cx - (w - 1) / 2, cy - (h - 1) / 2, w, h]
            tracker.init(img, gt_bbox_)
            pred_bbox = gt_bbox_
            pred_bboxes.append(1)
        elif idx > frame_counter:
            outputs = tracker.track(img)
            pred_bbox = outputs['bbox']
            if cfg.MASK.MASK:
                pred_bbox = outputs['polygon']
            overlap = vot_overlap(pred_bbox, gt_bbox, (img.shape[1], img.shape[0]))
            if overlap > 0:
                # not lost
                pred_bboxes.append(pred_bbox)
            else:
                # lost object
                pred_bboxes.append(2)
                frame_counter = idx + 5  # skip 5 frames
                lost_number += 1
        else:
            pred_bboxes.append(0)
        toc += cv2.getTickCount() - tic
        if idx == 0:
            cv2.destroyAllWindows()
        if args.vis and idx > frame_counter:
            cv2.polylines(img, [np.array(gt_bbox, np.int).reshape((-1, 1, 2))],
                          True, (0, 255, 0), 3)
            if cfg.MASK.MASK:
                cv2.polylines(img, [np.array(pred_bbox, np.int).reshape((-1, 1, 2))],
                              True, (0, 255, 255), 3)
            else:
                bbox = list(map(int, pred_bbox))
                cv2.rectangle(img, (bbox[0], bbox[1]),
                              (bbox[0] + bbox[2], bbox[1] + bbox[3]), (0, 255, 255), 3)
            cv2.putText(img, str(idx), (40, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(img, str(lost_number), (40, 80), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.imshow(video.name, img)
            cv2.waitKey(1)


    toc /= cv2.getTickFrequency()
    # save results
    video_path = os.path.join('results', args.dataset, model_name,
                              'baseline', video.name)
    if not os.path.isdir(video_path):
        os.makedirs(video_path)
    # else:
    #     continue
    result_path = os.path.join(video_path, '{}_001.txt'.format(video.name))
    with open(result_path, 'w') as f:
        for x in pred_bboxes:
            if isinstance(x, int):
                f.write("{:d}\n".format(x))
            else:
                f.write(','.join([vot_float2str("%.4f", i) for i in x]) + '\n')
    # print('({:3d}) Video: {:12s} Time: {:4.1f}s Speed: {:3.1f}fps Lost: {:d}'.format(
    #     v_idx + 1, video.name, toc, idx / toc, lost_number))
    print('({:3d}) Video: {:12s} Time: {:4.1f}s  Lost: {:d}'.format(
        v_idx + 1, video.name, toc,  lost_number))
    total_lost += lost_number
    print("{:s} total lost: {:d}".format(model_name, total_lost))


def _test_tracker_OPE(video,tracker,model_name,v_idx,toc_all,idx_all,fps_qiuhe):

    toc = 0
    pred_bboxes = []
    scores = []
    track_times = []

    print(video.name)

    for idx, (img, gt_bbox) in enumerate(video):

        tic = cv2.getTickCount()
        if idx == 0:
            cx, cy, w, h = get_axis_aligned_bbox(np.array(gt_bbox))  #
            gt_bbox_ = [cx - (w - 1) / 2, cy - (h - 1) / 2, w, h]
            tracker.init(img, gt_bbox_)
            pred_bbox = gt_bbox_
            scores.append(None)
            if 'VOT2018-LT' == args.dataset:
                pred_bboxes.append([1])
            else:
                pred_bboxes.append(pred_bbox)
        else:
            outputs = tracker.track(img)
            pred_bbox = outputs['bbox']
            pred_bboxes.append(pred_bbox)
            scores.append(outputs['best_score'])
        toc += cv2.getTickCount() - tic
        track_times.append((cv2.getTickCount() - tic) / cv2.getTickFrequency())
        if idx == 0:
            cv2.destroyAllWindows()
        if args.vis and idx > 0:
            print(gt_bbox)
            if gt_bbox[0] == gt_bbox[0]:
                gt_bbox = list(map(int, gt_bbox))
                cv2.rectangle(img, (gt_bbox[0], gt_bbox[1]),
                              (gt_bbox[0] + gt_bbox[2], gt_bbox[1] + gt_bbox[3]), (0, 255, 0), 3)
            pred_bbox = list(map(int, pred_bbox))
            cv2.rectangle(img, (pred_bbox[0], pred_bbox[1]),
                          (pred_bbox[0] + pred_bbox[2], pred_bbox[1] + pred_bbox[3]), (0, 255, 255), 3)
            cv2.putText(img, str(idx), (20, 20), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(img, str(outputs['best_score']), (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.imshow(video.name, img)
            cv2.waitKey(1)
            path_fig = "E:\\zjp\\OTB_data_3\\"+video.name
            path_file = path_fig + '\\'+ str(idx) +'.jpg'
            pred_confi = "E:\\zjp\\OTB_data_3\\"+video.name+'\\'+ video.name +'.txt'
            try:
                isExists = os.path.exists(path_fig)
                # 判断是否存在文件夹
                if not isExists:
                    # 不存在创建
                    os.makedirs(path_fig)
            except Exception as e:
                print(e)
            cv2.imwrite(path_file,img)

            with open(pred_confi, "a") as file:
                file.write("{:3.4f}".format(outputs['best_score']))
                file.write('\n')


    toc /= cv2.getTickFrequency()
    # save results
    if 'VOT2018-LT' == args.dataset:
        video_path = os.path.join('results', args.dataset, model_name,
                                  'longterm', video.name)
        if not os.path.isdir(video_path):,
            os.makedirs(video_path)
        result_path = os.path.join(video_path,
                                   '{}_001.txt'.format(video.name))
        with open(result_path, 'w') as f:
            for x in pred_bboxes:
                f.write(','.join([str(i) for i in x]) + '\n')
        result_path = os.path.join(video_path,
                                   '{}_001_confidence.value'.format(video.name))
        with open(result_path, 'w') as f:
            for x in scores:
                f.write('\n') if x is None else f.write("{:.6f}\n".format(x))
        result_path = os.path.join(video_path,
                                   '{}_time.txt'.format(video.name))
        with open(result_path, 'w') as f:
            for x in track_times:
                f.write("{:.6f}\n".format(x))
    elif 'GOT-10k' == args.dataset:
        video_path = os.path.join('results', args.dataset, model_name, video.name)
        if not os.path.isdir(video_path):
            os.makedirs(video_path)
        result_path = os.path.join(video_path, '{}_001.txt'.format(video.name))
        with open(result_path, 'w') as f:
            for x in pred_bboxes:
                f.write(','.join([str(i) for i in x]) + '\n')
        result_path = os.path.join(video_path,
                                   '{}_time.txt'.format(video.name))
        with open(result_path, 'w') as f:
            for x in track_times:
                f.write("{:.6f}\n".format(x))
    else:
        model_path = os.path.join('results', args.dataset, model_name)
        if not os.path.isdir(model_path):
            os.makedirs(model_path)
        result_path = os.path.join(model_path, '{}.txt'.format(video.name))
        with open(result_path, 'w') as f:
            for x in pred_bboxes:
                f.write(','.join([str(i) for i in x]) + '\n')
    print('({:3d}) Video: {:12s} Time: {:5.1f}s Speed: {:3.1f}fps'.format(
        v_idx + 1, video.name, toc, idx / toc))

    toc_all += toc
    idx_all +=idx
    fps_all = toc_all/idx_all
    print('总FPS: {:3.4f}fps'.format(fps_all))

    fps_qiuhe += (idx / toc)
    print('视频帧率求和/100: {:3.4f}fps'.format(fps_qiuhe/100))

    path_FPS = "E:\\zjp\\OTB_data_3\\fps.txt"
    with open(path_FPS, "w") as file:
        file.write("{:3.4f}".format(fps_all))
        file.write('\n')

        file.write("{:3.4f}".format(fps_qiuhe))
        file.write('\n')



def main():
    # load config

    global toc_all,idx_all,fps_qiuhe
    toc_all = 0
    idx_all = 0
    fps_qiuhe = 0
    cfg.merge_from_file(args.config)

    cur_dir = os.path.dirname(os.path.realpath(__file__))
    root = os.path.realpath(os.path.join(os.path.dirname(__file__),
                                         '../testing_dataset'))
    dataset_root = os.path.join(root, args.dataset)
    # dataset_root = 'E:\\data\\VOT_all\\VOT2018'
    dataset_root = 'E:\\data\\OTB100'
    # dataset_root = "E:\\data\\123\\UAV123\\UAV123\\Dataset_UAV123\\UAV123\\data_seq\\UAV123"
    # dataset_root = 'E:\\GOT-10k\\test_data\\test'
    # dataset_root = 'E:\\data\\VOT_all\\VOT2016\\sequences'



    # create model
    # model = ModelBuilder()


    # load model
    # model = load_pretrain(model, args.snapshot).cuda().eval()

    # build tracker
    # tracker = build_tracker(model)
    tracker = tracker_RMIT.ConvRegTracker()

    # **  create dataset  **
    dataset = DatasetFactory.create_dataset(name=args.dataset,
                                            dataset_root=dataset_root,
                                            load_img=False)

    # model_name = args.snapshot.split('/')[-1].split('.')[0]
    model_name = 'RMIT_FPS4'
    if args.dataset in ['VOT2016', 'VOT2018', 'VOT2019']:


        for v_idx, video in enumerate(dataset):
        #     # if args.video != '':
        #     #     # test one special video
        #     #     if video.name != args.video:
        #             continue

            # path = 'E:\\zjp\\MFIT\\tools\\results\\VOT2016\\vot160519'
            # file_name_list = os.listdir(path)
            #
            # # 转为转为字符串
            # file_name = str(file_name_list)
            #
            # if video.name in file_name:
            #     continue


        # restart tracking
            jobs = []
            p = Process(target=_test_tracker_VOT, args=(video,tracker,model_name,v_idx))
            jobs.append(p)
            p.start()

            for proc in jobs:
                proc.join()


    else:
        # OPE tracking
        for v_idx, video in enumerate(dataset):  #video 数据集中每个视频序列的图片等信息



            # path = 'E:\\zjp\\MFIT\\tools\\results\\GOT-10k\\RMIT_erba'
            # file_name_list = os.listdir(path)
            #
            # # 转为转为字符串
            # file_name = str(file_name_list)
            #
            # if video.name in file_name:
            #     continue

            # if video.name not in ('Deer',
            #                   'MotorRolling','Singer2','Skating2-1','Skating2-2','Tiger1','Trans','Vase'):
            if video.name not in ('Bird1'):
                continue
            #     'Bird1', 'Bolt2', 'ClifBar',

            if args.video != '':
                # test one special video
                if video.name != args.video:
                    continue

            jobs = []
            p = Process(target=_test_tracker_OPE, args=(video, tracker, model_name, v_idx,toc_all,idx_all,fps_qiuhe))
            jobs.append(p)
            p.start()

            for proc in jobs:
                proc.join()


if __name__ == '__main__':
    main()

