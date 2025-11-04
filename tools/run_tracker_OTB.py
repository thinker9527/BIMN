import os
import time

import cv2
import numpy as np
import tensorflow as tf
import re
from multiprocessing import Process, Pool
from conv_reg_config import BasicCfg,TestCfg
from simgeo import Rect
import tracker
import display
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['PYTHONHASHSEED'] = '2'

def load_and_resort_all_seq():

    # 加载序列
    datasets_path = BasicCfg.DATASETS_PATH
    lsdir = os.listdir(datasets_path)#序列名字str
    videos = []

    for seqname in lsdir:
        print(seqname)
        video=[]
        video.append(seqname)

        # src = os.path.join(datasets_path, seqname, seqname + '_gt.txt')#128
        src = os.path.join(datasets_path, seqname, 'groundtruth_rect.txt')#TB00
        gt_file = open(src)
        lines = gt_file.readlines()
        gt_rects = []
        for gt_rect in lines:
            if gt_rect == 'NaN,NaN,NaN,NaN\n':
                rect = gt_rects[-1]
            else:
                rect = [int(float(v)) for v in re.split('[^0-9.]+', gt_rect.strip())]
            gt_rects.append(rect)
        video.append(len(gt_rects))
        video.append(gt_rects)

        img_path = os.path.join(datasets_path, seqname, 'img')
        img_names = sorted(os.listdir(img_path))
        s_frames = [os.path.join(img_path, img_name) for img_name in img_names]
        video.append(s_frames)
        videos.append(video)
    return videos

# def load_and_resort_all_seq_uav():
#
#     #加载UAV
#     datasets_path = BasicCfg.DATASETS_PATH
#     uav123_file = open('E:/Research paper/RMRT/调参文件/uav123.txt','r')
#     uav123_lines = uav123_file.readlines()
#     videos = []
#     for i in range(0,len(uav123_lines)):
#         video=[]
#         lines =uav123_lines[i].split()
#         seqname=lines[0]
#         print(seqname)
#         video.append(seqname)
#         src = os.path.join(datasets_path, seqname, 'groundtruth_rect.txt')  # TB00
#         gt_file = open(src)
#         gt_lines = gt_file.readlines()
#         gt_rects = []
#         for gt_rect in gt_lines:
#             rect = [int(float(v)) for v in re.split('[^0-9.]+', gt_rect.strip())]
#             gt_rects.append(rect)
#         video.append(len(gt_rects))
#         video.append(gt_rects)
#
#         img_path = os.path.join(datasets_path, seqname, 'img')
#         img_names = sorted(os.listdir(img_path))
#         s_frames = [os.path.join(img_path, img_name) for img_name in img_names]
#         starframe=int(lines[1])
#         endframe=int(lines[2])
#         s_frames=s_frames[starframe - 1:endframe]
#         video.append(s_frames)
#         videos.append(video)
#         assert len(s_frames)==len(gt_rects)
#     return videos

def _test_tracker(video,video_path):

    # gpu设置
    gpus = tf.config.experimental.list_physical_devices(device_type='GPU')
    tf.config.experimental.set_memory_growth(gpus[0], True)
    # 当前序列信息
    seqname = video[0]#序列名字
    length = video[1]#序列长度
    gt_rects = video[2]#真实值
    s_frames = video[3]#序列每一帧的路径
    init = gt_rects[0]#初始帧的真实位置

    #展示信息
    show_fid = seqname+str(length)#TestCfg.SHOW_TRACK_RESULT_FID
    #创建跟踪器
    trk = tracker.ConvRegTracker()

    #初始化响应器

    init_rect = Rect(*init)#第一帧返回位置

    #读取第一帧
    init_image = cv2.imread(s_frames[0])

    times = np.zeros(length)
    # 显示第一帧
    # display.show_track_res(1, init_image, init_rect, init_rect, show_fid)
    begin = time.time()
    #初始化跟踪器
    #TODO: LSTM状态初始化以及状态传递
    trk.init(init_image, init_rect)
    times[0] = time.time() - begin
    #结果列表
    results = []
    results.append([init_rect.x, init_rect.y, init_rect.w, init_rect.h])#保存第一帧信息

    for frame_num in range(1, length):

        frame_id = frame_num + 1
        image = cv2.imread(s_frames[frame_num])
        gt_rect = Rect(*gt_rects[frame_num])
        begin1 = time.time()
        pred_rect,pred_confidence = trk.track(image) # tracking process
        display.show_track_res(frame_id, image, gt_rect, pred_rect, show_fid,pred_confidence)
        times[frame_num] = time.time() - begin1

        result=[pred_rect.x, pred_rect.y,pred_rect.w,pred_rect.h]
        results.append(result)

    record(video_path, results, times)

    # 单个视频跟踪结果保存
    out_file = open(video_path, 'w')
    for i in range(len(results)):
        box_current = results[i]
        for j in range(4):
            if j < 3:
                out_file.write(str(box_current[j]) + ",")
            else:
                out_file.write(str(box_current[j]) + "\n")
    out_file.close()

def record(record_file, boxes, times):
    # record bounding boxes
    record_dir = os.path.dirname(record_file)
    if not os.path.isdir(record_dir):
        os.makedirs(record_dir)
    np.savetxt(record_file, boxes, fmt='%.3f', delimiter=',')
    print('Results recorded at', record_file)

    # record running times
    time_dir = os.path.join(record_dir, 'times')
    if not os.path.isdir(time_dir):
        os.makedirs(time_dir)
    time_file = os.path.join(time_dir, os.path.basename(
        record_file).replace('.txt', '_time.txt'))
    np.savetxt(time_file, times, fmt='%.8f')


if __name__ == '__main__':
    #路径参数

    videos = load_and_resort_all_seq()  # 100个视频组成的列表，其中每个元素由[视频名字，长度，GT，帧地址]

    # OTB目录是否存在
    datasets_path = os.path.join(BasicCfg.RESULTS_PATH, 'OTB')  # OTB目录是否存在
    if os.path.exists(datasets_path) == False:
        os.makedirs(datasets_path)

    length_videos = len(videos)
    thread_num = TestCfg.THREAD_NUM
    video_fid = 0
    while length_videos > 0:
        if (length_videos-thread_num) > 0:
            length_videos=length_videos - thread_num
        else:
            thread_num = length_videos
            length_videos = 0
        jobs = []
        for i in range(thread_num):
            video = videos[video_fid]
            video_fid=video_fid+1
            seqname = video[0]  # 视频名字
            video_path = os.path.join(datasets_path, seqname + '.txt')
            if os.path.exists(video_path) == False:
                p = Process(target=_test_tracker,args=(video,video_path,))
                jobs.append(p)
                p.start()

        for proc in jobs:
            proc.join()

