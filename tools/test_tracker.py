import os
import json
import math

import cv2
import numpy as np
import matplotlib.pyplot as plt


from conv_reg_config import TestCfg
from simgeo import Rect
import tracker
import display
from sequence import Sequence


def load_seq_config(seq_name):

    src = os.path.join('E:\声纳图\视频序列',seq_name,'groundtruth_rect.txt')
    gt_file = open(src)
    lines = gt_file.readlines()
    gt_rects = []
    for gt_rect in lines:
        rect = [int(v) for v in gt_rect[:-1].split(',')]
        gt_rects.append(rect)

    init_rect= gt_rects[0]
    img_path = os.path.join('E:\声纳图\视频序列',seq_name,'img')
    img_names = sorted(os.listdir(img_path))
    s_frames = [os.path.join(img_path, img_name) for img_name in img_names]

    return init_rect, s_frames ,gt_rects

def _test_tracker():
    init, s_frames,gt_rects = load_seq_config('sequences1')
    show_fid = TestCfg.SHOW_TRACK_RESULT_FID
    trk = tracker.ConvRegTracker()
    init_rect = Rect(*init)
    init_image = cv2.imread(s_frames[0])
    display.show_track_res(1, init_image, init_rect, init_rect, show_fid)
    trk.init(init_image, init_rect)
    for fid in range(1, len(gt_rects)):
        frame_id = fid + 1
        image = cv2.imread(s_frames[fid])
        gt_rect = Rect(*gt_rects[fid])
        pred_rect = trk.track(image)
        display.show_track_res(frame_id, image, gt_rect, pred_rect, show_fid)



if __name__ == '__main__':
    _test_tracker()
    # _test_init_size()
    # _test_traindata_provider()
    # _test_statistic_motion()
