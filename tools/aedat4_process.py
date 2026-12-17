# pip install dv

import cv2
import os
import numpy as np
from PIL import Image
from tqdm import tqdm


def events_to_voxel_grid(events, num_bins=5, width=346, height=260):
    """
    Build a voxel grid with bilinear interpolation in the time domain from a set of events.

    :param events: a [N x 4] NumPy array containing one event per row in the form: [timestamp, x, y, polarity]
    :param num_bins: number of bins in the temporal axis of the voxel grid
    :param width, height: dimensions of the voxel grid
    """

    assert (events.shape[1] == 4)
    assert (num_bins > 0)
    assert (width > 0)
    assert (height > 0)

    voxel_grid = np.zeros((num_bins, height, width), np.float32)

    if events.shape[0] == 0:
        return voxel_grid
    voxel_grid = voxel_grid.ravel()
    # normalize the event timestamps so that they lie between 0 and num_bins
    last_stamp = events[-1, 0]
    first_stamp = events[0, 0]
    deltaT = last_stamp - first_stamp

    if deltaT == 0:
        deltaT = 1.0

    events[:, 0] = (num_bins - 1) * (events[:, 0] - first_stamp) / deltaT
    ts = events[:, 0]
    xs = events[:, 1].astype(np.int64)
    ys = events[:, 2].astype(np.int64)
    pols = events[:, 3]
    pols[pols == 0] = -1  # polarity should be +1 / -1

    tis = ts.astype(np.int64)
    dts = ts - tis
    vals_left = pols * (1.0 - dts)
    vals_right = pols * dts

    valid_indices = tis < num_bins
    np.add.at(voxel_grid, xs[valid_indices] + ys[valid_indices] * width + tis[valid_indices] * width * height,
              vals_left[valid_indices])

    valid_indices = (tis + 1) < num_bins
    np.add.at(voxel_grid, xs[valid_indices] + ys[valid_indices] * width + (tis[valid_indices] + 1) * width * height,
              vals_right[valid_indices])

    voxel_grid = np.reshape(voxel_grid, (num_bins, height, width))

    return voxel_grid


def extract_davis(aedat_file_path, target_video_dir, save_path_dvs=None, save_path_aps=None, dvs_img_interval=1):
    from dv import AedatFile
    frame_no = 0
    frame_all = []
    frame_exposure_time = []
    frame_interval_time = []
    time = []
    use_mode = 'frame_exposure_time'

    event_image_path = os.path.join(target_video_dir, 'event_image')
    event_ori_path = os.path.join(target_video_dir, 'event_ori')
    event_voxel_path = os.path.join(target_video_dir, 'event_voxel')
    aps_path = os.path.join(target_video_dir, 'rgb_image')

    if not os.path.exists(event_image_path):
        os.makedirs(event_image_path)
    if not os.path.exists(event_ori_path):
        os.makedirs(event_ori_path)
    if not os.path.exists(event_voxel_path):
        os.makedirs(event_voxel_path)
    if not os.path.exists(aps_path):
        os.makedirs(aps_path)

    with AedatFile(aedat_file_path) as f:
        # list all the names of streams in the file
        # print(f.names)
        # extract timestamps of each frame
        for frame in f['frames']:
            frame_all.append(frame.image)
            frame_exposure_time.append([frame.timestamp_start_of_exposure, frame.timestamp_end_of_exposure])
            frame_interval_time.append([frame.timestamp_start_of_frame, frame.timestamp_end_of_frame])
            time.append(frame.timestamp_start_of_exposure / 1e6)
        print('load frame over')
        # print(len(frame_exposure_time), len(frame_interval_time))
        # print(frame_exposure_time[1],frame_interval_time[1])
        if use_mode == 'frame_exposure_time':
            frame_timestamp = frame_exposure_time
        elif use_mode == 'frame_interval_time':
            frame_timestamp = frame_interval_time

        frame_num = len(frame_timestamp)
        # Access dimensions of the event stream
        height, width = f['events'].size
        # event_frame = 255 * np.ones((height, width, 3), dtype=np.uint8)
        # loop through the "events" stream
        # events = np.hstack([packet for packet in f['events'].numpy()])
        # # Access information of all events by type
        # timestamps, x, y, polarities = events['timestamp'], events['x'], events['y'], events['polarity']

        #save event_img
        idx = np.round(np.linspace(0, len(frame_timestamp) - 1, int(frame_num / dvs_img_interval))).astype(int)
        frame_timestamp = np.array(frame_timestamp)[idx]

        # one reader #
        # for e in f['events']:
        #     if e.timestamp >= frame_timestamp[frame_no][0]:
        #         event_frame[int(e.y),int(e.x), :] = [30, 30, 220] * int(e.polarity) +  [200, 30, 30] * int(not e.polarity)
        #         #event_window.append([e.timestamp, e.x, e.y, e.polarity])
        #     if e.timestamp > frame_timestamp[frame_no][1]:
        #         cv2.imwrite(os.path.join(save_path_dvs, 'frame{:04d}'.format(frame_no*dvs_img_interval)+'.bmp'), event_frame)
        #         frame_no = frame_no + 1
        #         event_frame = 255 * np.ones((height, width, 3), dtype=np.uint8)
        #         if frame_no > frame_num-1:
        #             break
        #         continue

        # another reader # speed up
        # events will be a named numpy array
        events = np.hstack([packet for packet in f['events'].numpy()])
        #timestamps, x, y, polarities = events['timestamp'], events['x'], events['y'], events['polarity']
        start_idx = 0
        print('load event over')
        for frame_no in tqdm(range(0, int(frame_num / dvs_img_interval) - 1), desc=aedat_file_path.split('/')[-1]):

            event_frame = 255 * np.ones((height, width, 3), dtype=np.uint8)
            # start_idx = np.where(events['timestamp'] >= frame_timestamp[frame_no][0])[0][0]
            end_idx = np.where(events['timestamp'] >= frame_timestamp[frame_no][1])[0][0]
            event = events[start_idx:end_idx]
            start_idx = end_idx

            time_stamp = (frame_timestamp[frame_no][1] - frame_timestamp[0][0]) / 1e6

            # TAG 事件压缩图片
            on_idx = np.where(event['polarity'] == 1)
            off_idx = np.where(event['polarity'] == 0)
            event_frame[event['y'][on_idx], event['x'][on_idx], :] = [30, 30, 220] * event['polarity'][on_idx][:, None]
            event_frame[event['y'][off_idx],
                         event['x'][off_idx], :] = [200, 30, 30] * (event['polarity'][off_idx] + 1)[:, None]
            cv2.imwrite(os.path.join(event_image_path, f'frame{frame_no:04d}-timestamp{time_stamp:.4f}' + '.bmp'),
                         event_frame)

            # TAG RGB图片
            this_frame = frame_all[frame_no]
            event_img = np.zeros((height, width))
            cv2.imwrite(os.path.join(aps_path, f'frame{frame_no:04d}-timestamp{time_stamp:.4f}' + '.bmp'), this_frame)

            #TAG 生成原始事件流、体素numpy文件
            event = np.stack([event['timestamp'], event['x'], event['y'], event['polarity']], axis=1)
            np.save(os.path.join(event_ori_path, f'frame{frame_no:04d}-timestamp{time_stamp:.4f}'), event)

            # voxel = events_to_voxel_grid(event)
            # np.save(os.path.join(event_voxel_path, f'frame{frame_no:04d}-timestamp{time_stamp:.4f}'), voxel)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Extract DAVIS APS frames and event representations from AEDAT4.')
    parser.add_argument('--input', required=True, help='Directory containing .aedat4 recordings')
    parser.add_argument('--output', required=True, help='New directory for extracted recordings')
    args = parser.parse_args()
    source_dir = os.path.abspath(args.input)
    target_dir = os.path.abspath(args.output)
    if not os.path.isdir(source_dir):
        parser.error('Input directory does not exist')
    if os.path.exists(target_dir):
        parser.error('Output already exists; choose a new directory to avoid overwriting')
    if not any(name.lower().endswith('.aedat4') for name in os.listdir(source_dir)):
        parser.error('No .aedat4 recordings found; unpack archives first')
    video_name_list = sorted(os.listdir(source_dir))
    # video_name_list = video_name_list[::-1]
    # video_name_list = video_name_list[3:]
    for item in video_name_list:
        if item.split('.')[-1] != 'aedat4':
            continue
        # if item != 'dvSave-2023_03_03_19_29_25.aedat4':
        #     continue
        video_name = item.split('.')[-2]
        print(video_name)
        print(item)
        target_video_dir = os.path.join(target_dir, video_name)
        if not os.path.exists(target_video_dir):
            os.makedirs(target_video_dir)
        extract_davis(os.path.join(source_dir, item), target_video_dir)
