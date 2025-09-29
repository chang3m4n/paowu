# trans.py
import numpy as np
import cv2
import os
import atexit
import logging
from enum import Enum
from numba import jit
import glob

logger = logging.getLogger(__name__)


class ExposureMode(Enum):
    DURATION = 1
    COUNT = 2
    AREA_COUNT = 3
    SOURCE = 4


class EventRenderer(object):
    def __init__(
            self,
            full_scale_count=3,
            output_path=None,
            dvs_vid=None,
            preview=False,
            exposure_mode=ExposureMode.DURATION,
            exposure_value=1 / 300.0,
            area_dimension=None,
            frame_times_suffix='-frame_times.txt',
            avi_frame_rate=30,
            convert_to_grayscale=True):

        self.exposure_mode = exposure_mode
        self.exposure_value = exposure_value
        self.output_path = output_path
        self.width = None
        self.height = None
        self.full_scale_count = full_scale_count
        self.dvs_frame_times_suffix = frame_times_suffix
        self.frame_rate_hz = None
        self.event_count = None
        self.frameIntevalS = None
        self.avi_frame_rate = avi_frame_rate
        self.convert_to_grayscale = convert_to_grayscale

        self.area_counts = None
        self.area_count = None
        self.area_dimension = area_dimension

        if self.exposure_mode == ExposureMode.DURATION:
            self.frame_rate_hz = 1 / self.exposure_value
            self.frameIntevalS = 1 / self.frame_rate_hz
        elif self.exposure_mode == ExposureMode.COUNT:
            self.event_count = int(self.exposure_value)
        elif self.exposure_mode == ExposureMode.AREA_COUNT:
            self.area_count = int(self.exposure_value)
        elif self.exposure_mode == ExposureMode.SOURCE:
            pass
        else:
            raise ValueError(f'exposure mode {self.exposure_mode} is unknown')

        self.video_output_file_name = dvs_vid
        self.video_output_file = None
        self.frame_times_output_file = None
        self.preview = preview
        self.preview_resized = False
        self.numFramesWritten = 0
        atexit.register(self.cleanup)

        self.currentFrameStartTime = None
        self.currentFrame = None
        self.printed_empty_packet_warning = False

    def cleanup(self):
        if self.video_output_file is not None:
            logger.info(f"Closing DVS video output file after writing {self.numFramesWritten} frames")
            if hasattr(self.video_output_file, 'release'):
                self.video_output_file.release()
            if self.frame_times_output_file is not None:
                self.frame_times_output_file.close()
            cv2.destroyAllWindows()

    def _check_outputs_open(self):
        if self.video_output_file is not None:
            return

        if not self.height or not self.width:
            raise ValueError('height and width not set for output video')

        if self.output_path and self.video_output_file_name:
            # 创建输出目录
            os.makedirs(self.output_path, exist_ok=True)

            # 视频文件
            fn = os.path.join(self.output_path, self.video_output_file_name)
            if not fn.endswith('.avi'):
                fn += '.avi'

            logger.info('opening DVS video output file ' + fn)
            fourcc = cv2.VideoWriter_fourcc(*'XVID')
            self.video_output_file = cv2.VideoWriter(
                fn, fourcc, self.avi_frame_rate,
                (self.width, self.height), isColor=True
            )

            # 帧时间文件
            fn_times = os.path.splitext(fn)[0] + self.dvs_frame_times_suffix
            logger.info('opening DVS frame times file ' + fn_times)
            self.frame_times_output_file = open(fn_times, 'w')
            s = f'# frame times for {self.video_output_file_name}\n# frame# time(s)\n'
            self.frame_times_output_file.write(s)

    def render_events_to_frames(self, event_arr: np.ndarray,
                                height: int, width: int,
                                return_frames=False) -> np.ndarray:

        self.width = width
        self.height = height
        self._check_outputs_open()

        if event_arr is None or event_arr.shape[0] == 0:
            if not self.printed_empty_packet_warning:
                logger.info('No events to process')
                self.printed_empty_packet_warning = True
            return None

        # 如果事件已经是4列的[ts, x, y, pol]，直接使用
        if event_arr.shape[1] == 4:
            # 已经是标准事件格式，不需要转换
            pass
        elif self.convert_to_grayscale and event_arr.shape[1] > 4:
            # 如果有颜色信息，转换为灰度
            event_arr = self._convert_color_events_to_grayscale(event_arr)
        else:
            # 其他格式，取前4列
            event_arr = event_arr[:, :4]

        ts = event_arr[:, 0]
        if self.exposure_mode == ExposureMode.DURATION:
            if self.currentFrameStartTime is None:
                self.currentFrameStartTime = ts[0]

            nextFrameStartTs = self.currentFrameStartTime + self.frameIntevalS

        returnedFrames = None
        thisFrameIdx = 0
        numEvents = len(ts)
        histrange = np.asarray([(0, v) for v in (self.height, self.width)], dtype=np.int64)
        doneWithTheseEvents = False

        @jit(nopython=True)
        def search_duration_idx(ts, curr_start, next_start):
            start = np.searchsorted(ts, curr_start, side="left")
            end = np.searchsorted(ts, next_start, side="right")
            return start, end

        @jit(nopython=True)
        def normalize_frame(curr_frame, full_scale_count):
            return (curr_frame + full_scale_count) / float(full_scale_count * 2)

        start, end = 0, numEvents
        self.currentFrame = None

        while not doneWithTheseEvents:
            if self.exposure_mode == ExposureMode.DURATION:
                start, end = search_duration_idx(
                    ts[thisFrameIdx:], self.currentFrameStartTime, nextFrameStartTs)
            elif self.exposure_mode == ExposureMode.COUNT:
                start = thisFrameIdx
                end = start + self.event_count
            elif self.exposure_mode == ExposureMode.SOURCE:
                start = 0
                end = numEvents

            if end >= numEvents - 1:
                doneWithTheseEvents = True
                end = numEvents - 1

            events = event_arr[start:end]
            self.accumulate_event_frame(events, histrange)

            if not doneWithTheseEvents or self.exposure_mode == ExposureMode.SOURCE:
                if self.exposure_mode == ExposureMode.DURATION:
                    self.currentFrameStartTime += self.frameIntevalS
                    nextFrameStartTs = self.currentFrameStartTime + self.frameIntevalS
                elif self.exposure_mode == ExposureMode.COUNT:
                    thisFrameIdx = end

                img = normalize_frame(self.currentFrame, self.full_scale_count)
                img_3channel = self._convert_to_3channel_grayscale(img)

                self.currentFrame = None

                if return_frames:
                    if returnedFrames is None:
                        returnedFrames = img_3channel[np.newaxis, ...]
                    else:
                        returnedFrames = np.concatenate((returnedFrames, img_3channel[np.newaxis, ...]))

                if self.video_output_file:
                    self.video_output_file.write((img_3channel * 255).astype(np.uint8))

                    if self.exposure_mode == ExposureMode.SOURCE:
                        t = ts[0] if len(ts) > 0 else float('nan')
                    else:
                        if self.exposure_mode == ExposureMode.COUNT:
                            t = (ts[start] + ts[end]) / 2
                        else:
                            t = self.currentFrameStartTime + self.frameIntevalS / 2

                    self.frame_times_output_file.write(f'{self.numFramesWritten}\t{t:10.6f}\n')
                    self.numFramesWritten += 1

                if self.preview:
                    name = str(self.video_output_file_name)
                    cv2.namedWindow(name, cv2.WINDOW_NORMAL)
                    cv2.imshow(name, img_3channel)
                    if not self.preview_resized:
                        cv2.resizeWindow(name, 800, 600)
                        self.preview_resized = True
                    k = cv2.waitKey(30)
                    if k == 27 or k == ord('x'):
                        exit()

        return returnedFrames

    def _convert_to_3channel_grayscale(self, img: np.ndarray) -> np.ndarray:
        """将单通道灰度图像转换为3通道灰度图像"""
        if len(img.shape) == 2:
            img_3channel = np.stack([img, img, img], axis=2)
        else:
            img_3channel = img
        return img_3channel

    def hist2d_numba_seq(self, events_xy, bins, ranges):
        """替代hist2d_numba_seq的简单实现"""
        hist, _, _ = np.histogram2d(
            events_xy[0], events_xy[1],
            bins=bins, range=ranges
        )
        return hist

    def accumulate_event_frame(self, events, histrange):
        """累积事件帧"""
        pol_on = (events[:, 3] == 1)
        pol_off = ~pol_on

        img_on = self.hist2d_numba_seq(
            np.array([events[pol_on, 2], events[pol_on, 1]]),
            bins=np.asarray([self.height, self.width]),
            ranges=histrange
        )
        img_off = self.hist2d_numba_seq(
            np.array([events[pol_off, 2], events[pol_off, 1]]),
            bins=np.asarray([self.height, self.width]),
            ranges=histrange
        )

        if self.currentFrame is None:
            self.currentFrame = np.zeros_like(img_on)

        self.currentFrame = np.clip(
            self.currentFrame + (img_on - img_off),
            -self.full_scale_count, self.full_scale_count
        )


def read_aedat4_events_dv_fixed(filename):
    """修复的dv库读取方法"""
    try:
        import dv
        print(f"Reading events from: {filename}")

        with dv.AedatFile(filename) as f:
            # 检查可用的事件流
            print(f"Available streams: {f.names}")

            # 尝试不同的事件流名称
            event_streams = ['events', 'Events', 'event', 'Event']
            events_data = None

            for stream_name in event_streams:
                if stream_name in f.names:
                    print(f"Found event stream: {stream_name}")
                    events_data = f[stream_name]
                    break

            if events_data is None:
                print("No event stream found")
                return np.array([])

            event_list = []
            total_events = 0

            # 正确的方式遍历事件包
            for packet in events_data:
                # 检查packet是否有numpy方法
                if hasattr(packet, 'numpy'):
                    # 转换为numpy数组
                    packet_array = packet.numpy()
                    if len(packet_array) > 0:
                        events_packet = np.column_stack([
                            packet_array['timestamp'] / 1e6,  # 转换为秒
                            packet_array['x'].astype(np.float64),
                            packet_array['y'].astype(np.float64),
                            packet_array['polarity'].astype(np.float64)
                        ])
                        event_list.append(events_packet)
                        total_events += len(packet_array)
                else:
                    # 备用方法：直接访问属性
                    try:
                        if len(packet) > 0:  # 检查packet是否有长度
                            packet_array = np.column_stack([
                                packet.timestamp / 1e6,
                                packet.x.astype(np.float64),
                                packet.y.astype(np.float64),
                                packet.polarity.astype(np.float64)
                            ])
                            event_list.append(packet_array)
                            total_events += len(packet)
                    except:
                        # 如果packet没有长度，尝试其他方法
                        print("Packet doesn't have length, trying alternative approach")
                        continue

            if event_list:
                all_events = np.vstack(event_list)
                print(f"Successfully read {len(all_events)} events")
                return all_events
            else:
                print("No events found in file")
                return np.array([])

    except Exception as e:
        print(f"Error reading with dv library: {e}")
        import traceback
        traceback.print_exc()
        return np.array([])


def read_aedat4_events_sequential(filename):
    """顺序读取事件的方法"""
    try:
        import dv
        print(f"Reading events sequentially from: {filename}")

        with dv.AedatFile(filename) as f:
            # 找到事件流
            event_streams = ['events', 'Events', 'event', 'Event']
            events_data = None

            for stream_name in event_streams:
                if stream_name in f.names:
                    events_data = f[stream_name]
                    break

            if events_data is None:
                print("No event stream found")
                return np.array([])

            event_list = []
            event_count = 0
            batch_size = 10000  # 每批处理的事件数量

            print("Reading events sequentially...")

            # 使用迭代器逐个读取事件
            for event in events_data:
                event_list.append([
                    event.timestamp / 1e6,  # 转换为秒
                    float(event.x),
                    float(event.y),
                    float(event.polarity)
                ])
                event_count += 1

                # 批量处理以节省内存
                if len(event_list) >= batch_size:
                    print(f"Processed {event_count} events...")
                    # 这里可以添加批量处理逻辑

            if event_list:
                events_array = np.array(event_list)
                print(f"Successfully read {len(events_array)} events sequentially")
                return events_array
            else:
                print("No events found")
                return np.array([])

    except Exception as e:
        print(f"Error in sequential reading: {e}")
        return np.array([])


def read_aedat4_events_simple_dv(filename):
    """最简单的dv库读取方法"""
    try:
        import dv
        print(f"Using simple dv reading for: {filename}")

        events_list = []

        with dv.AedatFile(filename) as f:
            # 直接获取所有事件
            events = []
            for event in f['events']:
                events_list.append([
                    event.timestamp / 1e6,
                    float(event.x),
                    float(event.y),
                    float(event.polarity)
                ])

        if events_list:
            events_array = np.array(events_list)
            print(f"Simple dv method read {len(events_array)} events")
            return events_array
        else:
            print("No events with simple method")
            return np.array([])

    except Exception as e:
        print(f"Simple dv method failed: {e}")
        return np.array([])


def get_sensor_resolution(events):
    """从事件数据中获取传感器分辨率"""
    if len(events) == 0:
        return 720, 1280  # 默认分辨率

    max_x = int(np.max(events[:, 1])) + 1
    max_y = int(np.max(events[:, 2])) + 1

    print(f"Detected max coordinates: x={max_x}, y={max_y}")

    # 使用检测到的分辨率，但限制最大值
    width = min(max_x, 1920)
    height = min(max_y, 1080)

    print(f"Using resolution: {width}x{height}")
    return height, width


def batch_process_aedat4_files(input_folder, output_folder):
    """批量处理多个AEDAT4文件"""
    aedat_files = glob.glob(os.path.join(input_folder, "*.aedat4"))
    print(f"Found {len(aedat_files)} AEDAT4 files")

    successful_files = 0

    for i, aedat_file in enumerate(aedat_files):
        print(f"\n{'=' * 60}")
        print(f"Processing file {i + 1}/{len(aedat_files)}: {os.path.basename(aedat_file)}")
        print(f"{'=' * 60}")

        # 尝试不同的读取方法
        events = read_aedat4_events_simple_dv(aedat_file)
        if len(events) == 0:
            events = read_aedat4_events_sequential(aedat_file)
        if len(events) == 0:
            events = read_aedat4_events_dv_fixed(aedat_file)

        if len(events) == 0:
            print(f"❌ Skipping file (could not read events): {aedat_file}")
            continue

        # 获取传感器分辨率
        height, width = get_sensor_resolution(events)

        # 创建输出文件名
        base_name = os.path.splitext(os.path.basename(aedat_file))[0]
        output_video = f"{base_name}_dvs.avi"

        # 创建渲染器
        renderer = EventRenderer(
            output_path=output_folder,
            dvs_vid=output_video,
            convert_to_grayscale=False,
            exposure_mode=ExposureMode.DURATION,
            exposure_value=1 / 25.0,  # 25 FPS
            preview=False,
            avi_frame_rate=25,
            full_scale_count=5
        )

        try:
            # 渲染事件
            print("Rendering events to video...")
            renderer.render_events_to_frames(
                event_arr=events,
                height=height,
                width=width,
                return_frames=False
            )

            successful_files += 1
            print(f"✅ Successfully processed: {output_video}")

        except Exception as e:
            print(f"❌ Processing failed: {e}")
            import traceback
            traceback.print_exc()

        finally:
            # 清理
            renderer.cleanup()

    print(f"\n🎉 Processing completed! Successfully processed {successful_files}/{len(aedat_files)} files")


if __name__ == "__main__":
    # 设置日志
    logging.basicConfig(level=logging.INFO)

    # 处理文件
    input_folder = "D:/Paowu/抛物大创/0110-data/0110-data"
    output_folder = "./output_videos"

    # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)

    print("Starting AEDAT4 file processing...")
    batch_process_aedat4_files(input_folder, output_folder)