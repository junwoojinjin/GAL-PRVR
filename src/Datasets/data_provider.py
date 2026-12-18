import json
import torch
import torch.utils.data as data
import numpy as np
import re
import h5py
import os


def getVideoId(cap_id):
    vid_id = cap_id.split('#')[0]
    return vid_id


def clean_str(string):
    string = re.sub(r"[^A-Za-z0-9]", " ", string)
    return string.strip().lower().split()


def read_video_ids(cap_file):
    video_ids_list = []
    with open(cap_file, 'r') as cap_reader:
        for line in cap_reader.readlines():
            cap_id, caption = line.strip().split(' ', 1)
            video_id = getVideoId(cap_id)
            if video_id not in video_ids_list:
                video_ids_list.append(video_id)
    return video_ids_list


def average_to_fixed_length(visual_input, map_size):
    visual_input = torch.from_numpy(visual_input)
    num_sample_clips = map_size
    num_clips = visual_input.shape[0]
    idxs = torch.arange(0, num_sample_clips + 1, 1.0) / num_sample_clips * num_clips
    idxs = torch.min(torch.round(idxs).long(), torch.tensor(num_clips - 1))

    new_visual_input = []
    for i in range(num_sample_clips):
        s_idx, e_idx = idxs[i].item(), idxs[i + 1].item()
        if s_idx < e_idx:
            new_visual_input.append(torch.mean(visual_input[s_idx:e_idx], dim=0))
        else:
            new_visual_input.append(visual_input[s_idx])
    new_visual_input = torch.stack(new_visual_input, dim=0).numpy()
    return new_visual_input


def uniform_feature_sampling(features, max_len, return_segments=False):
    num_clips = features.shape[0]
    if max_len is None or num_clips <= max_len:
        if not return_segments:
            return features
        segments = np.zeros((num_clips, 2), dtype=np.int32)
        for i in range(num_clips):
            segments[i, 0] = i
            segments[i, 1] = min(i + 1, num_clips)
        return features, segments

    idxs = np.arange(0, max_len + 1, 1.0) / max_len * num_clips
    idxs = np.round(idxs).astype(np.int32)
    idxs[idxs > num_clips - 1] = num_clips - 1
    new_features = []
    segments = []
    for i in range(max_len):
        s_idx, e_idx = idxs[i], idxs[i + 1]
        if s_idx < e_idx:
            new_features.append(np.mean(features[s_idx:e_idx], axis=0))
        else:
            new_features.append(features[s_idx])
        start_idx = s_idx
        end_idx = max(s_idx + 1, e_idx)
        end_idx = min(end_idx, num_clips)
        segments.append([start_idx, end_idx])
    new_features = np.asarray(new_features)

    if return_segments:
        return new_features, np.asarray(segments, dtype=np.int32)
    return new_features


def l2_normalize_np_array(np_array, eps=1e-5):
    """np_array: np.ndarray, (*, D), where the last dim will be normalized"""
    return np_array / (np.linalg.norm(np_array, axis=-1, keepdims=True) + eps)


def collate_train(data):
    """Build mini-batch tensors from a list of (video, caption) tuples."""
    if data[0][1] is not None:
        data.sort(key=lambda x: len(x[1]), reverse=True)
    (clip_video_features,
     frame_video_features,
     captions,
     idxs,
     cap_ids,
     video_ids,
     frame_segments_list,
     cap_timestamps_list) = zip(*data)

    # videos
    clip_videos = torch.cat(clip_video_features, dim=0).float()

    video_lengths = [len(frame) for frame in frame_video_features]
    frame_vec_len = len(frame_video_features[0][0])
    max_video_len = max(video_lengths) if video_lengths else 0
    frame_videos = torch.zeros(len(frame_video_features), max_video_len, frame_vec_len)
    videos_mask = torch.zeros(len(frame_video_features), max_video_len)
    frame_index_map = torch.zeros(len(frame_video_features), max_video_len, 2, dtype=torch.long)
    for i, frames in enumerate(frame_video_features):
        end = video_lengths[i]
        frame_videos[i, :end, :] = frames[:end, :]
        videos_mask[i, :end] = 1.0
        segments = frame_segments_list[i]
        seg_len = min(segments.shape[0], max_video_len)
        frame_index_map[i, :seg_len, :] = segments[:seg_len, :]

    # captions
    feat_dim = captions[0][0].shape[-1]

    merge_captions = []
    merged_cap_ids = []
    merged_video_ids = []
    merged_timestamp_frames = []
    merged_timestamp_secs = []
    all_lengths = []
    labels = []

    for batch_idx, (caps, caps_ids_per_video, cap_timestamps_per_video) in enumerate(
            zip(captions, cap_ids, cap_timestamps_list)):
        for cap_tensor, cap_id, cap_ts in zip(caps, caps_ids_per_video, cap_timestamps_per_video):
            labels.append(batch_idx)
            all_lengths.append(len(cap_tensor))
            merge_captions.append(cap_tensor)
            merged_cap_ids.append(cap_id)
            merged_video_ids.append(video_ids[batch_idx])
            merged_timestamp_frames.append(cap_ts[:2])
            merged_timestamp_secs.append(cap_ts[2:])

    target = torch.zeros(len(all_lengths), max(all_lengths), feat_dim)
    words_mask = torch.zeros(len(all_lengths), max(all_lengths))

    for index, cap in enumerate(merge_captions):
        end = all_lengths[index]
        target[index, :end, :] = cap[:end, :]
        words_mask[index, :end] = 1.0

    if merged_timestamp_frames:
        text_timestamp_frames = torch.tensor(merged_timestamp_frames, dtype=torch.long)
        text_timestamp_secs = torch.tensor(merged_timestamp_secs, dtype=torch.float32)
    else:
        text_timestamp_frames = torch.zeros((0, 2), dtype=torch.long)
        text_timestamp_secs = torch.zeros((0, 2), dtype=torch.float32)

    return dict(clip_video_features=clip_videos,
                frame_video_features=frame_videos,
                videos_mask=videos_mask,
                frame_index_map=frame_index_map,
                frame_video_lengths=torch.tensor(video_lengths, dtype=torch.long),
                text_feat=target,
                text_mask=words_mask,
                text_labels=labels,
                text_ids=merged_cap_ids,
                text_video_ids=merged_video_ids,
                text_timestamp_frames=text_timestamp_frames,
                text_timestamp_secs=text_timestamp_secs)


def collate_frame_val(data):
    clip_video_features, frame_video_features, frame_segments_list, idxs, video_ids = zip(*data)

    clip_videos = torch.cat(clip_video_features, dim=0).float()

    video_lengths = [len(frame) for frame in frame_video_features]
    frame_vec_len = len(frame_video_features[0][0])
    max_video_len = max(video_lengths) if video_lengths else 0
    frame_videos = torch.zeros(len(frame_video_features), max_video_len, frame_vec_len)
    videos_mask = torch.zeros(len(frame_video_features), max_video_len)
    frame_index_map = torch.zeros(len(frame_video_features), max_video_len, 2, dtype=torch.long)
    for i, frames in enumerate(frame_video_features):
        end = video_lengths[i]
        frame_videos[i, :end, :] = frames[:end, :]
        videos_mask[i, :end] = 1.0
        segments = frame_segments_list[i]
        seg_len = min(segments.shape[0], max_video_len)
        frame_index_map[i, :seg_len, :] = segments[:seg_len, :]

    return (clip_videos, frame_videos, videos_mask, frame_index_map,
            torch.tensor(video_lengths, dtype=torch.long), idxs, video_ids)


def collate_text_val(data):
    if data[0][0] is not None:
        data.sort(key=lambda x: len(x[0]), reverse=True)
    captions, idxs, cap_ids, timestamp_frames_list, timestamp_secs_list = zip(*data)

    if captions[0] is not None:
        lengths = [len(cap) for cap in captions]
        target = torch.zeros(len(captions), max(lengths), captions[0].shape[-1])
        words_mask = torch.zeros(len(captions), max(lengths))
        for i, cap in enumerate(captions):
            end = lengths[i]
            target[i, :end] = cap[:end]
            words_mask[i, :end] = 1.0
    else:
        target = None
        words_mask = None

    timestamp_frames = torch.stack(timestamp_frames_list)
    timestamp_secs = torch.stack(timestamp_secs_list)

    return target, words_mask, idxs, cap_ids, timestamp_frames, timestamp_secs


class Dataset4PRVR(data.Dataset):
    """Load captions and video frame features by pre-trained CNN model."""

    def __init__(self, cap_file, visual_feat_path, text_feat_path, cfg,
                 timestamp_file=None, dataset_format='tvr'):
        self.captions = {}
        self.cap_ids = []
        self.video_ids = []
        self.vid_caps = {}

        with open(cap_file, 'r') as cap_reader:
            for line in cap_reader.readlines():
                cap_id, caption = line.strip().split(' ', 1)
                video_id = getVideoId(cap_id)
                self.captions[cap_id] = caption
                self.cap_ids.append(cap_id)
                if video_id not in self.video_ids:
                    self.video_ids.append(video_id)
                if video_id in self.vid_caps:
                    self.vid_caps[video_id].append(cap_id)
                else:
                    self.vid_caps[video_id] = [cap_id]

        self.visual_feat = h5py.File(visual_feat_path, 'r')
        self.text_feat = h5py.File(text_feat_path, 'r')

        self.map_size = cfg['map_size']
        self.max_ctx_len = cfg['max_ctx_l']
        self.max_desc_len = cfg['max_desc_l']
        self.frame_fps = cfg.get('frame_fps', 3.0)

        if timestamp_file is not None and os.path.exists(timestamp_file):
            self.caption_timestamps = self._load_timestamp_lookup(timestamp_file, dataset_format)
        else:
            self.caption_timestamps = {}

        self.length = len(self.vid_caps)

    @staticmethod
    def _load_timestamp_lookup(timestamp_file, dataset_format='tvr'):
        """Build a cap_id -> [start_sec, end_sec] lookup from a JSONL timestamp file.

        dataset_format='tvr': JSONL uses 'vid_name' and 'ts'; cap_id is 'vid#enc#N'
        dataset_format='qvh': JSONL uses 'vid' and 'relevant_windows'; cap_id is 'vid#N'
        """
        caption_timestamps = {}
        if dataset_format == 'qvh':
            from collections import defaultdict
            vid_queries = defaultdict(list)
            with open(timestamp_file, 'r') as f:
                for line in f:
                    entry = json.loads(line)
                    vid = entry.get('vid')
                    if vid is None:
                        continue
                    qid = entry.get('qid', 0)
                    windows = entry.get('relevant_windows', [[0.0, 0.0]])
                    vid_queries[vid].append((qid, windows[0]))
            for vid, qid_windows in vid_queries.items():
                for counter, (_, ts) in enumerate(sorted(qid_windows, key=lambda x: x[0])):
                    caption_timestamps[f"{vid}#{counter}"] = ts
        else:  # tvr / activitynet / charades format
            video_desc_counters = {}
            with open(timestamp_file, 'r') as f:
                for line in f:
                    entry = json.loads(line)
                    vid_name = entry.get('vid_name')
                    if vid_name is None:
                        continue
                    counter = video_desc_counters.get(vid_name, 0)
                    caption_timestamps[f"{vid_name}#enc#{counter}"] = entry.get('ts', [0.0, 0.0])
                    video_desc_counters[vid_name] = counter + 1
        return caption_timestamps

    def __getitem__(self, index):
        video_id = self.video_ids[index]
        cap_ids = self.vid_caps[video_id]

        frame_vecs = self.visual_feat[video_id][...]

        clip_video_feature = average_to_fixed_length(np.array(frame_vecs), self.map_size)
        clip_video_feature = l2_normalize_np_array(clip_video_feature)
        clip_video_feature = torch.from_numpy(clip_video_feature).unsqueeze(0)

        if self.max_ctx_len is not None:
            frame_sampling_output = uniform_feature_sampling(
                np.array(frame_vecs), self.max_ctx_len, return_segments=True)
            if isinstance(frame_sampling_output, tuple):
                frame_video_np, frame_segments = frame_sampling_output
            else:
                frame_video_np = frame_sampling_output
                frame_segments = np.array([[i, i + 1] for i in range(frame_video_np.shape[0])], dtype=np.int32)
        else:
            frame_video_np = np.array(frame_vecs)
            frame_segments = np.array([[i, i + 1] for i in range(frame_video_np.shape[0])], dtype=np.int32)

        frame_video_feature = l2_normalize_np_array(frame_video_np)
        frame_video_feature = torch.from_numpy(frame_video_feature)
        frame_segments = torch.from_numpy(frame_segments).long()

        cap_tensors = []
        cap_timestamps = []
        num_frames = frame_vecs.shape[0]
        if num_frames == 0:
            num_frames = 1
        for cap_id in cap_ids:
            cap_feat = self.text_feat[cap_id][...]
            cap_tensor = torch.from_numpy(l2_normalize_np_array(cap_feat))[:self.max_desc_len]
            cap_tensors.append(cap_tensor)
            ts = self.caption_timestamps.get(cap_id)
            if ts is None:
                cap_timestamps.append([-1, -1, 0.0, 0.0])
            else:
                st_sec, ed_sec = ts
                st_frame = int(np.floor(st_sec * self.frame_fps))
                ed_frame = int(np.ceil(ed_sec * self.frame_fps) - 1)
                st_frame = max(0, min(st_frame, num_frames - 1))
                ed_frame = max(st_frame, min(ed_frame, num_frames - 1))
                cap_timestamps.append([st_frame, ed_frame, float(st_sec), float(ed_sec)])

        return clip_video_feature, frame_video_feature, cap_tensors, index, cap_ids, video_id, frame_segments, cap_timestamps

    def __len__(self):
        return self.length


class VisDataSet4PRVR(data.Dataset):

    def __init__(self, visual_feat_path, cfg, video_ids=None, timestamp_file=None):
        self.visual_feat = h5py.File(visual_feat_path, 'r')
        self.video_ids = video_ids
        self.length = len(self.video_ids)
        self.map_size = cfg['map_size']
        self.max_ctx_len = cfg['max_ctx_l']
        self.frame_fps = cfg.get('frame_fps', 3.0)
        self.timestamp_file = timestamp_file

    def __getitem__(self, index):
        video_id = self.video_ids[index]
        frame_vecs = self.visual_feat[video_id][...]

        clip_video_feature = average_to_fixed_length(np.array(frame_vecs), self.map_size)
        clip_video_feature = l2_normalize_np_array(clip_video_feature)
        clip_video_feature = torch.from_numpy(clip_video_feature).unsqueeze(0)

        frame_sampling_output = uniform_feature_sampling(
            np.array(frame_vecs), self.max_ctx_len, return_segments=True)
        if isinstance(frame_sampling_output, tuple):
            frame_video_np, frame_segments = frame_sampling_output
        else:
            frame_video_np = frame_sampling_output
            frame_segments = np.array([[i, i + 1] for i in range(frame_video_np.shape[0])], dtype=np.int32)
        frame_video_np = l2_normalize_np_array(frame_video_np)
        frame_video_feature = torch.from_numpy(frame_video_np)
        frame_segments = torch.from_numpy(frame_segments).long()

        return clip_video_feature, frame_video_feature, frame_segments, index, video_id

    def __len__(self):
        return self.length


class TxtDataSet4PRVR(data.Dataset):
    """Load captions"""

    def __init__(self, cap_file, text_feat_path, cfg, timestamp_file=None, dataset_format='tvr'):
        self.captions = {}
        self.cap_ids = []
        with open(cap_file, 'r') as cap_reader:
            for line in cap_reader.readlines():
                cap_id, caption = line.strip().split(' ', 1)
                self.captions[cap_id] = caption
                self.cap_ids.append(cap_id)
        self.text_feat = h5py.File(text_feat_path, 'r')
        self.max_desc_len = cfg['max_desc_l']
        self.length = len(self.cap_ids)
        self.frame_fps = cfg.get('frame_fps', 3.0)
        if timestamp_file is not None and os.path.exists(timestamp_file):
            self.caption_timestamps = Dataset4PRVR._load_timestamp_lookup(timestamp_file, dataset_format)
        else:
            self.caption_timestamps = {}

    def __getitem__(self, index):
        cap_id = self.cap_ids[index]
        cap_feat = self.text_feat[cap_id][...]
        cap_tensor = torch.from_numpy(l2_normalize_np_array(cap_feat))[:self.max_desc_len]
        ts = self.caption_timestamps.get(cap_id)
        if ts is None:
            timestamp_frames = torch.tensor([-1, -1], dtype=torch.long)
            timestamp_secs = torch.tensor([0.0, 0.0], dtype=torch.float32)
        else:
            st_sec, ed_sec = ts
            st_frame = int(np.floor(st_sec * self.frame_fps))
            ed_frame = int(np.ceil(ed_sec * self.frame_fps) - 1)
            st_frame = max(0, st_frame)
            ed_frame = max(st_frame, ed_frame)
            timestamp_frames = torch.tensor([st_frame, ed_frame], dtype=torch.long)
            timestamp_secs = torch.tensor([float(st_sec), float(ed_sec)], dtype=torch.float32)

        return cap_tensor, index, cap_id, timestamp_frames, timestamp_secs

    def __len__(self):
        return self.length


if __name__ == '__main__':
    pass
