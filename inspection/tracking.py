"""Class-aware greedy IoU association; experimental, not physical defect counting."""
import math


def box_iou(a, b):
    intersection = max(0., min(a[2], b[2]) - max(a[0], b[0])) * max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0.


class DetectionTracker:
    def __init__(self, iou_threshold=.3, persistent_hits=3, max_missed=3, max_gap_seconds=1.5):
        if not 0 < iou_threshold <= 1 or persistent_hits < 1 or max_missed < 0 or max_gap_seconds <= 0:
            raise ValueError("Invalid tracking configuration.")
        self.iou_threshold = iou_threshold
        self.persistent_hits = persistent_hits
        self.max_missed = max_missed
        self.max_gap_seconds = max_gap_seconds
        self._tracks = {}
        self._next_id = 1
        self._last_time = None
        self._shape = None

    def reset(self):
        """Forget associations on resume; never recycle IDs in this model session."""
        self._tracks.clear()
        self._last_time = None
        self._shape = None

    def update(self, detections, timestamp, image_shape):
        if not math.isfinite(timestamp) or (self._last_time is not None and timestamp < self._last_time):
            raise ValueError("Tracking requires finite monotonic timestamps.")
        rows = [dict(d) for d in detections]
        for row in rows:
            box = row['box_xyxy']
            if len(box) != 4 or not all(math.isfinite(v) for v in box) or not (box[0] < box[2] and box[1] < box[3]):
                raise ValueError("Invalid tracking box.")
        shape = tuple(image_shape[:2])
        if self._shape is not None and shape != self._shape:
            self.reset()
        self._shape = shape
        self._last_time = timestamp
        self._tracks = {i:t for i,t in self._tracks.items()
                        if timestamp-t['last_seen'] <= self.max_gap_seconds}
        candidates = []
        for i, track in self._tracks.items():
            for j, row in enumerate(rows):
                if track['class_id'] == row['class_id']:
                    overlap = box_iou(track['box'], row['box_xyxy'])
                    if overlap >= self.iou_threshold:
                        candidates.append((-overlap, i, j))
        assigned_tracks, assigned_rows = set(), {}
        for _, i, j in sorted(candidates):
            if i not in assigned_tracks and j not in assigned_rows:
                assigned_tracks.add(i)
                assigned_rows[j] = i
        for i, track in list(self._tracks.items()):
            if i not in assigned_tracks:
                track['missed'] += 1
                track['consecutive'] = 0
                if track['missed'] > self.max_missed:
                    del self._tracks[i]
        for j, row in enumerate(rows):
            i = assigned_rows.get(j)
            if i is None:
                i = self._next_id
                self._next_id += 1
                self._tracks[i] = dict(class_id=row['class_id'], box=list(row['box_xyxy']),
                                       last_seen=timestamp, hits=0, consecutive=0, missed=0)
            track = self._tracks[i]
            track.update(box=list(row['box_xyxy']), last_seen=timestamp, missed=0)
            track['hits'] += 1
            track['consecutive'] += 1
            row.update(track_id=i, track_hits=track['hits'],
                       consecutive_hits=track['consecutive'],
                       track_status='persistent' if track['consecutive'] >= self.persistent_hits else 'new_or_reacquired')
        return rows

    def description(self):
        return dict(method='class-aware greedy IoU', iou_threshold=self.iou_threshold,
                    persistent_hits=self.persistent_hits, max_missed_processed_frames=self.max_missed,
                    max_gap_seconds=self.max_gap_seconds,
                    scope='IDs are local to the model session. Reset on resume or resolution change. Fast motion, occlusion and class changes can create new IDs. Persistence is not defect confirmation; IDs are not unique physical defect counts.')
