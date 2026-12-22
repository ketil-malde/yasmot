from os import makedirs
from os.path import basename, exists, join, splitext

from yasmot.definitions import BBox, Frame, getcls
from yasmot.parser import list_images

VALID_SAVE_OPTIONS = {'labels', 'images', 'conf'}


def parse_save_option(save_str):
    """Parse comma-separated --save flags (labels, images, conf)."""
    if not save_str:
        return set()
    opts = {s.strip().lower() for s in save_str.split(',') if s.strip()}
    unknown = opts - VALID_SAVE_OPTIONS
    if unknown:
        raise ValueError(
            f'Unknown --save option(s): {", ".join(sorted(unknown))}. '
            f'Valid options: {", ".join(sorted(VALID_SAVE_OPTIONS))}'
        )
    return opts


class YoloDetector:
    """Wrapper around Ultralytics YOLO for running detection on image files/directories."""

    def __init__(self, weights, conf=0.25, device=None):
        if not exists(weights):
            raise FileNotFoundError(f'YOLO weights file not found: {weights}')
        try:
            from ultralytics import YOLO
        except ImportError as e:
            raise ImportError(
                'ultralytics is required for --weights mode. '
                'Install it with: pip install "yasmot[yolo]" (or pip install ultralytics)'
            ) from e

        self.weights = weights
        self.conf = conf
        self.device = device
        self.model = YOLO(weights)
        self.names = dict(self.model.names)
        self.name_to_id = {str(v): int(k) for k, v in self.names.items()}

    def _result_to_frame(self, image_path, result):
        fid = basename(image_path)
        bbs = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xywhn = boxes.xywhn.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            clss = boxes.cls.cpu().tolist()
            for (xc, yc, w, h), pr, cls_idx in zip(xywhn, confs, clss):
                cls_id = int(cls_idx)
                cls_name = str(self.names.get(cls_id, cls_id))
                bbs.append(
                    BBox(
                        frameid=fid,
                        x=float(xc),
                        y=float(yc),
                        w=float(w),
                        h=float(h),
                        cls=cls_name,
                        pr=float(pr),
                    )
                )
        return Frame(frameid=fid, bboxes=bbs)

    def predict_frame(self, image_path):
        """Run YOLO on a single image path and return a yasmot Frame."""
        if not exists(image_path):
            raise FileNotFoundError(f'Image file not found: {image_path}')
        kwargs = {'conf': self.conf, 'verbose': False}
        if self.device is not None:
            kwargs['device'] = self.device
        results = self.model.predict([image_path], **kwargs)
        return self._result_to_frame(image_path, results[0])

    def predict_dir(self, dirname, batch_size=16):
        """Run YOLO on all images in a directory and return sorted list[Frame]."""
        img_paths = list_images(dirname)
        if not img_paths:
            return []
        kwargs = {'conf': self.conf, 'verbose': False}
        if self.device is not None:
            kwargs['device'] = self.device

        frames = []
        for start in range(0, len(img_paths), batch_size):
            batch = img_paths[start:start + batch_size]
            results = self.model.predict(batch, **kwargs)
            for img_path, res in zip(batch, results):
                frames.append(self._result_to_frame(img_path, res))
        return frames


def _extract_side_boxes(bboxes, stereo_side=None):
    """Extract BBoxes for either mono frames or one side (0=left, 1=right) of stereo frames."""
    if stereo_side is None:
        return [b for b in bboxes if b is not None]
    return [b[stereo_side] for b in bboxes if b is not None and b[stereo_side] is not None]


def save_yolo_labels(frames, out_dir, save_conf=False, name_to_id=None, stereo_side=None):
    """Write per-frame YOLO .txt label files (5-col, or 6-col when save_conf=True)."""
    makedirs(out_dir, exist_ok=True)
    for frame in frames:
        stem = splitext(frame.frameid)[0]
        out_path = join(out_dir, stem + '.txt')
        bbs = _extract_side_boxes(frame.bboxes, stereo_side=stereo_side)
        with open(out_path, 'w') as fp:
            for b in bbs:
                cls_tok = name_to_id.get(b.cls, b.cls) if name_to_id else b.cls
                if save_conf:
                    fp.write(f'{cls_tok} {b.x:.6f} {b.y:.6f} {b.w:.6f} {b.h:.6f} {b.pr:.6f}\n')
                else:
                    fp.write(f'{cls_tok} {b.x:.6f} {b.y:.6f} {b.w:.6f} {b.h:.6f}\n')


def _track_color(key):
    """Deterministic BGR color for a track ID or class label."""
    h = abs(hash(str(key)))
    return (
        50 + (h * 37) % 205,
        50 + (h * 73) % 205,
        50 + (h * 151) % 205,
    )


def save_annotated_images(
    frames,
    src_image_dir,
    out_dir,
    save_conf=False,
    tracked=False,
    track_labels=None,
    stereo_side=None,
):
    """Render bounding boxes (with track IDs when tracked=True) onto source images and save."""
    try:
        import cv2
    except ImportError as e:
        raise ImportError('opencv-python is required for --save images.') from e

    makedirs(out_dir, exist_ok=True)
    frame_map = {f.frameid: f for f in frames}
    img_paths = list_images(src_image_dir)

    for img_path in img_paths:
        fid = basename(img_path)
        img = cv2.imread(img_path)
        if img is None:
            continue
        ih, iw = img.shape[:2]
        frame = frame_map.get(fid)
        if frame is not None:
            bbs = _extract_side_boxes(frame.bboxes, stereo_side=stereo_side)
            for b in bbs:
                x1 = int(max(0, round((b.x - b.w / 2.0) * iw)))
                y1 = int(max(0, round((b.y - b.h / 2.0) * ih)))
                x2 = int(min(iw - 1, round((b.x + b.w / 2.0) * iw)))
                y2 = int(min(ih - 1, round((b.y + b.h / 2.0) * ih)))

                if tracked:
                    tid = b.cls
                    cls_name = track_labels.get(int(tid), '') if track_labels and str(tid).isdigit() else ''
                    label_parts = [f'ID:{tid}']
                    if cls_name:
                        label_parts.append(str(cls_name))
                    color = _track_color(tid)
                else:
                    label_parts = [str(b.cls)]
                    color = _track_color(b.cls)

                if save_conf:
                    label_parts.append(f'{b.pr:.2f}')
                text = ' '.join(label_parts)

                cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                ty = max(y1 - 4, th + 4)
                cv2.rectangle(img, (x1, ty - th - 4), (x1 + tw + 4, ty + baseline - 2), color, -1)
                cv2.putText(img, text, (x1 + 2, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.imwrite(join(out_dir, fid), img)
