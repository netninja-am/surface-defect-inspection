"""NEU live inference and saving of selected inspection events."""
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import torch

from config import NEU_CLASSES, OUTPUT_DIR
from models.detectors import build_neu_retinanet
from inspection.measurements import ProcessingMeasurements
from inspection.quality import assess_frame_quality
from inspection.tracking import DetectionTracker

CHECKPOINT_SHA256 = "80089355d4b0afb26cfb4331079590c8a0494d097284f30774139f06dcbafe0f"


class LiveNEU:
    """Load the evaluated model once for one live inspection session."""
    def __init__(self, checkpoint_path):
        self.checkpoint_path = Path(checkpoint_path)
        if hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Checkpoint differs from the evaluated NEU model.")
        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        settings = checkpoint["settings"]
        if (settings["dataset"] != "NEU-DET" or
            settings["model"] != "retinanet_resnet50_fpn_v2" or
            settings["class_order"] != list(NEU_CLASSES) or settings["num_classes"] != 7):
            raise ValueError("Unexpected NEU model settings or class order.")
        self.settings = settings
        self.epoch = checkpoint["epoch"]
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_neu_retinanet(pretrained=False)
        self.model.transform.min_size = (settings["min_size"],)
        self.model.transform.max_size = settings["max_size"]
        self.model.score_thresh = settings["score_threshold_for_ap"]
        self.model.nms_thresh = settings["nms_threshold"]
        self.model.detections_per_img = settings["detections_per_image"]
        self.model.topk_candidates = settings["topk_candidates"]
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.to(self.device).eval()
        self.session_id = uuid4().hex
        self.measurements = ProcessingMeasurements(window=100)
        self.frames = 0
        self.tracker = DetectionTracker()

    def inspect(self, frame, sequence, camera_index, *, tracking_timestamp=None):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Expected a uint8 BGR camera frame.")
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        quality = assess_frame_quality(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255).to(self.device)
        previous = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
        try:
            torch.backends.cuda.matmul.allow_tf32 = self.settings["tf32"]
            torch.backends.cudnn.allow_tf32 = self.settings["tf32"]
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            with torch.inference_mode():
                prediction = self.model([tensor])[0]
            boxes = prediction["boxes"].cpu()
            scores = prediction["scores"].cpu()
            labels = prediction["labels"].cpu()
        finally:
            (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic) = previous
        if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all():
            raise RuntimeError("Non-finite model outputs.")
        if not ((labels >= 0) & (labels <= 6)).all():
            raise RuntimeError("Invalid NEU detection label.")
        keep = (labels > 0) & (scores >= 0.5)
        overlay = frame.copy()
        height, width = frame.shape[:2]
        detections = []
        colors = [(0, 180, 0), (0, 180, 255), (255, 180, 0), (180, 0, 255), (255, 0, 180), (0, 100, 255)]
        for box, score, label in zip(boxes[keep].tolist(), scores[keep].tolist(), labels[keep].tolist()):
            x1, y1, x2, y2 = map(float, box)
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise RuntimeError("Invalid predicted bounding box.")
            name = NEU_CLASSES[label - 1]
            detections.append(dict(class_id=label, class_name=name, score=score, box_xyxy=[x1, y1, x2, y2]))
            color = colors[label - 1]
            cv2.rectangle(overlay, (int(x1), int(y1)), (min(width-1, int(x2)), min(height-1, int(y2))), color, 2)
            text = f"{name} {score:.3f}"
            scale = max(.3, min(.6, width / 1000))
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
            tx = max(0, min(int(x1), width-tw-1))
            ty = min(height-3, max(th+3, int(y1)-5))
            cv2.putText(overlay, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
        detections = self.tracker.update(detections, time.monotonic() if tracking_timestamp is None else tracking_timestamp, frame.shape)
        for detection in detections:
            x1, y1, x2, y2 = detection["box_xyxy"]
            label = f"ID {detection['track_id']} | {detection['track_status']}"
            cv2.putText(overlay, label, (max(0, int(x1)), min(height-4, max(14, int(y2)-5))),
                        cv2.FONT_HERSHEY_SIMPLEX, .4, (255, 255, 255), 1, cv2.LINE_AA)
        elapsed = time.perf_counter() - start
        self.frames += 1
        self.measurements.record(elapsed, time.perf_counter(), warmup=self.frames == 1)
        now = datetime.now(timezone.utc).isoformat()
        result = dict(
            dataset="NEU-DET", model="retinanet_resnet50_fpn_v2", task="object_detection",
            inspection_kind="detection", model_key="neu_retinanet",
            created_at_utc=now, image_width=width, image_height=height,
            checkpoint=str(self.checkpoint_path.resolve()), checkpoint_sha256=CHECKPOINT_SHA256,
            checkpoint_epoch=self.epoch, manifest_sha256=self.settings["manifest_sha256"],
            threshold=.5, candidate_score_threshold=self.settings["score_threshold_for_ap"],
            display_threshold_calibrated=False, coordinate_format="zero-based xyxy in original image coordinates",
            detections=detections, detection_count=len(detections), frame_quality=quality,
            predicted_labels=sorted({d["class_id"] for d in detections}),
            scope_note="Experimental NEU steel detection. Camera accuracy is unvalidated; no detections does not establish a defect-free surface.",
            annotations_loaded=False, accuracy_calculated=False,
            tracking={**self.tracker.description(), "session_id": self.session_id},
            inspection_event=dict(event_id=f"{self.session_id}_{self.frames}", source="camera",
                mode="live_camera", session_id=self.session_id, frame_sequence=self.frames, camera_sequence=sequence,
                camera_index=camera_index, completed_at_utc=now, analysis_seconds=elapsed,
                warmup_frame=self.frames == 1, recent_performance=self.metrics(),
                timing_scope="Capture-quality checks, preprocessing, GPU-synchronized inference, CPU postprocessing, tracking and overlay drawing; excludes capture, model loading, saving, browser transfer and rendering."),
        )
        return dict(frame=frame, overlay=overlay, result=result)

    def metrics(self):
        return self.measurements.summary()


def save_live_frame(item):
    """Persist the exact frozen preview; no second inference or dataset access."""
    result = item["result"]
    event = result["inspection_event"]
    destination = OUTPUT_DIR / "predictions" / f"surface_frame_{event['event_id']}"
    destination.mkdir(parents=True, exist_ok=True)
    for name, array in (("input", item["frame"]), ("overlay", item["overlay"])):
        ok, encoded = cv2.imencode(".png", array)
        if not ok:
            raise RuntimeError("Cannot encode live inspection image.")
        data = encoded.tobytes()
        (destination / f"{name}.png").write_bytes(data)
        if name == "input":
            result["image_sha256"] = hashlib.sha256(data).hexdigest()
            event["input_sha256"] = result["image_sha256"]
            event["input_path"] = str((destination / "input.png").resolve())
    result.setdefault("original_filename", f"camera_{event['frame_sequence']}.png")
    result["image_filename"] = result["original_filename"]
    result["outputs"] = {"overlay": str((destination / "overlay.png").resolve())}
    for name, array in item.get("artifacts", {}).items():
        if name == "arrays":
            path = destination / "segmentation_arrays.npz"
            np.savez_compressed(path, **array)
        elif name == "native_anomaly_map":
            path = destination / "native_anomaly_map.npy"
            np.save(path, array, allow_pickle=False)
        else:
            path = destination / f"{name}.png"
            ok, encoded = cv2.imencode(".png", array)
            if not ok: raise RuntimeError(f"Cannot encode {name}.")
            path.write_bytes(encoded.tobytes())
        result["outputs"][name] = str(path.resolve())
    result["image"] = str((destination / "input.png").resolve())
    result["overlay_path"] = str((destination / "overlay.png").resolve())
    result["result_path"] = str((destination / "result.json").resolve())
    Path(result["result_path"]).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    return result


SUPPORTED_FRAME_MODELS = (
    'neu_retinanet', 'gc10_fasterrcnn_mobilenet', 'neu_resnet18',
    'severstal_resnet18', 'kolektor_unet', 'severstal_unet',
    'mvtec_carpet_patch_memory', 'mvtec_tile_patch_memory',
)


def make_inspector(checkpoint, model_key):
    if model_key not in SUPPORTED_FRAME_MODELS:
        raise ValueError(f'Unsupported frame profile: {model_key}')
    return LiveNEU(checkpoint) if model_key == 'neu_retinanet' else ProfileInspector(checkpoint, model_key)


def prepare_strip(frame):
    """Aspect-preserving centre crop, then resize to the Severstal model strip."""
    h, w = frame.shape[:2]
    if w / h >= 1600 / 256:
        ch, cw = h, max(1, round(h * 1600 / 256))
    else:
        cw, ch = w, max(1, round(w * 256 / 1600))
    x, y = (w-cw)//2, (h-ch)//2
    strip = cv2.resize(frame[y:y+ch, x:x+cw], (1600, 256), interpolation=cv2.INTER_AREA)
    return strip, dict(original_height_width=[h, w], crop_xyxy=[x,y,x+cw,y+ch],
                       output_height_width=[256,1600], method='centre crop then INTER_AREA resize',
                       scope='Only the centre strip is inspected. Camera/video resizing is outside the validated native-image protocol.')


class ProfileInspector:
    """One checkpoint/model per session, with task-specific frame inference."""
    def __init__(self, checkpoint_path, model_key):
        self.model_key = model_key
        self.checkpoint_path = Path(checkpoint_path)
        self.digest = hashlib.sha256(self.checkpoint_path.read_bytes()).hexdigest()
        cp = torch.load(self.checkpoint_path, map_location='cpu', weights_only=True)
        self.settings = s = cp['settings']
        self.epoch = cp.get('epoch')
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.threshold = float(s.get('threshold', .5))
        self.session_id = uuid4().hex
        self.frames = 0
        self.measurements = ProcessingMeasurements(window=100)
        self.tracker = DetectionTracker()
        self.memory = None
        if model_key == 'neu_resnet18':
            from models.classifier import DefectClassifier
            from torchvision import transforms
            if s['class_order'] != list(NEU_CLASSES):
                raise ValueError('Unexpected NEU classifier class order.')
            self.model = DefectClassifier(pretrained=False)
            self.threshold = float(s['prediction_threshold'])
            self.transform = transforms.Compose([transforms.ToPILImage(),
                transforms.Resize((int(s['image_size']), int(s['image_size']))), transforms.ToTensor(),
                transforms.Normalize(mean=s['normalization_mean'], std=s['normalization_std'])])
            self.kind, self.dataset = 'classification', 'NEU-DET'
        elif model_key == 'severstal_resnet18':
            from models.classifier import SeverstalClassifier
            if s['dataset'] != 'Severstal' or s['model'] != 'resnet18' or s['class_order'] != [1,2,3,4]:
                raise ValueError('Unexpected Severstal classifier settings.')
            self.model = SeverstalClassifier(pretrained=False)
            self.kind, self.dataset = 'classification', 'Severstal'
        elif model_key in ('kolektor_unet', 'severstal_unet'):
            from models.unet import SmallUNet
            self.dataset = 'Severstal' if model_key == 'severstal_unet' else 'KolektorSDD2'
            if s['dataset'] != self.dataset or s['model'] != 'SmallUNet':
                raise ValueError('Unexpected segmentation settings.')
            if model_key == 'severstal_unet':
                if self.digest != '921e8524813bc7ca3f29d19ce34015a4c18f956f15b85ae109e5f14297b1931f':
                    raise ValueError('Severstal segmentation checkpoint differs from the evaluated model.')
                if (s['height'], s['width'], s['out_channels'], s['class_order']) != (256,1600,4,[1,2,3,4]):
                    raise ValueError('Unexpected segmentation dimensions or class order.')
            self.model = SmallUNet(out_channels=4 if model_key == 'severstal_unet' else 1)
            self.kind = 'segmentation'
        elif model_key == 'gc10_fasterrcnn_mobilenet':
            from models.detectors import build_gc10_detector, GC10_CLASSES
            if s['dataset'] != 'GC10-DET' or s['class_names'] != list(GC10_CLASSES) or s['class_order'] != list(range(1,11)):
                raise ValueError('Unexpected GC10 class order.')
            self.classes = GC10_CLASSES
            self.model = build_gc10_detector(pretrained=True)
            self.model.transform.min_size = tuple(s['min_size'])
            self.model.transform.max_size = s['max_size']
            self.model.transform.image_mean = s['normalization_mean']
            self.model.transform.image_std = s['normalization_std']
            self.model.roi_heads.score_thresh = s['evaluation_score_threshold']
            self.model.roi_heads.nms_thresh = s['nms_threshold']
            self.model.roi_heads.detections_per_img = s['max_detections_per_image']
            self.threshold = .5
            self.kind, self.dataset = 'detection', 'GC10-DET'
        else:
            from models.patch_memory import PatchFeatureExtractor
            self.category = 'carpet' if model_key == 'mvtec_carpet_patch_memory' else 'tile'
            hashes = {'carpet':'c971474c76af220bbebc46e65f33348b0d230cb967cd0801389cdedf1981adf1',
                      'tile':'faa6c6f88deb0bf549885f0dedda9c9c79db9ad9496b2701db93ae4d2f4765b4'}
            if self.digest != hashes[self.category] or s['category'] != self.category or s['model'] != 'ResNet18PatchMemory' or s['decision_rule'] != 'score > image_threshold' or s['image_size'] != 256:
                raise ValueError('Unexpected anomaly checkpoint/settings.')
            self.model = PatchFeatureExtractor(pretrained=False)
            self.memory = cp['memory_bank'].to(self.device)
            self.threshold = float(cp['image_threshold'])
            self.kind, self.dataset = 'anomaly', 'MVTec AD'
        if not np.isfinite(self.threshold) or self.threshold <= 0:
            raise ValueError('Invalid prediction threshold.')
        state = cp['extractor_state_dict'] if self.kind == 'anomaly' else cp['model_state_dict']
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()

    def metrics(self):
        return self.measurements.summary()

    def inspect(self, frame, sequence, camera_index, *, tracking_timestamp=None):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Expected uint8 BGR input.')
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        adaptation = None
        if self.model_key == 'severstal_unet':
            frame, adaptation = prepare_strip(frame)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = frame.shape[:2]
        quality = assess_frame_quality(frame)
        overlay = frame.copy()
        artifacts = {}
        s = self.settings
        result = dict(dataset=self.dataset, inspection_kind=self.kind, model_key=self.model_key,
                      model=s.get('model',self.model_key), task=self.kind, threshold=self.threshold,
                      checkpoint=str(self.checkpoint_path.resolve()), checkpoint_sha256=self.digest,
                      checkpoint_epoch=self.epoch, manifest_sha256=s.get('manifest_sha256'),
                      image_height=h, image_width=w, frame_quality=quality,
                      scope_note='Experimental surface-specific prediction. Camera/video accuracy is unvalidated. Scores are not calibrated probabilities; an empty prediction does not establish a defect-free surface.',
                      annotations_loaded=False, accuracy_calculated=False)
        if adaptation:
            result['input_adaptation'] = adaptation
        old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
               torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
        try:
            torch.backends.cuda.matmul.allow_tf32 = s.get('tf32', old[0])
            torch.backends.cudnn.allow_tf32 = s.get('tf32', old[1])
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            with torch.inference_mode():
                if self.model_key == 'neu_resnet18':
                    tensor = self.transform(rgb).unsqueeze(0)
                elif self.model_key == 'severstal_resnet18':
                    resized = cv2.resize(rgb, (s['image_width'],s['image_height']), interpolation=cv2.INTER_AREA)
                    normalized = (resized.astype(np.float32)/255 - np.asarray(s['normalization_mean'],np.float32)) / np.asarray(s['normalization_std'],np.float32)
                    tensor = torch.from_numpy(np.ascontiguousarray(normalized.transpose(2,0,1))).unsqueeze(0)
                else:
                    resized = rgb
                    if self.kind == 'anomaly':
                        resized = cv2.resize(rgb,(256,256),interpolation=cv2.INTER_AREA)
                    elif self.model_key == 'kolektor_unet':
                        resized = cv2.resize(rgb,(s['width'],s['height']),interpolation=cv2.INTER_LINEAR)
                    tensor = torch.from_numpy(np.ascontiguousarray(resized.transpose(2,0,1))).float().div(255).unsqueeze(0)
                tensor = tensor.to(self.device)
                if self.kind == 'anomaly':
                    from models.patch_memory import score_patch_features
                    maps, values = score_patch_features(self.model(tensor), self.memory)
                    score, native = float(values[0].item()), maps[0].cpu().numpy()
                    if not np.isfinite(score) or not np.isfinite(native).all():
                        raise RuntimeError('Non-finite anomaly output.')
                    intensity = np.round(np.clip(cv2.resize(native,(w,h),interpolation=cv2.INTER_LINEAR)/(2*self.threshold),0,1)*255).astype(np.uint8)
                    heatmap = cv2.applyColorMap(intensity,cv2.COLORMAP_INFERNO)
                    overlay = cv2.addWeighted(frame,.6,heatmap,.4,0)
                    artifacts.update(heatmap=heatmap,native_anomaly_map=native)
                    flag = score > self.threshold
                    result.update(category=self.category, anomaly_score=score,is_anomaly=flag,
                        status='Anomaly flagged' if flag else 'No anomaly flagged',
                        decision_rule='score > threshold',predicted_labels=['anomaly'] if flag else [],
                        heatmap_scale={'minimum':0.,'maximum':2*self.threshold,'clipped':True},
                        pixel_threshold_calibrated=False)
                elif self.kind == 'detection':
                    pred = self.model([tensor[0]])[0]
                    boxes,scores,labels = pred['boxes'].cpu(),pred['scores'].cpu(),pred['labels'].cpu()
                    if not torch.isfinite(boxes).all() or not torch.isfinite(scores).all() or not ((labels>=1)&(labels<=10)).all():
                        raise RuntimeError('Invalid GC10 predictions.')
                    detections=[]
                    for box,score,label in zip(boxes.tolist(),scores.tolist(),labels.tolist()):
                        if score < self.threshold: continue
                        x1,y1,x2,y2=box
                        if not (0<=x1<x2<=w and 0<=y1<y2<=h): raise RuntimeError('Invalid box coordinates.')
                        detections.append(dict(class_id=label,class_name=self.classes[label-1],score=score,box_xyxy=box))
                    detections=self.tracker.update(detections,time.monotonic() if tracking_timestamp is None else tracking_timestamp,frame.shape)
                    for d in detections:
                        x1,y1,x2,y2=map(int,d['box_xyxy'])
                        cv2.rectangle(overlay,(x1,y1),(min(w-1,x2),min(h-1,y2)),(0,200,0),2)
                        label=f"ID {d['track_id']} {d['class_name']} {d['score']:.2f}"
                        cv2.putText(overlay,label,(max(0,min(x1,w-200)),max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,200,0),1,cv2.LINE_AA)
                    result.update(detections=detections,detection_count=len(detections),
                        predicted_labels=sorted({d['class_id'] for d in detections}),
                        tracking={**self.tracker.description(),'session_id':self.session_id})
                else:
                    logits=self.model(tensor)
                    if not torch.isfinite(logits).all(): raise RuntimeError('Non-finite model output.')
                    scores=logits.sigmoid()[0].cpu().numpy()
                    if self.kind=='classification':
                        classes=s['class_order']
                        if scores.shape != (len(classes),): raise RuntimeError('Invalid classification dimensions.')
                        selected=[c for c,v in zip(classes,scores) if v>=self.threshold]
                        if self.model_key=='neu_resnet18':
                            result['scores']=[{'class':c,'score':float(v),'above_threshold':bool(v>=self.threshold)} for c,v in zip(classes,scores)]
                        else:
                            result['scores']={str(c):float(v) for c,v in zip(classes,scores)}
                        result.update(class_order=classes,predicted_labels=selected)
                    else:
                        channels=4 if self.model_key=='severstal_unet' else 1
                        if scores.shape!=(channels,s['height'],s['width']): raise RuntimeError('Invalid segmentation dimensions.')
                        masks=scores>=self.threshold
                        if channels==1:
                            mask=masks[0];display=cv2.resize(mask.astype(np.uint8),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
                            overlay[display]=(.55*frame[display]+.45*np.array([0,0,255])).astype(np.uint8)
                            artifacts.update(model_resolution_mask=mask.astype(np.uint8)*255,original_size_mask=display.astype(np.uint8)*255)
                            result.update(has_predicted_pixels=bool(mask.any()),predicted_pixels_at_model_resolution=int(mask.sum()),
                                predicted_image_fraction_at_model_resolution=float(mask.mean()),predicted_labels=['surface_defect'] if mask.any() else [],
                                model_height_width=[s['height'],s['width']],original_height_width=[h,w])
                        else:
                            colours=np.array([[230,55,55],[40,180,80],[45,115,230],[245,185,35]],np.float32)
                            count=masks.sum(0);union=masks.any(0)
                            colour_map=np.einsum('chw,cd->hwd',masks.astype(np.float32),colours)/np.maximum(count[...,None],1)
                            overlay_rgb=rgb.copy();overlay_rgb[union]=np.round(.55*rgb[union]+.45*colour_map[union]).astype(np.uint8)
                            overlay=cv2.cvtColor(overlay_rgb,cv2.COLOR_RGB2BGR)
                            per_class=[dict(class_id=i+1,predicted_pixels=int(m.sum()),predicted_image_fraction=float(m.mean()),colour_rgb=colours[i].astype(int).tolist()) for i,m in enumerate(masks)]
                            artifacts['union_mask']=union.astype(np.uint8)*255
                            artifacts.update({f'class_{i+1}_mask':m.astype(np.uint8)*255 for i,m in enumerate(masks)})
                            artifacts['arrays']={'scores':scores,'masks':masks,'class_order':np.array([1,2,3,4])}
                            result.update(class_order=[1,2,3,4],per_class=per_class,predicted_union_pixels=int(union.sum()),
                                predicted_union_image_fraction=float(union.mean()),overlap_pixels=int((count>1).sum()),
                                predicted_labels=[r['class_id'] for r in per_class if r['predicted_pixels']])
        finally:
            (torch.backends.cuda.matmul.allow_tf32,torch.backends.cudnn.allow_tf32,
             torch.backends.cudnn.benchmark,torch.backends.cudnn.deterministic)=old
        elapsed=time.perf_counter()-start
        self.frames+=1
        self.measurements.record(elapsed,time.perf_counter(),warmup=self.frames==1)
        result['created_at_utc']=datetime.now(timezone.utc).isoformat()
        result['inspection_event']=dict(event_id=f'{self.session_id}_{self.frames}',session_id=self.session_id,
            source='camera',mode='live_camera',frame_sequence=self.frames,camera_sequence=sequence,camera_index=camera_index,
            completed_at_utc=result['created_at_utc'],analysis_seconds=elapsed,warmup_frame=self.frames==1,
            recent_performance=self.metrics(),timing_scope='Input adaptation, quality checks, preprocessing, inference, CPU transfer, postprocessing and overlay drawing; excludes model loading, camera capture, saving and browser display.')
        return dict(frame=frame,overlay=overlay,result=result,artifacts=artifacts)
