"""Inspection PDF export from existing predictions; no model execution or history writes."""
import hashlib
import io
import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

REPORT_VERSION = '1.0'


def build_inspection_pdf(result, profile=None, *, frame=None, overlay=None, elapsed_seconds=None):
    """Return PDF bytes. Optional arrays are uint8 BGR frozen-frame snapshots."""
    from PIL import Image as PILImage
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, KeepTogether
    from guidance.decisions import build_guidance

    profile = asdict(profile) if is_dataclass(profile) else (profile or result.get('product_profile') or {})
    guide = build_guidance(result, profile.get('model_key'))
    event = result.get('inspection_event') or {}
    kind = guide['inspection_kind']
    styles = {
        'title': ParagraphStyle('title', fontName='Helvetica-Bold', fontSize=23, leading=27, textColor=colors.HexColor('#18242a'), spaceAfter=8),
        'heading': ParagraphStyle('heading', fontName='Helvetica-Bold', fontSize=12, leading=16, spaceBefore=15, spaceAfter=7, keepWithNext=True),
        'body': ParagraphStyle('body', fontName='Helvetica', fontSize=9, leading=13, spaceAfter=6, splitLongWords=True),
        'small': ParagraphStyle('small', fontName='Helvetica', fontSize=8, leading=11, spaceAfter=5, textColor=colors.HexColor('#53616a'), splitLongWords=True),
        'cell': ParagraphStyle('cell', fontName='Helvetica', fontSize=8, leading=11, splitLongWords=True),
    }
    def text(value):
        return str(value).replace('\u2014', '-').replace('\u2013', '-').replace('\u2265', '>=').replace('\u00b7', '|').replace('\u2019', "'")
    def para(value, style='body'):
        return Paragraph(escape(text(value)).replace('\n', '<br/>'), styles[style])
    story = []
    def heading(value):
        story.append(para(value, 'heading'))
    def table(rows, widths, header=True):
        data = [[para(c, 'cell') for c in row] for row in rows]
        obj = Table(data, colWidths=widths, repeatRows=1 if header else 0, hAlign='LEFT')
        commands = [('VALIGN',(0,0),(-1,-1),'TOP'), ('LEFTPADDING',(0,0),(-1,-1),7),
                    ('RIGHTPADDING',(0,0),(-1,-1),7), ('TOPPADDING',(0,0),(-1,-1),6),
                    ('BOTTOMPADDING',(0,0),(-1,-1),6), ('LINEBELOW',(0,0),(-1,-1),.3,colors.HexColor('#dce3e6'))]
        if header:
            commands.append(('BACKGROUND',(0,0),(-1,0),colors.HexColor('#edf2f4')))
        obj.setStyle(TableStyle(commands))
        story.append(obj)
    width = A4[0] - 88
    story.append(para('SURFACE INSPECTION', 'title'))
    story.append(para(profile.get('display_name') or f"{guide['dataset']} - {kind}", 'heading'))
    story.append(para('Model-assisted review | Not a product acceptance certificate', 'small'))
    generated = datetime.now(timezone.utc).isoformat(timespec='seconds')
    completed = event.get('completed_at_utc') or result.get('inspection_completed_at_utc') or result.get('created_at_utc') or 'Not recorded'
    identity = event.get('event_id') or 'Not recorded'
    seconds = event.get('analysis_seconds', elapsed_seconds)
    metadata = [
        ['Inspection ID', identity], ['Inspection time (UTC)', completed],
        ['Report generated (UTC)', generated],
        ['Source', event.get('mode') or event.get('source') or 'Not recorded'],
        ['Input filename', result.get('original_filename') or result.get('image_filename') or 'Not recorded'],
        ['Task', kind or 'Not recorded'], ['Decision threshold', result.get('threshold', 'Not recorded')],
    ]
    if seconds is not None:
        metadata.append(['Analysis time', f'{float(seconds):.3f} s'])
    if result.get('video'):
        v = result['video']
        metadata.append(['Video sample', f"Frame {v.get('frame_index', '?')} at {v.get('timestamp_seconds', '?')} s; selected sample only"])
    table(metadata, [130, width-130], header=False)
    heading('Prediction summary')
    story.append(para(guide['status']))
    story.append(para(guide['localization'], 'small'))
    if kind == 'classification':
        scores = result.get('scores', [])
        if isinstance(scores, dict):
            scores = [{'class': k, 'score': v} for k,v in scores.items()]
        labels = {str(x) for x in result.get('predicted_labels', [])}
        rows = [['Label', 'Model score', 'Selected']]
        for entry in scores:
            label = str(entry.get('class', entry.get('class_id', '?')))
            rows.append([('Class '+label) if label.isdigit() else label.replace('_',' '),
                         f"{float(entry['score']):.4f}", 'Yes' if label in labels else 'No'])
        if len(rows)>1:
            table(rows,[width*.52,width*.24,width*.24])
    elif kind == 'detection':
        detections = result.get('detections', [])
        story.append(para(f'Detected regions above display threshold: {len(detections)}'))
        if detections:
            rows = [['Label', 'Score', 'Box xyxy (pixels)', 'Track']]
            for d in detections:
                box = ', '.join(f'{float(x):.1f}' for x in d.get('box_xyxy', []))
                track = f"{d['track_id']} / {d.get('track_status', '')}" if 'track_id' in d else '-'
                rows.append([d.get('class_name', str(d.get('class_id', '?'))).replace('_',' '),f"{float(d['score']):.4f}",box,track])
            table(rows,[width*.26,width*.13,width*.40,width*.21])
        story.append(para('Track persistence does not confirm a defect or count unique physical products.', 'small'))
    elif kind == 'anomaly':
        table([['Anomaly score', f"{float(result.get('anomaly_score', 0)):.5f}"],
               ['Anomaly flagged', 'Yes' if result.get('is_anomaly') else 'No']], [130,width-130],False)
        story.append(para('Higher scores indicate greater difference from normal training patches; scores are not probabilities.', 'small'))
    elif kind == 'segmentation':
        coverage = result.get('predicted_union_image_fraction', result.get('predicted_image_fraction_at_model_resolution'))
        if coverage is not None:
            story.append(para(f'Predicted image coverage: {float(coverage):.2%}'))
        if result.get('per_class'):
            rows=[['Class','Predicted pixels','Image coverage']]
            for r in result['per_class']:
                rows.append([f"Class {r['class_id']}",r['predicted_pixels'],f"{float(r['predicted_image_fraction']):.2%}"])
            table(rows,[width*.25,width*.35,width*.40])
        story.append(para('Coverage is an image-space measurement at the model/output resolution. It is not damage depth, physical area or severity.', 'small'))

    heading('Visual evidence')
    original_path = event.get('input_path') or result.get('image') or result.get('image_path')
    overlay_path = result.get('overlay_path') or result.get('outputs', {}).get('overlay')
    image_specs = [('Input image', frame, original_path),
                   ('Anomaly heatmap overlay - relative feature distance' if kind=='anomaly' else 'Prediction overlay', overlay, overlay_path)]
    for label, array, path in image_specs:
        if array is None and not path:
            if label == 'Input image':
                story.append(para('Input image was not retained with this result.', 'small'))
            continue
        try:
            if array is not None:
                import numpy as np
                if array.dtype != np.uint8 or array.ndim != 3 or array.shape[2] != 3:
                    raise ValueError('Expected uint8 BGR image')
                image = PILImage.fromarray(array[..., ::-1].copy())
            else:
                raw = Path(path).read_bytes()
                expected = event.get('input_sha256') or result.get('image_sha256')
                if label == 'Input image' and expected and hashlib.sha256(raw).hexdigest() != expected:
                    raise ValueError('Input image checksum differs from the saved inspection')
                with PILImage.open(io.BytesIO(raw)) as source:
                    image = source.convert('RGB')
            image.thumbnail((1600, 1600))
            buffer=io.BytesIO();image.save(buffer,format='PNG');buffer.seek(0)
            scale=min(width/image.width,200/image.height)
            graphic=Image(buffer,width=image.width*scale,height=image.height*scale)
            graphic.hAlign='LEFT'
            story.append(KeepTogether([para(label,'small'),graphic,Spacer(1,9)]))
        except Exception as error:
            story.append(para(f'{label} unavailable: {error}', 'small'))
    if result.get('input_adaptation'):
        story.append(para('Camera input adaptation: '+json.dumps(result['input_adaptation'],ensure_ascii=True), 'small'))
    heading('Capture quality')
    quality=result.get('frame_quality') or {}
    if quality:
        warnings=quality.get('warnings') or []
        if warnings:
            for warning in warnings:
                story.append(para('- '+str(warning.get('message',warning) if isinstance(warning,dict) else warning)))
        else:
            story.append(para('No heuristic capture warning was recorded. This does not verify capture suitability.'))
        story.append(para('Capture checks are advisory and their thresholds are not calibrated acceptance criteria.', 'small'))
    else:
        story.append(para('Capture-quality measurements were not recorded for this inspection.'))
    heading('Explanation and suggested checks')
    story.append(para(guide['scope'], 'small'))
    for card in guide['cards']:
        heading(card['title'])
        for label, field in [('Interpretation','meaning'),('Possible explanations to verify','possibilities'),
                             ('Inspect or review','checks'),('Suggested follow-up','action')]:
            story.append(para(label+': '+card[field]))
    story.append(para(guide['next_step']))
    heading('Limitations and disposition')
    story.append(para(guide['decision']))
    story.append(para('Model scores are not calibrated probabilities. A negative result does not establish a defect-free product. This report contains one inspection, not a test-set accuracy measurement.'))
    if result.get('scope_note') or result.get('note'):
        story.append(para(result.get('scope_note') or result['note']))
    if event.get('timing_scope'):
        story.append(para('Timing scope: '+event['timing_scope'],'small'))
    heading('Traceability')
    table([['Model',result.get('model_key') or profile.get('model_key') or result.get('model','Not recorded')],
           ['Checkpoint epoch',result.get('checkpoint_epoch','Not recorded')],
           ['Checkpoint SHA256',result.get('checkpoint_sha256','Not recorded')],
           ['Input SHA256',event.get('input_sha256') or result.get('image_sha256','Not recorded')],
           ['Guide / report version', f"{guide['guidance_version']} / {REPORT_VERSION}"]], [130,width-130],False)
    if guide.get('source'):
        title,url=guide['source'];story.append(para(title+': '+url,'small'))
    story.append(para(guide['source_scope'],'small'))
    story.append(para('Guidance reflects the version used at report generation; the stored prediction is unchanged.','small'))
    output=io.BytesIO()
    def footer(canvas, document):
        canvas.saveState();canvas.setStrokeColor(colors.HexColor('#dce3e6'))
        canvas.line(44,38,A4[0]-44,38);canvas.setFont('Helvetica',8)
        canvas.setFillColor(colors.HexColor('#53616a'))
        canvas.drawString(44,25,'SURFACE / Model-assisted inspection')
        canvas.drawRightString(A4[0]-44,25,f'Page {document.page}')
        canvas.restoreState()
    doc=SimpleDocTemplate(output,pagesize=A4,rightMargin=44,leftMargin=44,topMargin=40,bottomMargin=52,
                          title='Surface inspection report',author='Surface Inspection Studio')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    return output.getvalue()


def show_pdf_download(result, profile=None, *, key, frame=None, overlay=None, elapsed_seconds=None):
    """Generate on explicit click, retain one current PDF per UI location."""
    import streamlit as st
    profile_data = asdict(profile) if is_dataclass(profile) else (profile or {})
    signature = hashlib.sha256(json.dumps(
        {'result':result,'profile':profile_data,'elapsed':elapsed_seconds,'report_version':REPORT_VERSION},
        sort_keys=True,default=str).encode()).hexdigest()
    cache_key=f'inspection_pdf_{key}'
    cached=st.session_state.get(cache_key)
    if cached and cached['signature'] != signature:
        st.session_state.pop(cache_key,None);cached=None
    if st.button('PREPARE INSPECTION PDF',key=f'{key}_prepare_pdf'):
        try:
            with st.spinner('Preparing inspection report...'):
                data=build_inspection_pdf(result,profile_data,frame=frame,overlay=overlay,elapsed_seconds=elapsed_seconds)
            cached={'signature':signature,'data':data}
            st.session_state[cache_key]=cached
        except ModuleNotFoundError as error:
            if error.name and error.name.startswith('reportlab'):
                st.error('PDF export needs ReportLab. Run: python -m pip install reportlab')
            else:
                st.error(f'PDF export dependency unavailable: {error}')
        except Exception as error:
            st.error(f'PDF export failed: {error}')
    if cached:
        st.download_button('DOWNLOAD INSPECTION PDF',data=cached['data'],
                           file_name=f'inspection_{signature[:12]}.pdf',mime='application/pdf',key=f'{key}_download_pdf')
