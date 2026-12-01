"""Rule-based inspection guidance; no inference, history writes or network calls.

Dataset references establish label vocabulary only. Checks and follow-up actions
are project-authored review prompts, not manufacturer-approved repair procedures.
"""
VERSION = '1.0'
SOURCES = {
    'NEU-DET': ('NEU dataset: label vocabulary', 'https://faculty.neu.edu.cn/songkc/en/zdylm/263270/list/index.htm'),
    'GC10-DET': ('GC10-DET original paper: label vocabulary', 'https://doi.org/10.3390/s20061562'),
    'KolektorSDD2': ('KolektorSDD2 dataset', 'https://vicos.si/resources/kolektorsdd2/'),
    'MVTec AD': ('MVTec AD dataset', 'https://www.mvtec.com/research-teaching/datasets/mvtec-ad'),
}
NEU = ('crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale', 'scratches')
GC10 = ('punching_hole', 'welding_line', 'crescent_gap', 'water_spot', 'oil_spot',
        'silk_spot', 'inclusion', 'rolled_pit', 'crease', 'waist_folding')
# Appearance summaries help interpret labels; they do not verify material damage.
DETAILS = {
 'crazing': ('A fine, irregular crack-like pattern.', 'Crack-like features, scale texture or lighting effects.', 'Surface at higher magnification; compare adjacent areas.', 'Ask the quality team to distinguish cracking from surface texture before choosing further inspection.'),
 'inclusion': ('An inclusion-like spot or elongated feature.', 'An embedded feature, attached debris or a dark surface mark.', 'Feature boundary and depth using the approved inspection method; material and cleanliness records.', 'Confirm whether the feature is embedded before deciding whether cleaning or material review is appropriate.'),
 'patches': ('An irregular patch with different surface appearance.', 'Residue, finish variation or uneven illumination.', 'Same area under diffuse light; approved reference finish and cleanliness records.', 'If removable residue is confirmed, use the material-approved cleaning procedure and reinspect.'),
 'pitted_surface': ('A cluster of pit-like surface features.', 'Actual depressions, rough texture or lighting contrast.', 'Surface topography and dimensions against the product specification.', 'Have the quality team assess confirmed pits; image coverage cannot establish allowable depth.'),
 'rolled-in_scale': ('A scale-like irregular surface pattern.', 'Scale-like material, surface texture or other deposits.', 'Surface detail and, where applicable, descaling and rolling records.', 'Ask the process owner to investigate recurring patterns; select disposition using the product specification.'),
 'scratches': ('A narrow line or groove-like mark.', 'Contact marking, finish lines or reflections.', 'Mark direction; handling supports, guides and contact surfaces where applicable.', 'If contact damage is confirmed, inspect the handling path; obtain approval before surface rework.'),
 'punching_hole': ('A hole-like region.', 'An intended opening, an unintended opening or visual contrast.', 'Part drawing, opening position and dimensions; tooling records if punching was used.', 'Confirm whether the opening belongs in the design before deciding on disposition.'),
 'welding_line': ('A seam-like linear region.', 'A planned joint, joint irregularity or a similar surface line.', 'Drawing and joint location; welding records if this is a welded product.', 'Ask the responsible inspector to determine the appropriate joint inspection; appearance alone cannot establish joint strength.'),
 'crescent_gap': ('A crescent-shaped gap-like feature.', 'A real edge discontinuity, occlusion or background contrast.', 'Part boundary and dimensions against the drawing; edge-handling records.', 'Verify missing material before considering rework or rejection.'),
 'water_spot': ('A stain-like spot labelled water spot.', 'Drying residue, another stain or reflection.', 'Surface under consistent light; cleaning, rinsing and drying records if applicable.', 'Confirm residue before using an approved cleaning procedure; compare the surface before and after.'),
 'oil_spot': ('A stain-like spot labelled oil spot.', 'Lubricant residue, another deposit or reflection.', 'Surface residue and applicable lubrication, handling and cleaning records.', 'Identify the residue and material compatibility before selecting an approved cleaning procedure.'),
 'silk_spot': ('A streak-like surface pattern.', 'Finish variation, surface marking or lighting effects.', 'Pattern direction, reference finish and relevant process records.', 'Have the process owner classify the confirmed streak; the label alone does not establish its cause.'),
 'rolled_pit': ('A pit-like indentation pattern.', 'A real indentation, surface texture or imaging contrast.', 'Surface topography; rolls and contact surfaces if rolling was part of production.', 'Measure confirmed indentations against the specification and investigate repeat locations.'),
 'crease': ('A crease-like line or deformation.', 'A real fold, forming mark or reflection.', 'Part geometry and flatness; forming and handling records where applicable.', 'Confirm deformation and compare with dimensional tolerances before disposition.'),
 'waist_folding': ('A fold-like surface pattern.', 'Buckling, handling deformation or an apparent fold caused by lighting.', 'Part geometry and applicable strip-handling and tension records.', 'Ask the process owner to investigate confirmed folding; do not infer a machine adjustment from the image.'),
}


def build_guidance(result, model_key=None):
    """Return JSON-compatible guidance without changing the prediction."""
    key = model_key or result.get('model_key', '')
    dataset = result.get('dataset', '')
    if not dataset:
        dataset = ('NEU-DET' if key.startswith('neu_') else 'Severstal' if key.startswith('severstal_')
                   else 'KolektorSDD2' if key == 'kolektor_unet' else 'GC10-DET' if key.startswith('gc10_')
                   else 'MVTec AD' if key.startswith('mvtec_') else '')
    kind = result.get('inspection_kind') or result.get('task', '')
    if key.endswith('resnet18') or 'classification' in kind:
        kind = 'classification'
    elif 'detections' in result:
        kind = 'detection'
    elif 'is_anomaly' in result:
        kind = 'anomaly'
    elif 'segmentation' in kind or 'unet' in key:
        kind = 'segmentation'
    labels = result.get('predicted_labels', []) or []
    cards = []
    common_action = 'Keep the original image and part/batch reference. Confirm the finding against the approved product specification before selecting disposition.'
    if dataset in ('NEU-DET', 'GC10-DET'):
        vocabulary = NEU if dataset == 'NEU-DET' else GC10
        chosen = []
        if kind == 'detection':
            for detection in result.get('detections', []):
                name = detection.get('class_name')
                if not name:
                    try:
                        number = int(detection['class_id'])
                        name = vocabulary[number-1] if 1 <= number <= len(vocabulary) else None
                    except (KeyError, ValueError, TypeError):
                        name = None
                if name:
                    chosen.append(name)
        else:
            chosen = [str(label) for label in labels]
        for label in dict.fromkeys(chosen):
            info = DETAILS.get(label)
            if info:
                appearance, possibilities, checks, action = info
                cards.append(dict(title=label.replace('_', ' ').capitalize(), meaning=appearance,
                                  possibilities=possibilities, checks=checks, action=action))
            else:
                cards.append(dict(title=str(label), meaning='No reviewed explanation is available for this label.',
                                  possibilities='Undetermined.', checks='Confirm the label mapping and inspect the original image.', action=common_action))
    elif dataset == 'Severstal':
        ids = list(labels)
        if not ids and result.get('per_class'):
            ids = [r['class_id'] for r in result['per_class'] if r.get('predicted_pixels', 0) > 0]
        for value in dict.fromkeys(str(x) for x in ids):
            cards.append(dict(title=f'Class {value}', meaning='A predicted Severstal annotation class; no physical defect name is assigned in this project.',
                possibilities='A physical cause cannot be inferred from this numeric class.',
                checks='Compare the original image with the prediction and approved examples. For classification, inspect the whole image; for segmentation, examine the marked regions.',
                action='Have an inspector identify the physical defect before selecting a corrective procedure.'))
    elif dataset == 'KolektorSDD2':
        if result.get('has_predicted_pixels', False) or labels or result.get('predicted_image_fraction_at_model_resolution', 0) > 0:
            cards.append(dict(title='Predicted surface-defect region', meaning='The binary mask marks possible defect pixels without identifying a defect type.',
                possibilities='A surface imperfection, contamination or an imaging-related false positive.',
                checks='Inspect the original marked area, especially isolated pixels; confirm focus, lighting and the physical surface.',
                action='Classify the physical finding before choosing cleaning, further measurement or an approved rework process.'))
    elif dataset == 'MVTec AD':
        if result.get('is_anomaly', False):
            category = result.get('category', 'surface')
            checks = ('Inspect yarn continuity, visible debris and colour variation against a normal carpet sample.'
                      if category == 'carpet' else 'Inspect surface continuity, finish and visible deposits against a normal tile sample.'
                      if category == 'tile' else 'Compare the surface with an approved normal reference.')
            cards.append(dict(title=f'{category.title()} anomaly', meaning='The image score exceeds the fixed threshold for difference from normal training patches.',
                possibilities='A physical change, contamination, unfamiliar texture or different imaging conditions; the model does not identify which.',
                checks=checks+' Repeat capture under comparable lighting. The heatmap is a review cue, not a validated defect boundary.',
                action='Identify the actual condition first. Use a material-approved cleaning procedure only for confirmed removable contamination; refer persistent damage for product review.'))
    supported = dataset in ('NEU-DET', 'GC10-DET', 'Severstal', 'KolektorSDD2', 'MVTec AD')
    return {
        'guidance_version': VERSION, 'dataset': dataset, 'inspection_kind': kind,
        'status': 'Review predicted findings' if cards else 'No finding exceeded the model threshold' if supported else 'Guidance unavailable for this profile',
        'scope': 'Rule-based interpretation, not a new model prediction. Possible explanations are unconfirmed; checks are general review prompts, not approved repair instructions.',
        'localization': ('Classification does not locate the finding.' if kind == 'classification' else
                         'Boxes indicate candidate regions, not measured damage dimensions.' if kind == 'detection' else
                         'Pixel coverage and heatmaps do not measure depth or physical severity.'),
        'cards': cards,
        'next_step': common_action if cards else 'Review the original surface and capture quality. A below-threshold result does not establish a defect-free product.',
        'decision': 'Acceptance, repair or replacement requires the applicable product specification and an authorized reviewer. No automatic pass/fail disposition is assigned.',
        'source': SOURCES.get(dataset),
        'source_scope': 'Dataset sources document labels and task scope. The review prompts are project-authored and have not been validated as repair procedures.',
    }


def show_guidance(result, model_key=None):
    import streamlit as st
    guide = build_guidance(result, model_key)
    with st.expander('Defect explanation and suggested checks', expanded=False):
        st.caption(guide['scope'])
        st.write(f"**{guide['status']}**")
        st.caption(guide['localization'])
        for card in guide['cards']:
            st.write(f"**{card['title']}**")
            st.write(card['meaning'])
            st.write('**Possible explanations to verify:** ' + card['possibilities'])
            st.write('**Inspect or review:** ' + card['checks'])
            st.write('**Suggested follow-up:** ' + card['action'])
        st.write(guide['next_step'])
        st.caption(guide['decision'])
        if guide['source']:
            label, url = guide['source']
            st.markdown(f'[{label}]({url})')
        st.caption(guide['source_scope'])
        st.caption(f"Guidance version {VERSION}. Saved predictions are interpreted using this version; historical results are not rewritten.")
