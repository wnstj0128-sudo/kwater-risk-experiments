from __future__ import annotations

import numpy as np

from visual_features import pooled_image_features


RISK_NAMES = {
    'fall_height': '높이차 추락',
    'slip_trip': '걸림·미끄러짐',
    'caught_in_machine': '기계·설비 끼임',
    'struck_by_lifting': '낙하·비래·인양물 맞음',
    'electrical_energy': '감전',
    'fire_explosion': '화재·폭발',
    'chemical_exposure': '유해물질 노출',
    'other': '기타 위험',
}


class VisualRiskHead:
    def __init__(self, weights_path):
        with np.load(weights_path, allow_pickle=False) as data:
            self.labels = tuple(data['labels'].tolist())
            self.mean = data['mean']
            self.scale = data['scale']
            self.weights = data['weights']
            self.biases = data['biases']
            self.thresholds = data['thresholds']
            self.high = data['high']
            self.low_scene_confidence = float(data['veto'])

    def predict_scores(self, features):
        centered = (features - self.mean) / self.scale
        norm = np.maximum(np.linalg.norm(centered, axis=1, keepdims=True), 1e-6)
        return (centered / norm) @ self.weights.T + self.biases

    def evidence_prompts(self, visual, image_processor, images):
        features = pooled_image_features(visual, image_processor, images).cpu().numpy()
        return [self.evidence_prompt(score) for score in self.predict_scores(features)]

    def evidence_prompt(self, score):
        margins = score[:-1] - self.thresholds
        indices = np.argsort(-margins, kind='stable')
        names = [RISK_NAMES[self.labels[index]] for index in indices
                 if self.labels[index] != 'other' and score[index] > self.high[index]][:3]
        if names:
            candidates = ', '.join(names)
            return (f'\n보조 분류기의 확인 후보는 {candidates}입니다. 사진 속 위치와 위험 상태를 직접 확인하세요. '
                    '사진에서 근거가 확인되는 위험만 기록하고, 나열된 후보 외에도 보이는 위험을 독립적으로 확인하세요.')
        if score[-1] <= self.low_scene_confidence:
            return ('\n위험으로 판단할 때는 사진에서 보이는 물체와 실제 위험 상태가 모두 있는지 확인하세요. '
                    '보이는 근거로 판단할 수 없으면 관측 위험 없음으로 기록하세요.')
        return ''
