"""Plain arrays only. No CARLA imports, controls, fitting or user memory."""
from pathlib import Path
import numpy as np
from drivedna_offline.simulation.common import read_json, file_digest, digest
from drivedna_offline.prediction.models import RidgeModel, predictions


class Predictor:
    def __init__(self, contract_path):
        self.contract = read_json(contract_path)
        c = self.contract
        if c['contract_hash'] != digest({k: v for k, v in c.items() if k != 'contract_hash'}):
            raise ValueError('Contract checksum mismatch')
        if c['input_shape'] != [101] or c['history_points'] != 51 or c['output_shape'] != [30]:
            raise ValueError('Unsupported model schema')
        for name, artifact in c['artifacts'].items():
            if file_digest(artifact['path']) != artifact['sha256']:
                raise ValueError('Frozen artifact checksum mismatch: ' + name)
        self.model = RidgeModel.load(c['artifacts']['model']['path'])
        self.task = c['task']
        if self.model.feature_order != c['feature_order']:
            raise ValueError('Feature order mismatch')
        for arr in (self.model.mean, self.model.scale, self.model.coefficients, self.model.intercept):
            if not np.isfinite(arr).all():
                raise ValueError('Nonfinite model parameters')
        if self.model.mean.shape != (101,) or self.model.scale.shape != (101,) or (self.model.scale <= 0).any() or self.model.coefficients.shape != (101,30) or self.model.intercept.shape != (30,):
            raise ValueError('Invalid model parameter shapes/scales')

    def predict(self, features):
        x = np.asarray(features, dtype=np.float64)
        if x.shape != (101,) or not np.isfinite(x).all():
            raise ValueError('Invalid input shape or nonfinite signal')
        if np.min(x[:51]) < 0 or np.max(x[:51]) > 90:
            raise ValueError('Speed outside supported forward SI domain')
        output = predictions(x[None,:], self.model, self.task)
        if any(v.shape != (1,30) or not np.isfinite(v).all() for v in output.values()):
            raise ValueError('Invalid forecast output')
        coverage = self.contract['training_feature_range']
        return {'status': 'success', 'predictions': {k:v[0].tolist() for k,v in output.items()},
                'outside_train_range_features': int(np.count_nonzero((x < coverage['minimum']) | (x > coverage['maximum']))),
                'max_abs_training_z': float(np.max(np.abs((x-self.model.mean)/self.model.scale)))}
