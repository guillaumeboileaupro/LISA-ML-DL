# SPDX-License-Identifier: GPL-3.0-only
"""A bounded autoregressive neural histogram density for four SGWB parameters."""
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


class SGWBConditionalDensity:
    """Learn a discrete joint distribution followed by uniform intra-bin draws.

    Each two-hidden-layer categorical neural model estimates one parameter
    bin conditional on the observed spectrum and the preceding parameter bins.
    The piecewise-constant approximation is constrained to declared bounds.
    It is not a continuous normalizing flow or a calibrated posterior.
    """
    def __init__(self, lower, upper, seed: int, bins: int = 12):
        self.lower = np.asarray(lower,dtype=float)
        self.upper = np.asarray(upper,dtype=float)
        if self.lower.shape!=(4,) or self.upper.shape!=(4,):
            raise ValueError("four parameter bounds required")
        if not np.all(np.isfinite(self.lower)) or not np.all(np.isfinite(self.upper)) or not np.all(self.upper>self.lower):
            raise ValueError("bounds must be finite and ordered")
        if type(bins) is not int or bins<2:
            raise ValueError("at least two bins required")
        self.bins,self.seed = bins,seed

    def _design(self,x,previous):
        if previous.shape[1]==0:
            return x
        codes = np.eye(self.bins)[previous].reshape(len(x),-1)
        return np.concatenate([x,codes],axis=1)

    def fit(self, inputs, targets):
        x,y = np.asarray(inputs,dtype=float),np.asarray(targets,dtype=float)
        if x.ndim!=2 or len(x)<2 or y.shape!=(len(x),4):
            raise ValueError("matching feature matrix and four target columns required")
        if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
            raise ValueError("finite data required")
        if np.any(y<self.lower) or np.any(y>self.upper):
            raise ValueError("training targets outside declared bounds")
        codes = np.minimum(((y-self.lower)/(self.upper-self.lower)*self.bins).astype(int),
                           self.bins-1)
        self.models,self.converged = [],[]
        for j in range(4):
            if np.unique(codes[:,j]).size<2:
                raise ValueError("each target requires at least two occupied bins")
            model = make_pipeline(StandardScaler(),MLPClassifier(
                hidden_layer_sizes=(48,24),alpha=0.15,solver="adam",
                max_iter=300,random_state=self.seed+j))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always",ConvergenceWarning)
                model.fit(self._design(x,codes[:,:j]),codes[:,j])
            self.converged.append(not any(issubclass(w.category,ConvergenceWarning)
                                          for w in caught))
            for warning in caught:
                if not issubclass(warning.category,ConvergenceWarning):
                    warnings.warn(str(warning.message),warning.category,stacklevel=2)
            self.models.append(model)
        return self

    def draw(self, inputs, count: int, rng: np.random.Generator) -> np.ndarray:
        x = np.asarray(inputs,dtype=float)
        if x.ndim!=2 or not np.all(np.isfinite(x)) or type(count) is not int or count<1:
            raise ValueError("finite feature matrix and positive draw count required")
        repeated = np.repeat(x,count,axis=0)
        codes = np.empty((len(repeated),0),dtype=int)
        for model in self.models:
            probabilities = model.predict_proba(self._design(repeated,codes))
            cumulative = np.cumsum(probabilities,axis=1)
            cumulative[:,-1] = 1.0
            next_index = np.sum(rng.random((len(repeated),1))>=cumulative,axis=1)
            next_code = model.classes_[next_index]
            codes = np.column_stack((codes,next_code))
        draws = self.lower+(self.upper-self.lower)*(codes+rng.random(codes.shape))/self.bins
        return draws.reshape(len(x),count,4)
