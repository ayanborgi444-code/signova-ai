from typing import List, Dict, Any
from pydantic import BaseModel


class LandmarkPoint(BaseModel):
    x: float
    y: float
    z: float = 0.0


class HandDetection(BaseModel):
    handedness: str
    score: float = 1.0
    landmarks: List[LandmarkPoint]


class GestureCreateRequest(BaseModel):
    name: str
    category: str = "Custom"
    description: str = ""
    isDynamic: bool = False


class GestureCollectRequest(BaseModel):
    gestureName: str
    category: str = "Custom"
    frames: List[List[HandDetection]]
    isDynamic: bool = False
    groupId: str | None = None
    thumbnailDataUrl: str | None = None


class TrainingStartRequest(BaseModel):
    algorithm: str = "random_forest"
    selectedClasses: List[str] = []
    datasetId: int | None = None
    valSplit: float = 0.15
    testSplit: float = 0.15
    nEstimators: int = 100
    maxDepth: int = 16
    epochs: int = 35
    learningRate: float = 0.001
    cParam: float = 1.0


class PredictRequest(BaseModel):
    frames: List[List[HandDetection]]
    threshold: float = 0.65
    source: str = "live"


class LocalDatasetRequest(BaseModel):
    folderPath: str
    name: str | None = None
    preprocessMedia: bool = True
    maxSamplesPerClass: int = 150
