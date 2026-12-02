from pathlib import Path
import queue

import numpy as np
import sounddevice as sd

from openwakeword.model import Model
from bira_orchestration.manager import BiraManager
from bira_orchestration.enums import StateCode


class WWDetector:
    FREQUENCY = 16000
    CHUNK_SIZE = 1280

    def __init__(
        self,
        model_path,
        threshold: float = 0.45,
    ):
        self.model_path = model_path
        self.threshold = threshold
        self.model = None
        self.model_name = None

    def configure_model(self, vad=0.0):
        if not Path(self.model_path).is_file():
            raise FileNotFoundError(f"Wake-word model not found: {self.model_path}")
        
        self.model = Model(
            wakeword_models=[str(self.model_path)],
            inference_framework="onnx",
            vad_threshold=vad,
        )
        self.model_name = list(self.model.models.keys())[0]

    def train_model(self):
        raise NotImplementedError(
            "Entraîner avec le notebook Colab, puis copier hey_bira.onnx dans le dossier models/"
        )
    def reset_model(self):
        if self.model is not None:
            self.model.reset()

    def evaluate_chunk(self, chunk: np.int16) -> float:
        if self.model is None:
            self.configure_model()

        score = self.model.predict(chunk)[self.model_name]
        return float(score)


class WWListener:
    def __init__(
        self,
        detector: WWDetector,
        bira_manager: BiraManager = None,
        rms_threshold: float = 0.01,
    ):
        self.detector = detector
        self.bira_manager = bira_manager
        self.rms_threshold = rms_threshold

    def run(self) -> None:
        """
        Capture microphone audio in 1280-sample chunks and evaluate
        the wake word in real time.
        """
        self.detector.configure_model()
        self.detector.reset_model()

        audio_queue: queue.Queue[np.ndarray] = queue.Queue()

        def audio_callback(indata, frames, time_info, status):
            if status:
                print(f"[Audio warning] {status}", flush=True)
            audio_queue.put(indata[:, 0].copy())

        try:
            with sd.InputStream(
                samplerate=self.detector.FREQUENCY,
                channels=1,
                dtype="int16",
                blocksize=self.detector.CHUNK_SIZE,
                callback=audio_callback,
            ):
                print("[Wake Word Detection] Listening for wake word...")
                while True:
                    try:
                        chunk = audio_queue.get(timeout=0.2)
                    except queue.Empty:
                        continue

                    score = self.detector.evaluate_chunk(chunk)
                    if score >= self.detector.threshold:
                        if self.bira_manager is not None:
                            self.bira_manager.set_state(StateCode.LISTENING)    
                        print(f"[Detection] Wake word detected with a score of {score:.3f}")
                        break

        except KeyboardInterrupt:
            print("\nStopping detection early.")
            raise


if __name__ == "__main__":
    model_path = Path(__file__).resolve().parent.parent / "models" / "hey_bira.onnx"
    detector = WWDetector(model_path=model_path, threshold=0.45)
    assistant = WWListener(detector)
    assistant.run()
