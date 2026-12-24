"""Run the full Bangkok next-day PM2.5 pipeline, from raw data to saved and evaluated models.

    python run_pipeline.py                     # all steps, using the raw files in data/raw/
    python run_pipeline.py --download-weather  # also re-download the weather from Open-Meteo (internet needed)
    python run_pipeline.py --from train        # start at a later step (earlier outputs must exist)

Steps: collect -> preprocess -> features -> train -> evaluate -> (predict demo)
"""
import argparse
import json
import time

from pm25 import collect, config as C, evaluate, features, preprocess, train
from pm25.predict import Forecaster

STEPS = ["collect", "preprocess", "features", "train", "evaluate", "predict"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="start", choices=STEPS, default="collect", help="first step to run")
    ap.add_argument("--download-weather", action="store_true", help="re-download weather from the Open-Meteo API")
    a = ap.parse_args()
    t0 = time.time()
    todo = STEPS[STEPS.index(a.start):]
    if "collect" in todo:
        collect.run(download=a.download_weather)
    if "preprocess" in todo:
        preprocess.run()
    if "features" in todo:
        features.run()
    if "train" in todo:
        train.run()
    if "evaluate" in todo:
        evaluate.run()
    if "predict" in todo:
        print("STEP 6 - Inference demo (what a web app would call)")
        fc = Forecaster()
        for down in (False, True):
            print(json.dumps(fc.forecast("05T", "2023-02-10", sensor_down=down), indent=2, ensure_ascii=False))
    print(f"\nPipeline finished in {time.time() - t0:.0f}s. Models: {C.MODELS_DIR.name}/  Reports: {C.REPORTS_DIR.name}/")


if __name__ == "__main__":
    main()
