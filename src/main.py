import os
import yaml
import argparse
import torch

from Preprocessing import runPreprocessing
from ContouringDisease import runProcessing
from DetectingDisease import runClassification
from TestModel import testModel
from Demo import runDemo

aModelSavePath="../trained_model.pth"

def main():
    aConfigPath="config.yaml"
    if not os.path.exists(aConfigPath):
        raise FileNotFoundError(f"config file not here ")

    with open(aConfigPath,"r")as f:
        aConfig=yaml.safe_load(f)

    aParser=argparse.ArgumentParser(description="disease detection pipeline")
    aParser.add_argument("--preprocess",action="store_true",help="preprocess images")
    aParser.add_argument("--process",action="store_true",help="enhance images")
    aParser.add_argument("--detect",action="store_true",help="train the model")
    aParser.add_argument("--test",action="store_true",help="test the model")
    aParser.add_argument("--demo",action="store_true",help="run demo")

    aArgs=aParser.parse_args()

    aRunAll=not (aArgs.preprocess or aArgs.process or aArgs.detect or aArgs.test or aArgs.demo)

    if aArgs.preprocess or aRunAll:
        print("\nstarting preprocessing..")
        runPreprocessing()
        print("done ")

    if aArgs.process or aRunAll:
        print("\ncontouring stuff..")
        runProcessing()
        print(" done")

    aTrainedModel=None
    aValidationLoader=None
    aTestLoader=None
    aDevice=None
    aClassNames=None

    if aArgs.detect or aRunAll:
        print("\ntraining")
        aTrainedModel,aValidationLoader,aTestLoader,aDevice,aClassNames=runClassification()

        if aTrainedModel is None or aTestLoader is None:
            print("\nno model")
        else:
            torch.save({"model_state_dict":aTrainedModel.state_dict(),"class_names":aClassNames},aModelSavePath)
            print(f"saved at {aModelSavePath}")

        if aTrainedModel is None:
            if os.path.exists(aModelSavePath):
                print("\nloading model..")
                from models.CNN import CNN
                aNumClasses=aConfig["classification"]["cnn_params"]["num_classes"]

                aCheckpoint=torch.load(aModelSavePath,map_location="cpu")
                aClassNames=aCheckpoint["class_names"]

                aTrainedModel=CNN(aNumClasses=aNumClasses)
                aTrainedModel.load_state_dict(aCheckpoint["model_state_dict"])
                aTrainedModel.eval()
            else:
                print("\nnothing found, try `--detect` first")
                return

        print("\ntesting model..")
        aTestAccuracy,aClassReport,aCm=testModel(aTrainedModel,aTestLoader,aDevice)

        print("\nresults:")
        print(f"accuracy: {aTestAccuracy:.2f}%")
        print(aClassReport)

    if aArgs.demo:
        if os.path.exists(aModelSavePath):
            print("\nrunning demo..")
            runDemo(aModelSavePath)
        else:
            print("\nnothing to demo. train first")

    print("\n done")
    
if __name__=="__main__":
    main()
