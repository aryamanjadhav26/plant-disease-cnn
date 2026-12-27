import os
import time
import json
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import torchvision
import yaml
from torch.utils.data import DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score
from models.CNN import CNN
from Viewer import ExperimentViewer
from AdaptiveTuning import analyzeAccuracyTrend, adjustHyperparameters

with open("config.yaml","r")as f:
    aConfig=yaml.safe_load(f)

def getDataloaders():
    aTransform=transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor()
    ])

    aTrainDataset=torchvision.datasets.ImageFolder(root=aConfig["enhanced_data"]["train_folder"],transform=aTransform)
    aValidationDataset=torchvision.datasets.ImageFolder(root=aConfig["enhanced_data"]["val_folder"],transform=aTransform)
    aTestDataset=torchvision.datasets.ImageFolder(root=aConfig["enhanced_data"]["test_folder"],transform=aTransform)

    aTrainLoader=DataLoader(aTrainDataset,batch_size=32,shuffle=True)
    aValidationLoader=DataLoader(aValidationDataset,batch_size=32,shuffle=False)
    aTestLoader=DataLoader(aTestDataset,batch_size=32,shuffle=False)

    return aTrainLoader,aValidationLoader, aTestLoader,aTrainDataset.classes

def trainOneEpoch(aModel,aTrainLoader,aOptimizer,aCriterion,aDevice):
    aModel.train()
    theRunningLoss=0.0

    for aImages,aLabels in aTrainLoader:
        aImages,aLabels=aImages.to(aDevice),aLabels.to(aDevice)

        aOptimizer.zero_grad()
        theOutputs=aModel(aImages)
        theLoss=aCriterion(theOutputs,aLabels)
        theLoss.backward()
        aOptimizer.step()

        theRunningLoss+=theLoss.item()

    return theRunningLoss/len(aTrainLoader)

def validateModel(aModel,aValidationLoader,aDevice):
    aModel.eval()
    theCorrect,theTotal=0,0
    theAllPreds,theAllLabels=[],[]

    with torch.no_grad():
        for aImages,aLabels in aValidationLoader:
            aImages,aLabels=aImages.to(aDevice),aLabels.to(aDevice)
            theOutputs=aModel(aImages)
            _,thePredicted=torch.max(theOutputs.data,1)
            theTotal+=aLabels.size(0)
            theCorrect+=(thePredicted==aLabels).sum().item()
            theAllPreds.extend(thePredicted.cpu().numpy())
            theAllLabels.extend(aLabels.cpu().numpy())

    theValAccuracy=100*theCorrect/theTotal
    return theValAccuracy,theAllPreds,theAllLabels

def runClassification():
    aViewer=ExperimentViewer()
    aTrainLoader,aValidationLoader,aTestLoader,aClassNames=getDataloaders()

    aClassifierType=aConfig["classification"]["algorithm"]
    aDevice=torch.device("cuda" if aConfig["gpu"]["use_gpu"] and torch.cuda.is_available()else"cpu")

    if aClassifierType=="CNN":
        aModel=CNN(aNumClasses=len(aClassNames))
        aCriterion=nn.CrossEntropyLoss()
        aOptimizer=optim.Adam(aModel.parameters(),lr=aConfig["classification"]["cnn_params"]["learning_rate"])
        aModel.to(aDevice)

    aNumEpochs=aConfig["classification"]["epochs"]
    theTrainLosses,theValAccuracies=[],[]
    theBaseLr=aConfig["classification"]["cnn_params"]["learning_rate"]
    theBaseDropout=0.3
    aAdjustInterval=2
    aAdaptiveTuningEnabled=aConfig["adaptive_tuning"]["enabled"]
    aStrategy=aConfig["adaptive_tuning"]["strategy"]

    theStartTime=time.time()
    thePrevValAccuracy=0

    for anEpoch in range(aNumEpochs):
        aTrainLoss=trainOneEpoch(aModel,aTrainLoader,aOptimizer,aCriterion,aDevice)
        theValAccuracy,theAllPreds,theAllLabels=validateModel(aModel,aValidationLoader,aDevice)

        theTrainLosses.append(aTrainLoss)
        theValAccuracies.append(theValAccuracy)

        print(f"Epoch [{anEpoch+1}/{aNumEpochs}], Loss: {aTrainLoss:.4f}, Val Accuracy: {theValAccuracy:.2f}%")
        
        aViewer.logTraining(
            anEpoch+1,aTrainLoss,theValAccuracy,theValLoss=0.0,
            aLr=aOptimizer.param_groups[0]['lr'],aDropout=theBaseDropout
        )

        if aAdaptiveTuningEnabled and (anEpoch+1)%aAdjustInterval==0:
            theSlope,theVariance=analyzeAccuracyTrend(theValAccuracies[-3:])
            newLr,newDropout=adjustHyperparameters(aOptimizer,aModel,theSlope,theVariance,theBaseLr,theBaseDropout,aStrategy=aStrategy)
            aViewer.logHyperparameterChange(anEpoch+1,newLr,newDropout)

        thePrevValAccuracy=theValAccuracy

    theTrainingTime=time.time()-theStartTime
    aViewer.plotTrainingProgress()
    aViewer.plotHyperparameterAdaptation()
    aViewer.saveLogs()

    return aModel,aValidationLoader, aTestLoader,aDevice, aClassNames