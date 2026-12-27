import os
import json
import time
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

class ExperimentViewer:
    # logs training, validation and hyperparameter changes
    def __init__(self,aLogDir="logs"):
        self.logDir=aLogDir
        os.makedirs(aLogDir,exist_ok=True)
        self.logs={"training":[],"validation":[],"hyperparameters":[]}

    def logTraining(self,anEpoch,aTrainLoss,theValAccuracy,theValLoss,aLr,aDropout):
        self.logs["training"].append({
            "epoch":anEpoch,
            "train_loss":aTrainLoss,
            "val_loss":theValLoss,
            "val_accuracy":theValAccuracy,
            "learning_rate":aLr,
            "dropout":aDropout
        })

    def logHyperparameterChange(self,anEpoch,aLr,aDropout):
        self.logs["hyperparameters"].append({
            "epoch":anEpoch,
            "learning_rate":aLr,
            "dropout":aDropout
        })

    def saveLogs(self,aFileName="experiment_results.json"):
        logPath=os.path.join(self.logDir,aFileName)
        with open(logPath,"w")as f:
            json.dump(self.logs,f,indent=4)

    def plotTrainingProgress(self):
        theEpochs=[anEntry["epoch"]for anEntry in self.logs["training"]]
        aTrainLosses=[anEntry["train_loss"]for anEntry in self.logs["training"]]
        theValLosses=[anEntry["val_loss"]for anEntry in self.logs["training"]]
        theValAccuracies=[anEntry["val_accuracy"]for anEntry in self.logs["training"]]

        plt.figure(figsize=(12,5))
        plt.subplot(1,2,1)
        plt.plot(theEpochs,aTrainLosses,label='Train Loss')
        plt.plot(theEpochs,theValLosses,label='Validation Loss')
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("Training vs Validation Loss")
        plt.legend()

        plt.subplot(1,2,2)
        plt.plot(theEpochs,theValAccuracies,label='Validation Accuracy',color='g')
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy (%)")
        plt.title("Validation Accuracy Progress")
        plt.legend()

        plt.show()

    def plotConfusionMatrix(self,aModel,aDataloader,aDevice,aClassNames):
        aModel.eval()
        theYTrue,theYPred=[],[]
        with torch.no_grad():
            for aImages,aLabels in aDataloader:
                aImages,aLabels=aImages.to(aDevice),aLabels.to(aDevice)
                theOutputs=aModel(aImages)
                _,thePredicted=torch.max(theOutputs,1)
                theYTrue.extend(aLabels.cpu().numpy())
                theYPred.extend(thePredicted.cpu().numpy())

        aCm=confusion_matrix(theYTrue,theYPred)
        plt.figure(figsize=(8,6))
        sns.heatmap(aCm,annot=True,fmt='d',cmap='Blues',xticklabels=aClassNames,yticklabels=aClassNames)
        plt.xlabel("Predicted Labels")
        plt.ylabel("True Labels")
        plt.title("Confusion Matrix")
        plt.show()

    def plotRocCurve(self,aModel,aDataloader,aDevice,aNumClasses):
        aModel.eval()
        theYTrue,theYScore=[],[]
        with torch.no_grad():
            for aImages,aLabels in aDataloader:
                aImages,aLabels=aImages.to(aDevice),aLabels.to(aDevice)
                theOutputs=aModel(aImages)
                theYTrue.extend(aLabels.cpu().numpy())
                theYScore.extend(torch.softmax(theOutputs,dim=1).cpu().numpy())

        theYTrue=np.array(theYTrue)
        theYScore=np.array(theYScore)

        plt.figure(figsize=(8,6))
        for i in range(aNumClasses):
            theFpr,theTpr,_=roc_curve(theYTrue==i,theYScore[:,i])
            theRocAuc=auc(theFpr,theTpr)
            plt.plot(theFpr,theTpr,label=f'Class {i} (AUC = {theRocAuc:.2f})')

        plt.plot([0,1],[0,1],'k--')
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curves for Each Class")
        plt.legend()
        plt.show()

    def plotHyperparameterAdaptation(self):
        theEpochs=[anEntry["epoch"]for anEntry in self.logs["hyperparameters"]]
        theLearningRates=[anEntry["learning_rate"]for anEntry in self.logs["hyperparameters"]]
        theDropoutRates=[anEntry["dropout"]for anEntry in self.logs["hyperparameters"]]

        plt.figure(figsize=(12,5))
        plt.subplot(1,2,1)
        plt.plot(theEpochs,theLearningRates,marker='o',linestyle='-')
        plt.xlabel("Epochs")
        plt.ylabel("Learning Rate")
        plt.title("Learning Rate Adaptation")

        plt.subplot(1,2,2)
        plt.plot(theEpochs,theDropoutRates,marker='o',linestyle='-',color='r')
        plt.xlabel("Epochs")
        plt.ylabel("Dropout Rate")
        plt.title("Dropout Rate Adaptation")

        plt.show()
