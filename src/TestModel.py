import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def testModel(aModel,aTestLoader,aDevice):
    aModel.eval()
    aCorrect,aTotal=0,0
    aAllPreds,aAllLabels=[],[]

    with torch.no_grad():
        for aImages,aLabels in aTestLoader:
            aImages,aLabels=aImages.to(aDevice),aLabels.to(aDevice)
            aOutputs=aModel(aImages)
            _,aPredicted=torch.max(aOutputs,1)

            aTotal+=aLabels.size(0)
            aCorrect+=(aPredicted==aLabels).sum().item()

            aAllPreds.extend(aPredicted.cpu().numpy())
            aAllLabels.extend(aLabels.cpu().numpy())

    aTestAccuracy=100*aCorrect/aTotal

    aClassReport=classification_report(aAllLabels,aAllPreds,target_names=aTestLoader.dataset.classes)

    aCm=confusion_matrix(aAllLabels,aAllPreds)
    plt.figure(figsize=(8,6))
    sns.heatmap(aCm,annot=True,fmt='d',cmap='Blues',xticklabels=aTestLoader.dataset.classes,yticklabels=aTestLoader.dataset.classes)
    plt.xlabel("Predicted Labels")
    plt.ylabel("True Labels")
    plt.title("Confusion Matrix")
    plt.show()

    return aTestAccuracy,aClassReport,aCm
