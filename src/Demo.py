import torch
import torchvision.transforms as transforms
from PIL import Image
import os
from models.CNN import CNN

aTestImageFolder="../data/Demo_Images"

def runDemo(aModelPath):
    aDevice=torch.device("cuda" if torch.cuda.is_available()else"cpu")
    aCheckpoint=torch.load(aModelPath,map_location=aDevice)

    aNumClasses=len(aCheckpoint["class_names"])
    aClassNames=aCheckpoint["class_names"]

    aModel=CNN(aNumClasses=aNumClasses).to(aDevice)
    aModel.load_state_dict(aCheckpoint["model_state_dict"])
    aModel.eval()

    aTransform=transforms.Compose([
        transforms.Resize((128,128)),
        transforms.ToTensor()
    ])

    for aImgName in os.listdir(aTestImageFolder):
        aImgPath=os.path.join(aTestImageFolder,aImgName)
        aImage=Image.open(aImgPath).convert("RGB")
        aImage=aTransform(aImage).unsqueeze(0).to(aDevice)

        with torch.no_grad():
            aOutput=aModel(aImage)
            aProbabilities=torch.nn.functional.softmax(aOutput,dim=1)
            aConfidence,aPredictedClassIdx=torch.max(aProbabilities,1)

        aPredictedClass=aClassNames[aPredictedClassIdx.item()]
        aConfidenceScore=aConfidence.item()*100

        print(f"Image: {aImgName} → Predicted: {aPredictedClass} ({aConfidenceScore:.2f}%)")

    print("\ndemo completed")
