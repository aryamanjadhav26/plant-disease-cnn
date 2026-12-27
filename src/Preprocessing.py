import os
import cv2
import numpy as np
import time
import json
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from tqdm import tqdm
from ConfigLoader import config

aImageSize=(128,128)
aInputDirectory= config['preprocessing']['input_directory']
aOutputDirectory= config['preprocessing']['output_directory']
aSplitRatio= config['preprocessing']['split_ratio']
aEnhanceData= config['enhance_data']
aApplyMasking= config['preprocessing']['masking']

for split in ['train','val', 'test']:
    splitPath= os.path.join(aOutputDirectory, split)
    os.makedirs(splitPath,exist_ok=True)

preprocessTransformTrain=transforms.Compose([
    transforms.Resize((128,128)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])


preprocessTransformTest= transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize([0.5,0.5,0.5],[0.5,0.5,0.5])
])

class ExperimentViewer:
    #log experiments and show the summaries  
    def __init__(self,logDir="logs"):
        self.logDir=logDir
        os.makedirs(logDir,exist_ok=True)
        self.logs={"preprocessing":{}}

    def logPreprocessing(self,datasetSplit,numImages,aProcessingTime,aErrors):
        self.logs["preprocessing"][datasetSplit]={
            "num_images_processed":numImages,
            "processing_time_sec":round(aProcessingTime,2),
            "errors":aErrors
        }

    def saveLogs(self,fileName="experiment_results.json"):
        logPath=os.path.join(self.logDir,fileName)
        with open(logPath,"w")as f:
            json.dump(self.logs,f,indent=4)

    def displayExperimentSummary(self):
        print(json.dumps(self.logs,indent=4))

aViewer= ExperimentViewer()

def saveImage(aImageTensor,aOutputPath):
    try:
        aToPil=transforms.ToPILImage()
        aImagePil=aToPil(aImageTensor)
        aImagePil.save(aOutputPath)
    except Exception as e:
        print(f"Error saving image {aOutputPath}: {e}")

def isValidImage(aPath:str)->bool:
    try:
        with Image.open(aPath)as img:
            img.verify()
        return True
    except(UnidentifiedImageError,IOError)as e:
        print(f"Invalid image file {aPath}: {e}")
        return False

def applyLeafMasking(aImage):
    aHsv=cv2.cvtColor(aImage,cv2.COLOR_RGB2HSV)
    aLowerGreen=np.array([25,40,40])
    aUpperGreen=np.array([85,255,255])
    aMask=cv2.inRange(aHsv,aLowerGreen,aUpperGreen)
    aMaskedImage=cv2.bitwise_and(aImage,aImage,mask=aMask)
    return aMaskedImage

def preprocessImages(aInputDir,aOutputDir,aApplyMasking,aImgSize=(128,128),aSplitRatio=None):
    aCategories=os.listdir(aInputDir)

    for aCategory in aCategories:
        aCategoryPath=os.path.join(aInputDir,aCategory)
        if not os.path.isdir(aCategoryPath):
            continue

        aImages=os.listdir(aCategoryPath)
        np.random.shuffle(aImages)

        aTotalImages=len(aImages)
        aTrainSplit=int(aTotalImages*aSplitRatio['train'])
        aValSplit=int(aTotalImages*(aSplitRatio['train']+aSplitRatio['val']))

        splits={
            'train':aImages[:aTrainSplit],
            'val':aImages[aTrainSplit:aValSplit],
            'test':aImages[aValSplit:]
        }

        for split,splitImages in splits.items():
            splitOutputDir=os.path.join(aOutputDir,split,aCategory)
            os.makedirs(splitOutputDir,exist_ok=True)

            theProcessedImages=0
            theErrors=0
            theStartTime=time.time()

            for aImgName in tqdm(splitImages,desc=f"Processing {aCategory}-{split}"):
                aImgPath=os.path.join(aCategoryPath,aImgName)

                if not isValidImage(aImgPath):
                    continue

                try:
                    aImage=Image.open(aImgPath).convert('RGB')

                    if hasattr(Image,"Resampling"):
                        aImage=aImage.resize(aImgSize,Image.Resampling.LANCZOS)
                    else:
                        aImage=aImage.resize(aImgSize,Image.LANCZOS)

                    aImage=np.array(aImage)

                    if len(aImage.shape)!=3 or aImage.shape[2]!=3:
                        theErrors+=1
                        continue

                    if aApplyMasking:
                        aImage=applyLeafMasking(aImage)

                    if split=='train':
                        aImageTensor=preprocessTransformTrain(Image.fromarray(aImage))
                    else:
                        aImageTensor=preprocessTransformTest(Image.fromarray(aImage))

                    aOutputPath=os.path.join(splitOutputDir,aImgName)
                    saveImage(aImageTensor,aOutputPath)
                    theProcessedImages+=1

                except Exception as e:
                    print(f"processing failed")
                    theErrors+=1

            theProcessingTime=time.time()-theStartTime
            aViewer.logPreprocessing(split,theProcessedImages,theProcessingTime,theErrors)

def runPreprocessing():
    # one call writes the train, val and test folders, so every image lands in exactly one split
    preprocessImages(aInputDirectory,aOutputDirectory,aApplyMasking, aImageSize,aSplitRatio)

    aViewer.saveLogs()
    aViewer.displayExperimentSummary()